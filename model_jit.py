# Derived from JiT (MIT), copyright (c) 2025 Tianhong Li.
# References: https://github.com/LTH14/JiT and https://github.com/hustvl/LightningDiT
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm


def modulate(x, shift, scale):
    # shift/scale are (B, D) for the usual per-sample conditioning, or (B, L, D) when
    # the timestep is per-token (Self-Flow dual-timestep). Broadcast up to x's rank so
    # both share one path; for (B, D) this is exactly the original single unsqueeze(1).
    while shift.ndim < x.ndim:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return x * (1 + scale) + shift

def apply_gate(x, gate):
    # Same broadcasting rule as modulate, for the adaLN residual gates.
    while gate.ndim < x.ndim:
        gate = gate.unsqueeze(1)
    return x * gate

class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        # t is (B,) for a per-sample timestep, or (B, N) when every patch token has its
        # own timestep (Self-Flow dual-timestep). Flatten -> embed -> restore the leading
        # shape, so (B,) still returns exactly (B, D).
        input_shape = t.shape
        t_freq = self.timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb.reshape(*input_shape, -1)

class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings

class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))

class FinalLayer(nn.Module):
    """
    The final layer of JiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x,  c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + apply_gate(self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope), gate_msa)
        x = x + apply_gate(self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), gate_mlp)
        return x

def scaled_dot_product_attention(query, key, value, dropout_p=0.0):
    # Accumulate QK in fp32, as in the training implementation.
    with torch.autocast(device_type=query.device.type, enabled=False):
        weights = (query.float() @ key.float().transpose(-2, -1)) / math.sqrt(query.size(-1))
    weights = F.dropout(weights.softmax(dim=-1), p=dropout_p, training=True)
    return weights @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.q_norm = RMSNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = rope(self.q_norm(q)), rope(self.k_norm(k))
        x = scaled_dot_product_attention(q, k, v, self.attn_drop.p if self.training else 0.)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))


class JiT(nn.Module):
    def __init__(self, input_size=256, patch_size=16, in_channels=3, hidden_size=1024,
                 depth=24, num_heads=16, mlp_ratio=4., attn_drop=0., proj_drop=0.,
                 num_classes=1000, bottleneck_dim=128, in_context_len=32,
                 in_context_start=8, grad_checkpointing=False):
        super().__init__()
        self.in_channels = self.out_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.num_classes = num_classes
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.grad_checkpointing = grad_checkpointing
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.x_embedder.num_patches, hidden_size), requires_grad=False)
        if in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, in_context_len, hidden_size))
            nn.init.normal_(self.in_context_posemb, std=.02)
        self.feat_rope = VisionRotaryEmbeddingFast(dim=hidden_size // num_heads // 2,
            pt_seq_len=input_size // patch_size, num_cls_token=0)
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(dim=hidden_size // num_heads // 2,
            pt_seq_len=input_size // patch_size, num_cls_token=in_context_len)
        self.blocks = nn.ModuleList([JiTBlock(hidden_size, num_heads, mlp_ratio,
            attn_drop if depth // 4 <= i < depth // 4 * 3 else 0.,
            proj_drop if depth // 4 <= i < depth // 4 * 3 else 0.) for i in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(init)
        pos = get_2d_sincos_pos_embed(self.hidden_size, int(self.x_embedder.num_patches ** .5))
        self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))
        for layer in (self.x_embedder.proj1, self.x_embedder.proj2):
            nn.init.xavier_uniform_(layer.weight.view(layer.weight.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj2.bias)
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=.02)
        for block in [*self.blocks, self.final_layer]:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x):
        b, n, _ = x.shape
        h = int(n ** .5)
        p, c = self.patch_size, self.out_channels
        x = x.reshape(b, h, h, p, p, c)
        return torch.einsum('nhwpqc->nchpwq', x).reshape(b, c, h * p, h * p)

    def forward(self, x, t, y, capture_feat_layer=None, t_tokens=None):
        """Return predicted clean image and optional patch features (one-based block index).

        Self-Flow supplies per-patch timesteps through adaLN. In-context class
        tokens retain the per-image timestep. Uniform patch timesteps therefore
        give the same conditioning as the sampling path.
        """
        y_emb = self.y_embedder(y)
        c_lead = self.t_embedder(t) + y_emb
        c = self.t_embedder(t_tokens) + y_emb[:, None] if t_tokens is not None else c_lead
        c_seq = torch.cat([c_lead[:, None].expand(-1, self.in_context_len, -1), c], dim=1) if t_tokens is not None else c
        x = self.x_embedder(x) + self.pos_embed
        feature = None
        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                lead = y_emb[:, None].repeat(1, self.in_context_len, 1) + self.in_context_posemb
                x = torch.cat([lead, x], dim=1)
            has_lead = self.in_context_len > 0 and i >= self.in_context_start
            ci = c_seq if has_lead else c
            rope = self.feat_rope_incontext if i >= self.in_context_start else self.feat_rope
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, ci, rope, use_reentrant=False)
            else:
                x = block(x, ci, rope)
            if i + 1 == capture_feat_layer:
                feature = x[:, self.in_context_len:] if has_lead else x
        x = x[:, self.in_context_len:]
        return self.unpatchify(self.final_layer(x, c)), feature


def build_jit(**kwargs):
    """JiT-L/16, the main ImageNet-256 backbone."""
    return JiT(depth=24, hidden_size=1024, num_heads=16, bottleneck_dim=128,
               in_context_len=32, in_context_start=8, patch_size=16, **kwargs)
