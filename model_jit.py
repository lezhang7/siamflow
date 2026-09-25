# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm
from util.dct import build_dct_matrix, patchify_dct, unpatchify_idct
from util.hard_concrete import make_gate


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


class DCTPatchEmbed(nn.Module):
    """DCT-based Patch Embedding with learned per-coefficient Hard Concrete gating.

    Pipeline (Path 1, fixed token count = num_patches):
        pixels -> 2D DCT per patch per channel      -> coef  (B, N, D=C*P*P)
        coef   -> LayerNorm + gate MLP (conditioned on t)  -> logits for Hard Concrete
                 -> mask (B, N, D) and E[L0] per gate
        coef * mask -> Linear(D -> embed_dim)       -> token (B, N, E)
    The mask is also returned so rate loss can be aggregated outside.
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, t_dim=768,
                 gate_hidden=256, gate_mode='sigmoid', gate_bias_init=0.0):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.in_chans = in_chans
        self.num_patches = (img_size // patch_size) ** 2

        P = patch_size
        self.P = P
        self.D = in_chans * P * P

        # fixed DCT basis as buffer (zero params)
        M = build_dct_matrix(P)
        self.register_buffer('dct_M', M, persistent=False)

        # per-patch coefficient normalization (LayerNorm over D dims; learnable per-freq affine)
        self.coef_norm = nn.LayerNorm(self.D)

        # gate MLP: (normed_coef, t_emb) -> logits per coefficient
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.D + t_dim, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, self.D),
        )
        self.gate_bias_init = gate_bias_init
        self.gate = make_gate(gate_mode)

        # projector from (gated normed coef) -> token
        self.proj = nn.Linear(self.D, embed_dim, bias=True)

    def forward(self, x, t_emb):
        """x: (B, C, H, W); t_emb: (B, t_dim).
        Returns: tokens (B, N, E), rate (B, N, D)."""
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1]

        coef = patchify_dct(x, self.P, self.dct_M)           # (B, N, D)
        coef_n = self.coef_norm(coef)                         # per-token layernorm
        N = coef_n.shape[1]

        t_feat = t_emb.unsqueeze(1).expand(-1, N, -1)         # (B, N, t_dim)
        gate_in = torch.cat([coef_n, t_feat], dim=-1)
        logits = self.gate_mlp(gate_in)                       # (B, N, D)
        mask, rate = self.gate(logits)
        # Stash per-patch mask so AsymFlow V5 can reuse it as P_per_patch
        # (rank-0 access from denoiser; not part of any DDP gradient path).
        self._last_mask = mask

        tokens = self.proj(coef_n * mask)                     # (B, N, E)
        return tokens, rate


class BlurringPatchEmbed(nn.Module):
    """DCT-based patch embedding WITHOUT a learned gate.

    Used by iter 2 (A+, frequency-progressive forward process). The frequency
    mask M_phi(t) is applied OUTSIDE this module as part of the forward process
    on x_0; by the time z_t reaches here, the mask has already shaped the
    signal content. We just expose the frequency structure to the transformer.

        z_t  -> DCT patch coefs  ->  LayerNorm  ->  Linear(D -> embed_dim)
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.in_chans = in_chans
        self.num_patches = (img_size // patch_size) ** 2

        P = patch_size
        self.P = P
        self.D = in_chans * P * P

        M = build_dct_matrix(P)
        self.register_buffer('dct_M', M, persistent=False)

        self.coef_norm = nn.LayerNorm(self.D)
        self.proj = nn.Linear(self.D, embed_dim, bias=True)

    def forward(self, x):
        """x: (B, C, H, W) -> tokens: (B, N, E)."""
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1]
        coef = patchify_dct(x, self.P, self.dct_M)            # (B, N, D)
        coef_n = self.coef_norm(coef)
        return self.proj(coef_n)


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


def scaled_dot_product_attention(query, key, value, dropout_p=0.0, return_attn=False) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype).cuda()

    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    out = attn_weight @ value
    # Eval-only attention capture (default off). The single-return path below is
    # byte-identical to the original; return_attn just hands back the already-
    # materialized fp32 softmax matrix instead of discarding it (no 2nd softmax).
    if return_attn:
        return out, attn_weight
    return out


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Eval-only attention capture. Defaults OFF so the compiled JiTBlock.forward
        # (no flag threaded through its signature) hits the identical SDPA branch in
        # training -> checkpoints / forward are byte-identical. The eval script sets
        # ._capture_attn=True on chosen blocks before a forward and reads ._last_attn
        # after. Never touched by the training / sampling path.
        self._capture_attn = False
        self._last_attn = None

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        if self._capture_attn:
            # Eval-only: stash the (B, num_heads, N, N) fp32 softmax weights.
            x, attn_w = scaled_dot_product_attention(q, k, v, dropout_p=0., return_attn=True)
            self._last_attn = attn_w.detach()
        else:
            x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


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

    @torch.compile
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

    @torch.compile
    def forward(self, x,  c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + apply_gate(self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope), gate_msa)
        x = x + apply_gate(self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), gate_mlp)
        return x


class JiT(nn.Module):
    """
    Just image Transformer.
    """
    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        use_dct=False,
        dct_gate_hidden=256,
        gate_mode='sigmoid',
        gate_bias_init=0.0,
        use_blurring=False,
        condition_on_M_t=False,
        jepa_flow=False,
        ssl_reg_len=0,
        in_context_late=None,
        class_free_early=True,
        grad_checkpointing=False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        # CFLB (Class-Free Local Builder): when in_context_late is set, the early
        # backbone (blocks i < in_context_late) is run label-unconditional and class
        # (y) is composed only from block in_context_late onward. F1/iREPA: global
        # semantics injected EARLY hurt generation; local spatial structure drives it.
        # in_context_late=None -> baseline (byte-identical). class_free_early=False
        # defers only the in-context TOKENS (keeps early adaLN-y) = the arm-B control.
        self.in_context_late = in_context_late
        self.class_free_early = class_free_early
        # Gradient checkpointing: recompute each transformer block's activations in the
        # backward pass instead of storing them. Large activation-memory savings for a
        # ~20-30% compute cost; results are byte-identical (recompute is deterministic
        # under fixed RNG). Only active in training; eval/sampling paths untouched.
        self.grad_checkpointing = grad_checkpointing
        self.num_classes = num_classes
        self.use_dct = use_dct
        self.use_blurring = use_blurring
        # M_t conditioning: injected into adaLN. Required by use_blurring (iter 2)
        # and by AsymFlow V2/V3 (time-dependent projection mask).
        self.condition_on_M_t = use_blurring or condition_on_M_t
        assert not (use_dct and use_blurring), "use_dct (iter 1) and use_blurring (iter 2) are mutually exclusive"

        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)

        # linear embed
        if use_dct:
            self.x_embedder = DCTPatchEmbed(
                img_size=input_size, patch_size=patch_size, in_chans=in_channels,
                embed_dim=hidden_size, t_dim=hidden_size, gate_hidden=dct_gate_hidden,
                gate_mode=gate_mode, gate_bias_init=gate_bias_init,
            )
        elif use_blurring:
            self.x_embedder = BlurringPatchEmbed(
                img_size=input_size, patch_size=patch_size, in_chans=in_channels,
                embed_dim=hidden_size,
            )
        else:
            self.x_embedder = BottleneckPatchEmbed(
                input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True
            )

        # M_t -> adaLN conditioning. Built whenever the model needs to know which
        # frequencies are "visible" at the current t (use_blurring or asymflow v2/v3).
        if self.condition_on_M_t:
            self._M_cond_dim = in_channels * patch_size * patch_size  # C*P*P
            self.M_embedder = nn.Sequential(
                nn.Linear(self._M_cond_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )

        # use fixed sin-cos embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)

        # JEPA-Flow: learned mask sentinel that REPLACES masked patch tokens (no
        # content) so the only path to match the clean-teacher feature at masked
        # positions is attention from the surviving (in-context) tokens — forcing
        # intra-image global inference. Gated so checkpoints are byte-identical when off.
        self.jepa_flow = jepa_flow
        if self.jepa_flow:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
            torch.nn.init.normal_(self.mask_token, std=.02)

        # Global-CLS SSL DEDICATED register tokens (no class content, unlike the 32
        # in-context tokens which carry y_emb and collapse the cls SSL to copying the
        # label). Prepended FIRST (positions 0..K-1), attended bidirectionally, then
        # stripped before final_layer. lead_len = registers + in-context class tokens.
        self.ssl_reg_len = ssl_reg_len
        self.lead_len = self.in_context_len + self.ssl_reg_len
        if self.ssl_reg_len > 0:
            self.ssl_reg_token = nn.Parameter(torch.zeros(1, self.ssl_reg_len, hidden_size))
            torch.nn.init.normal_(self.ssl_reg_token, std=.02)

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=self.in_context_len + self.ssl_reg_len
        )

        # transformer
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0)
            for i in range(depth)
        ])

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        if self.use_dct:
            # DCT path: init gate last layer's WEIGHT to 0, BIAS to `gate_bias_init`. This makes
            # the initial mask depend only on the constant bias (not on coef content), so at step 0
            # every gate outputs sigmoid(gate_bias_init) — a uniform high mask when bias_init > 0
            # keeps all coefficients visible while the transformer learns.
            nn.init.zeros_(self.x_embedder.gate_mlp[-1].weight)
            nn.init.constant_(self.x_embedder.gate_mlp[-1].bias, self.x_embedder.gate_bias_init)
        elif self.use_blurring:
            # BlurringPatchEmbed has only `coef_norm` (LayerNorm) and `proj` (Linear) — the
            # base _basic_init already covered proj with xavier + zero-bias. Nothing else to do.
            # M_embedder: default xavier from _basic_init is fine; its contribution is additive
            # to the (t_emb + y_emb) conditioning, so the model can still fall back to JiT-like
            # behavior early in training.
            pass
        else:
            w1 = self.x_embedder.proj1.weight.data
            nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
            w2 = self.x_embedder.proj2.weight.data
            nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
            nn.init.constant_(self.x_embedder.proj2.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, p):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, C, H, W)

        When use_dct=True or use_blurring=True, x is interpreted as DCT coefficients
        (axis order C, P, P within D) and inverse DCT is applied per patch.
        """
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        if self.use_dct or self.use_blurring:
            imgs = unpatchify_idct(x, p, c, self.x_embedder.dct_M)
            return imgs

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y, M_t=None, capture_feat_layer=None, cond_vec=None, token_mask=None,
                capture_global_layer=None, t_tokens=None, capture_feat_layers=None,
                capture_attn_layers=None):
        """
        x: (N, C, H, W)
        t: (N,)
        y: (N,)
        M_t: (N, C*P*P) or (N, P*P) — frequency mask for the current t, only used when
             use_blurring=True. Injected into adaLN conditioning.
        capture_feat_layer: int or None. If set, after `capture_feat_layer` blocks
             have been applied (1-indexed: =L means after blocks[0..L-1]), stash
             the patch-token features (in-context tokens stripped) on
             self._last_feat. Used by cross-timestep SSL.
        t_tokens: (N, num_patches) or None. Self-Flow dual-timestep: each PATCH token's
             own timestep tau. When given, the adaLN conditioning becomes per-token
             (B, num_patches, hidden) and `t` is used only for the lead (in-context /
             register) tokens, which are not patches and so have no tau of their own.
             This is the whole reason it is routed through adaLN rather than added into
             the token features: with a UNIFORM tau, per-token adaLN collapses exactly
             onto the scalar-`t` path, so training with heterogeneous tau and sampling
             with a scalar t sit on the SAME conditioning pathway. t_tokens=None is the
             baseline forward, bit-for-bit. Cost: adaLN_modulation runs on all tokens
             instead of once per sample, so a dual-timestep training step is ~1.5x the
             baseline block FLOPs; sampling is unaffected.
        cond_vec: (N, hidden_size) or None. Extra per-sample conditioning added
             directly into the adaLN conditioning `c`. Used by representation-
             conditioned flow matching (method ①) to inject the bottlenecked
             representation r (already projected to hidden_size).
        capture_attn_layers: iterable of 1-indexed block indices, or None
             (default). EVAL-ONLY convenience that toggles each listed block's
             Attention._capture_attn ON before its forward (and OFF on every other
             block), so the (B, num_heads, N, N) softmax matrix is stashed on
             block.attn._last_attn. No flag is threaded through the compiled
             JiTBlock.forward; this only flips a per-module attribute. Defaults None
             -> training / sampling are byte-identical. The caller is responsible
             for the block-dependent lead-token slicing of _last_attn (lead present
             iff block_idx-1 >= lead_at).

        Returns:
            output: (N, C, H, W) predicted image
            rate:   scalar mean gate rate (DCT path), else None.
        """
        # class and time embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        # CFLB: c_base holds everything that is NOT class (time, + optional M_t /
        # cond_vec added below); c_full = c_base + y_emb is the baseline conditioning.
        # Early blocks receive c_base (class-free) only when CFLB is active.
        #
        # Self-Flow dual-timestep: with t_tokens the patch conditioning goes per-token,
        # (B, num_patches, hidden). The lead tokens are not patches, so they keep the
        # per-sample scalar `t` (c_lead_*). Everything stays 2-D when t_tokens is None.
        c_base = self.t_embedder(t_tokens) if t_tokens is not None else t_emb
        c_lead_base = t_emb
        per_token_c = c_base.ndim == 3

        # forward JiT
        if self.use_dct:
            x, expected_l0 = self.x_embedder(x, t_emb)
            rate = expected_l0.mean()
        elif self.use_blurring:
            x = self.x_embedder(x)
            rate = None
        else:
            x = self.x_embedder(x)
            rate = None

        # M_t -> adaLN. Applied whenever the model has M_embedder (use_blurring
        # or AsymFlow v2/v3) and a mask is supplied.
        if M_t is not None and hasattr(self, 'M_embedder'):
            if M_t.shape[-1] != self._M_cond_dim:
                # shape (B, P*P) shared-across-channels -> tile to (B, C*P*P)
                B = M_t.shape[0]
                C = self.in_channels
                M_t = M_t.unsqueeze(1).expand(B, C, -1).reshape(B, -1)
            m_emb = self.M_embedder(M_t)
            c_base = c_base + (m_emb.unsqueeze(1) if per_token_c else m_emb)
            c_lead_base = c_lead_base + m_emb

        # Representation conditioning (method ①): cond_vec is already projected to
        # hidden_size by RepCondHead, so it is added straight into adaLN.
        if cond_vec is not None:
            c_base = c_base + (cond_vec.unsqueeze(1) if per_token_c else cond_vec)
            c_lead_base = c_lead_base + cond_vec

        # CFLB conditioning + deferred-injection frontier. When in_context_late is
        # None this reduces exactly to baseline (c_full everywhere, lead at
        # in_context_start). class_free_early=False keeps y in the early adaLN (arm-B).
        c_full = c_base + (y_emb.unsqueeze(1) if per_token_c else y_emb)
        c_lead_full = c_lead_base + y_emb
        cflb = self.in_context_late is not None
        lead_at = self.in_context_late if cflb else self.in_context_start
        defer_y = cflb and self.class_free_early

        # Per-token conditioning has to line up with the sequence once the lead tokens
        # are prepended, so build the lead rows once here rather than per block. In the
        # scalar path these alias c_base / c_full, keeping the loop byte-identical.
        if per_token_c and self.lead_len > 0:
            c_base_seq = torch.cat(
                [c_lead_base.unsqueeze(1).expand(-1, self.lead_len, -1), c_base], dim=1)
            c_full_seq = torch.cat(
                [c_lead_full.unsqueeze(1).expand(-1, self.lead_len, -1), c_full], dim=1)
        else:
            c_base_seq, c_full_seq = c_base, c_full

        # JEPA-Flow: replace masked patch tokens with the learned sentinel BEFORE
        # pos_embed, so a masked token = sentinel + its positional embedding (it
        # keeps WHERE it is but loses WHAT it was -> must be inferred from context).
        if token_mask is not None:
            m = token_mask.unsqueeze(-1).to(x.dtype)                 # (B, N, 1), 1=masked
            x = x * (1 - m) + self.mask_token.to(x.dtype) * m

        x = x + self.pos_embed

        # Multi-layer capture (Path B): stash patch features at SEVERAL alignment
        # layers in a single forward. Separate from the single capture_feat_layer
        # path so the proven single-pair xts code stays byte-identical.
        if capture_feat_layers is not None:
            self._last_feats = {}

        # Eval-only attention capture: arm the requested blocks' Attention modules
        # (and disarm all others) so each stashes its softmax matrix on _last_attn.
        # Default None -> no module is touched -> training / sampling byte-identical.
        if capture_attn_layers is not None:
            _attn_set = set(int(j) for j in capture_attn_layers)
            for j, blk in enumerate(self.blocks):
                blk.attn._capture_attn = ((j + 1) in _attn_set)

        for i, block in enumerate(self.blocks):
            # in-context class tokens (+ optional dedicated SSL register tokens,
            # prepended FIRST so they occupy positions 0..ssl_reg_len-1). Under CFLB
            # the whole lead block is deferred from in_context_start to in_context_late.
            if self.lead_len > 0 and i == lead_at:
                lead = []
                if self.ssl_reg_len > 0:
                    lead.append(self.ssl_reg_token.expand(x.size(0), -1, -1))
                if self.in_context_len > 0:
                    ic = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1) + self.in_context_posemb
                    lead.append(ic)
                x = torch.cat(lead + [x], dim=1)
            # CFLB: class-free adaLN for the early local-structure builder.
            has_lead = self.lead_len > 0 and i >= lead_at
            if defer_y and i < self.in_context_late:
                c_i = c_base_seq if has_lead else c_base
            else:
                c_i = c_full_seq if has_lead else c_full
            rope_i = self.feat_rope if i < lead_at else self.feat_rope_incontext
            if self.grad_checkpointing and self.training:
                # use_reentrant=False so captured block outputs (e.g. _last_feat for the
                # xts/iREPA SSL head) participate in autograd normally.
                x = _grad_checkpoint(block, x, c_i, rope_i, use_reentrant=False)
            else:
                x = block(x, c_i, rope_i)
            if capture_feat_layer is not None and (i + 1) == capture_feat_layer:
                # Strip ALL leading tokens (registers + in-context) so the patch
                # SSL target is per-patch features only.
                if self.lead_len > 0 and i >= lead_at:
                    self._last_feat = x[:, self.lead_len:]
                else:
                    self._last_feat = x
            # Multi-layer capture (Path B): same lead-stripping rule, stashed per layer.
            if capture_feat_layers is not None and (i + 1) in capture_feat_layers:
                if self.lead_len > 0 and i >= lead_at:
                    self._last_feats[i + 1] = x[:, self.lead_len:]
                else:
                    self._last_feats[i + 1] = x
            # Global-CLS SSL: stash the global tokens at a layer AFTER they are in
            # the sequence (i >= lead_at). Prefer the DEDICATED registers
            # (no class content) when present; else fall back to the in-context tokens.
            if (capture_global_layer is not None and (i + 1) == capture_global_layer
                    and i >= lead_at):
                if self.ssl_reg_len > 0:
                    self._last_global = x[:, :self.ssl_reg_len]
                elif self.in_context_len > 0:
                    self._last_global = x[:, :self.in_context_len]

        x = x[:, self.lead_len:]

        x = self.final_layer(x, c_full)
        output = self.unpatchify(x, self.patch_size)

        return output, rate


def JiT_B_16(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16, **kwargs)

def JiT_B_32(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32, **kwargs)

def JiT_L_16(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16, **kwargs)

def JiT_L_32(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32, **kwargs)

def JiT_XL_16(**kwargs):
    # DiT-XL spec (depth=28, hidden=1152, heads=16). bottleneck_dim/in_context_start
    # follow the L recipe (XL's 1152 hidden is closer to L's 1024 than H's 1280; L is
    # the iREPA-proven base). in_context_start ~ depth/3 -> 9.
    return JiT(depth=28, hidden_size=1152, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=9, patch_size=16, **kwargs)

def JiT_XL_32(**kwargs):
    return JiT(depth=28, hidden_size=1152, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=9, patch_size=32, **kwargs)

def JiT_H_16(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=16, **kwargs)

def JiT_H_32(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=32, **kwargs)


# --- patch 2, for the LATENT control only -------------------------------------------------
# 32x32x4 SD-VAE latents at patch 2 give (32/2)^2 = 256 tokens, exactly the token count of
# 256x256 pixels at patch 16. Depth, width, heads, register count and in_context_start are
# copied verbatim from the /16 twin so the latent row differs from the pixel row in the input
# space and nothing else. bottleneck_dim is likewise left at the /16 value; note that a latent
# patch carries only 4*2*2 = 16 numbers, so the "bottleneck" is a widening here rather than a
# compression -- it is not doing any work, and matching it costs nothing.
def JiT_B_2(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=2, **kwargs)

def JiT_L_2(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=2, **kwargs)


JiT_models = {
    'JiT-B/16': JiT_B_16,
    'JiT-B/32': JiT_B_32,
    'JiT-L/16': JiT_L_16,
    'JiT-L/32': JiT_L_32,
    'JiT-XL/16': JiT_XL_16,
    'JiT-XL/32': JiT_XL_32,
    'JiT-H/16': JiT_H_16,
    'JiT-H/32': JiT_H_32,
    'JiT-B/2': JiT_B_2,
    'JiT-L/2': JiT_L_2,
}
