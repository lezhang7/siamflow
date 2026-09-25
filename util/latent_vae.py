"""SD-VAE encode/decode, used only by the latent-space control experiment.

WHY THIS FILE EXISTS
--------------------
The paper's claim is that a *lagged-copy* (EMA) alignment teacher is worth its lag in latent
space and is not in pixel space. The measured pixel side is

    live-self 2.183   vs   lagged-copy 2.330      (lag COSTS 0.147)

and the latent side, from SRA's own Table 6 at their hyper-parameters, is

    live-self 35.71   vs   lagged-copy 29.10      (lag PAYS 6.61)

Those two rows differ in the input space, but they also differ in architecture, recipe,
codebase and evaluation. That is not a controlled comparison, and a reviewer will say so.
This file exists so we can run the latent row in OUR codebase, changing only the input space.

WHAT IS HELD FIXED
------------------
JiT-L/16 on 256x256 pixels gives (256/16)^2 = 256 tokens.
JiT-L/2  on 32x32x4 latents gives (32/2)^2  = 256 tokens.
So depth, width, head count, register count, token count, optimizer, schedule, alignment head,
layer pair and EMA window are all identical across the two rows. The input space is the one
variable. That is the whole point; do not "improve" the latent arm's recipe.

WHAT IS NOT HELD FIXED (and cannot be)
--------------------------------------
JiT's recipe was tuned on pixels, so the latent arm's ABSOLUTE FID is not expected to be
competitive with a properly tuned latent model, and it is not the readout. The readout is the
WITHIN-latent contrast (live-self vs lagged-copy) and the drift curve, both of which are
internal to the latent row.

CONVENTIONS
-----------
Encode takes pixels already in [-1, 1] (the same tensor engine_jit hands the model today) and
returns latents scaled by SCALE_FACTOR, which is the standard SD-VAE convention and gives the
latents roughly unit variance -- required, because JiT's noise schedule assumes a unit-scale
signal. Decode inverts both steps and returns [-1, 1] pixels.

The VAE is a module-level singleton and is deliberately NOT a submodule of the Denoiser: the
Denoiser's state_dict is checkpointed and every parameter of it is EMA-tracked twice, so
attaching 83M frozen parameters there would bloat every checkpoint and waste EMA memory for
nothing (the same failure mode that made the EMA-teacher arm OOM).
"""

import torch

# stabilityai/sd-vae-ft-ema, the checkpoint SRA / DiT / SiT and essentially all of the latent
# literature use. f=8 spatial downsample, 4 latent channels.
DEFAULT_VAE = 'stabilityai/sd-vae-ft-ema'
SCALE_FACTOR = 0.18215
DOWNSAMPLE = 8
LATENT_CHANNELS = 4

_VAE = None


def get_vae(path=DEFAULT_VAE, device='cuda'):
    """Load (once) and return the frozen VAE, on `device`.

    Kept in fp32 with autocast doing the casting at the call site: the encoder has a known
    fp16 overflow in the mid-block, and while bf16 has the range for it, fp32 weights cost
    0.3 GB and remove the question entirely.

    The device is re-checked on every call rather than only at construction, because
    main_jit's pre-flight guard loads the VAE on CPU to fail fast on a missing download; the
    singleton would otherwise stay on CPU and mismatch the first training batch.
    """
    global _VAE
    if _VAE is None:
        try:
            from diffusers.models import AutoencoderKL
        except ImportError as e:
            raise ImportError(
                "--use_latent needs `diffusers`, which is not installed: "
                "`pip install diffusers`.") from e
        _VAE = AutoencoderKL.from_pretrained(path).eval()
        for p in _VAE.parameters():
            p.requires_grad_(False)
    dev = torch.device(device)
    if next(_VAE.parameters()).device != dev:
        _VAE = _VAE.to(dev)
    return _VAE


@torch.no_grad()
def encode(x, path=DEFAULT_VAE, chunk=0):
    """(B, 3, H, W) in [-1, 1]  ->  (B, 4, H/8, W/8) scaled latents.

    Samples from the posterior rather than taking its mode, which is what DiT's latent
    preprocessing does; the posterior noise is part of the standard latent data distribution.

    chunk=0 processes the whole batch at once. The training batch is 128 per GPU and fits, so
    this is left unchunked by default to keep the per-step hot path free of extra launches; the
    parameter exists for anyone who raises --batch_size.
    """
    vae = get_vae(path, device=x.device)
    if chunk and x.size(0) > chunk:
        return torch.cat([encode(x[i:i + chunk], path) for i in range(0, x.size(0), chunk)])
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(x.device.type == 'cuda')):
        z = vae.encode(x).latent_dist.sample()
    return z.float().mul_(SCALE_FACTOR)


@torch.no_grad()
def decode(z, path=DEFAULT_VAE, chunk=0):
    """(B, 4, h, w) scaled latents  ->  (B, 3, 8h, 8w) pixels in [-1, 1] (unclamped).

    CHUNKING IS NOT OPTIONAL HERE. Sampling runs at --gen_bsz (2048), and the decoder's widest
    stage is 256 channels at 128x128, so one un-chunked call asks for
    2048 x 256 x 128 x 128 x 2 bytes = 17.2 GB in a single allocation and dies on an 80 GB card
    that is already holding the model, the optimizer and two EMA shadows (observed
    2026-09-09: OOM at exactly 16.00 GiB, in the decoder's up-blocks, on the first evaluate()).
    Peak scales linearly in `chunk`; 32 puts the widest activation at about 270 MB.

    Decoding is a fraction of a percent of eval wall-clock either way -- the 50-step Heun
    sampling that produced the latents dominates -- so there is no throughput reason to
    decode in one call.
    """
    vae = get_vae(path, device=z.device)
    if chunk and z.size(0) > chunk:
        # Filled in place rather than collected and cat'd: the decoded batch is
        # 2048 x 3 x 256 x 256 fp32 = 1.5 GiB, and a list-then-cat holds two copies of that at
        # the moment of the cat, on a card that had 8 GiB free when it died.
        out = None
        for i in range(0, z.size(0), chunk):
            part = decode(z[i:i + chunk], path)
            if out is None:
                out = torch.empty((z.size(0),) + part.shape[1:],
                                  dtype=part.dtype, device=part.device)
            out[i:i + chunk] = part
            del part
        return out
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(z.device.type == 'cuda')):
        x = vae.decode(z.float() / SCALE_FACTOR).sample
    return x.float()
