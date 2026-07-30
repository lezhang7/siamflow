import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from model_jit import JiT_models
from util.blurring import apply_frequency_mask
from util.dct import build_dct_matrix
from util.asymflow import (
    AsymFlowGate,
    asymflow_recovery_v,
    asymflow_recovery_v_per_patch,
    asymflow_recovery_v_strict,
    make_radial_power_mask,
    make_static_low_freq_mask,
    project_subspace,
    summarize_mask,
    time_dependent_freq_mask,
)
from util.frequency_schedule import (
    FrequencyScheduleMLP,
    monotone_regularizer,
    smoothness_regularizer,
    summarize_schedule,
)
from util.cross_timestep import (
    CrossTimestepHead,
    cross_timestep_alignment_loss,
    vicreg_variance_loss,
    vicreg_perslot_loss,
    offdiag_decorr_loss,
)
from util.dino_ssl import (
    PrototypeHead,
    sinkhorn_knopp,
    swav_ce_loss,
    prototype_entropy,
)
from util.repcond import RepCondHead
from util.dispersive import dispersive_loss, batch_derangement
from util.smp import SMPDenoiser, gaussian_blur


class Denoiser(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        # AsymFlow V2/V3/V4/V7 need explicit M_t conditioning on the network — without it
        # the network has no way to know which projection mask is active at the current t.
        # V5 uses the iter-1 DCT path (use_dct=True) where the gate ALREADY encodes the
        # mask into the input embedding, so no extra M_t conditioning is needed.
        # V6 has its own standalone gate but does NOT condition the network on M (by design).
        _need_M_cond = (
            getattr(args, 'use_asymflow', False)
            and getattr(args, 'asymflow_variant', 'v1') in ('v2', 'v3', 'v4', 'v7')
        )
        self.net = JiT_models[args.model](
            input_size=args.img_size,
            in_channels=3,
            num_classes=args.class_num,
            attn_drop=args.attn_dropout,
            proj_drop=args.proj_dropout,
            use_dct=getattr(args, 'use_dct', False),
            dct_gate_hidden=getattr(args, 'dct_gate_hidden', 256),
            gate_mode=getattr(args, 'gate_mode', 'sigmoid'),
            gate_bias_init=getattr(args, 'gate_bias_init', 0.0),
            use_blurring=getattr(args, 'use_blurring', False),
            condition_on_M_t=_need_M_cond,
            jepa_flow=getattr(args, 'use_jepa_flow', False),
            ssl_reg_len=getattr(args, 'cls_ssl_n_registers', 0),
            in_context_late=getattr(args, 'in_context_late', None),
            class_free_early=not getattr(args, 'cflb_keep_early_class', False),
            grad_checkpointing=getattr(args, 'grad_checkpointing', False),
        )
        self.img_size = args.img_size
        self.num_classes = args.class_num

        self.label_drop_prob = args.label_drop_prob
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale

        # RET (Reference-Entropy Tilting, 2026-06-19). Training-side only: the NULL
        # (label-dropped) branch regresses to a higher-entropy "broader" clean target
        # — a per-sample Beta(a,a)*ret_max mixup of two real clean images — while the
        # CONDITIONAL branch is left BYTE-IDENTICAL to baseline. ret_max==0 (default)
        # short-circuits to the exact baseline forward. ZERO extra params; sampling
        # is UNCHANGED. Gated inside _forward_standard.
        self.use_ret = getattr(args, 'use_ret', False)
        self.ret_max = getattr(args, 'ret_max', 0.0)
        self.ret_beta_a = getattr(args, 'ret_beta_a', 2.0)
        # RET mode: 'mixup' (whole-image Beta mixup of two clean images; regime-
        # dependent, can SHARPEN the reference at large λ/large t) vs 'conv'
        # (DEFAULT; additive low-frequency Gaussian field x_tgt = x + σ·ξ that
        # provably TEMPERS via de Bruijn / EPI). 'conv' precomputes a static
        # low-frequency DCT band mask over the patch (keep the lowest ret_lf_band
        # fraction of P*P coefficients) and reuses util.blurring.apply_frequency_mask.
        self.ret_mode = getattr(args, 'ret_mode', 'conv')
        self.ret_lf_band = getattr(args, 'ret_lf_band', 0.25)
        # RET-S (round-11): spectral aim + guidance-band t-gate (conv mode only).
        #   ret_kernel: 'radial' (smooth power-law spectral profile, RET-S) vs
        #               'hardband' (shipped hard low-pass; frontier-escape control).
        #   ret_tgate_low / ret_tgate_delta: Hermite smoothstep that confines the
        #               null-branch broadening to the cfg guidance band; launches
        #               set --interval_min == ret_tgate_low so they coincide.
        # ret_max==0 short-circuits to baseline in BOTH kernels (the t-gate and
        # the mask are never touched on the inactive path).
        self.ret_kernel = getattr(args, 'ret_kernel', 'radial')
        self.ret_beta = getattr(args, 'ret_beta', 1.0)
        self.ret_r0 = getattr(args, 'ret_r0', 2.4)
        self.ret_tgate_low = getattr(args, 'ret_tgate_low', 0.1)
        self.ret_tgate_delta = getattr(args, 'ret_tgate_delta', 0.05)
        if self.use_ret:
            assert self.ret_mode in ('mixup', 'conv'), f"unknown ret_mode {self.ret_mode}"
        if self.use_ret and self.ret_mode == 'conv':
            assert self.ret_kernel in ('hardband', 'radial'), \
                f"unknown ret_kernel {self.ret_kernel}"
            P = self.net.patch_size
            self.ret_patch_size = P
            self.ret_in_channels = self.net.in_channels
            # DCT basis buffer for the conv projection. Reuse the net's if it
            # exposes one (DCT/blurring embedders); otherwise build our own
            # (baseline JiT path), mirroring the AsymFlow buffer construction.
            if hasattr(self.net.x_embedder, 'dct_M'):
                self._ret_owns_dct = False
            else:
                self.register_buffer('ret_dct_M', build_dct_matrix(P), persistent=False)
                self._ret_owns_dct = True
            # Low-frequency field mask (shared across channels, (P*P,)).
            #   radial   : SMOOTH power-law spectral profile matched to the
            #              natural-image spectrum (RET-S).
            #   hardband : shipped HARD low-pass band (keep the lowest ret_lf_band
            #              fraction of P*P coefficients) — frontier-escape control.
            if self.ret_kernel == 'radial':
                ret_lf_mask = make_radial_power_mask(
                    P, self.ret_beta, self.ret_r0, shared_channels=True,
                )                                                     # (P*P,)
            else:
                num_low = max(1, int(round(self.ret_lf_band * P * P)))
                ret_lf_mask = make_static_low_freq_mask(
                    P, self.ret_in_channels, num_low, shared_channels=True,
                )                                                     # (P*P,)
            self.register_buffer('ret_lf_mask', ret_lf_mask, persistent=False)

        # ema
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None

        # generation hyper params
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)

        # iter 2: frequency-progressive forward process
        self.use_blurring = getattr(args, 'use_blurring', False)
        if self.use_blurring:
            # patch size and channel count come from the underlying JiT net
            self.patch_size = self.net.patch_size
            self.in_channels = self.net.in_channels
            freq_dim_full = self.in_channels * self.patch_size * self.patch_size    # C*P*P
            freq_dim_shared = self.patch_size * self.patch_size                      # P*P
            # per_channel=False -> smaller schedule, shared across RGB (simpler, fewer params)
            self._M_dim = freq_dim_shared if getattr(args, 'blur_shared_channels', True) else freq_dim_full
            self.freq_schedule = FrequencyScheduleMLP(
                out_dim=self._M_dim,
                t_emb_dim=256,
                hidden=getattr(args, 'blur_schedule_hidden', 256),
                init_bias=getattr(args, 'blur_init_bias', 2.0),
            )
            self.lambda_mono = getattr(args, 'lambda_mono', 0.0)
            self.lambda_smooth = getattr(args, 'lambda_smooth', 0.0)

        # AsymFlow (frequency-asymmetric variants V1/V2/V3)
        self.use_asymflow = getattr(args, 'use_asymflow', False)
        if self.use_asymflow:
            self.asymflow_variant = args.asymflow_variant
            assert self.asymflow_variant in ('v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7'), \
                f"asymflow_variant must be v1..v7, got {self.asymflow_variant}"
            self.asymflow_rank = args.asymflow_rank
            self.asymflow_min_rank = getattr(args, 'asymflow_min_rank', 1)
            self.asymflow_schedule = getattr(args, 'asymflow_schedule', 'linear')
            self.asymflow_shared_channels = getattr(args, 'asymflow_shared_channels', True)
            self.asymflow_t_star = getattr(args, 'asymflow_t_star', 0.9)

            # V7: boundary-vanishing schedule. Force schedule='boundary' if user did not
            # already pick it, and use sensible defaults for min/max rank.
            if self.asymflow_variant == 'v7':
                if self.asymflow_schedule != 'boundary':
                    print(f"[V7] overriding --asymflow_schedule {self.asymflow_schedule} -> 'boundary'")
                    self.asymflow_schedule = 'boundary'

            # V5 must use iter-1 DCT gate path (the gate output IS the per-patch P).
            if self.asymflow_variant == 'v5':
                assert getattr(args, 'use_dct', False), (
                    "AsymFlow V5 requires --use_dct: the iter-1 DCTPatchEmbed gate is "
                    "reused as the per-patch AsymFlow projection.")

            # patch geometry (works for baseline JiT and DCT/blurring variants).
            # Set BEFORE V6 gate construction since V6 needs P / C.
            self.patch_size = self.net.patch_size
            self.in_channels = self.net.in_channels
            P = self.patch_size

            # V6: standalone per-patch gate, decoupled from input embedding.
            # Input goes through BottleneckPatchEmbed (same as V1/baseline) so the
            # gate is free to collapse to 0 without destroying input tokens.
            # The Lagrangian on this gate is EQUALITY-constrained (two-sided) so
            # rate is driven to exactly target_sparsity, not just <= target.
            if self.asymflow_variant == 'v6':
                assert not getattr(args, 'use_dct', False), (
                    "AsymFlow V6 must NOT use --use_dct: V6 has its own standalone "
                    "gate and the input embedding goes through BottleneckPatchEmbed.")
                self.asymflow_v6_gate = AsymFlowGate(
                    patch_size=self.patch_size,
                    in_chans=self.in_channels,
                    t_emb_dim=getattr(args, 'asymflow_v6_t_emb_dim', 256),
                    hidden=getattr(args, 'asymflow_v6_gate_hidden', 256),
                    gate_mode=getattr(args, 'asymflow_v6_gate_mode', 'sigmoid'),
                    gate_bias_init=getattr(args, 'asymflow_v6_gate_bias_init', 2.0),
                )
                self.asymflow_v6_binarize_sample = getattr(
                    args, 'asymflow_v6_binarize_sample', True)

            # We need a DCT basis buffer for projection. Reuse net's if available;
            # otherwise build our own (baseline JiT path with use_dct=False, use_blurring=False).
            if hasattr(self.net.x_embedder, 'dct_M'):
                self._asymflow_owns_dct = False
            else:
                self.register_buffer('asymflow_dct_M', build_dct_matrix(P), persistent=False)
                self._asymflow_owns_dct = True

            # V1: precompute static binary mask
            if self.asymflow_variant == 'v1':
                static_mask = make_static_low_freq_mask(
                    P, self.in_channels, self.asymflow_rank,
                    shared_channels=self.asymflow_shared_channels,
                )
                self.register_buffer('asymflow_static_mask', static_mask, persistent=False)

        # Cross-timestep self-supervised consistency.
        # Doubles forward (student at noisy t_s, teacher at cleaner t_t > t_s under
        # JiT's z = t*x + (1-t)*e convention). FM loss only on student. SSL loss is
        # negative cosine between predictor(student_proj, t_s, t_t) and stop-grad
        # teacher_proj. VICReg variance term on student_proj prevents collapse.
        self.use_cross_timestep = getattr(args, 'use_cross_timestep', False)
        if self.use_cross_timestep:
            assert not self.use_asymflow, "cross_timestep is incompatible with use_asymflow"
            assert not self.use_blurring, "cross_timestep is incompatible with use_blurring"
            self.cross_ts_align_layer = args.cross_timestep_align_layer
            # Teacher align layer (A2 ablation: asymmetric layers).
            # 0 (default) -> mirror student's align layer.
            self.cross_ts_align_layer_teacher = (
                args.cross_timestep_align_layer_teacher
                if args.cross_timestep_align_layer_teacher > 0
                else self.cross_ts_align_layer
            )
            self.cross_ts_lambda_ssl = args.cross_timestep_lambda_ssl
            self.cross_ts_lambda_var = args.cross_timestep_lambda_var
            self.cross_ts_var_gamma = args.cross_timestep_var_gamma
            # A3 ablation: ε_t = ε_s -> teacher and student on same forward trajectory
            self.cross_ts_shared_noise = args.cross_timestep_shared_noise
            # A4 ablation: cap on the (t_t - t_s) gap. 1.0 = full range, 0.2 = SRA-like.
            self.cross_ts_t_gap_max = args.cross_timestep_t_gap_max
            # A1 ablation: EMA teacher (BYOL-style) instead of shared-weight (SimSiam).
            self.cross_ts_use_ema_teacher = args.cross_timestep_use_ema_teacher
            self.cross_ts_ema_decay = args.cross_timestep_ema_decay
            # MC3 / XTS-Decorr (2026-05-31 redesign). Defaults reproduce the EXACT
            # winner (n_teacher_views=1 -> single-view path unchanged; lambda_decorr=0).
            self.cross_ts_n_teacher_views = getattr(args, 'cross_timestep_n_teacher_views', 1)
            self.cross_ts_lambda_decorr = getattr(args, 'cross_timestep_lambda_decorr', 0.0)
            self.cross_ts_decorr_dim = getattr(args, 'cross_timestep_decorr_dim', 128)
            # aux_warmup_mult modulates ONLY the decorr term; set per-step by the
            # engine from --cross_timestep_decorr_warmup_epochs. 1.0 = no warmup.
            self.aux_warmup_mult = 1.0
            embed_dim = self.net.hidden_size
            proj_dim = args.cross_timestep_proj_dim if args.cross_timestep_proj_dim > 0 else embed_dim
            proj_hidden = args.cross_timestep_proj_hidden if args.cross_timestep_proj_hidden > 0 else embed_dim
            pred_hidden = args.cross_timestep_pred_hidden if args.cross_timestep_pred_hidden > 0 else embed_dim
            # Path C (iREPA conv-projector + spatial-norm): swaps the per-token MLP
            # projector for a spatial conv head and/or spatially normalizes the
            # alignment target. Touches only the SSL head (rides the same FM forward).
            self.cross_ts_conv_proj = getattr(args, 'cross_timestep_conv_proj', False)
            self.cross_ts_spatial_norm = getattr(args, 'cross_timestep_spatial_norm', False)
            self.cross_ts_conv_kernel = getattr(args, 'cross_timestep_conv_kernel', 3)
            self.cross_ts_no_predictor = getattr(args, 'cross_timestep_no_predictor', False)
            # Path C control: when ON, the head applies a FIXED random permutation of
            # the N spatial tokens to BOTH views BEFORE the conv projector. Spatial
            # locality is destroyed (conv 3x3 neighborhoods become meaningless) while
            # the conv parameter count and per-token correspondence are unchanged —
            # isolating "conv gain == spatial locality" from "conv gain == capacity".
            self.cross_ts_shuffle_tokens = getattr(args, 'cross_timestep_shuffle_tokens', False)
            self._xts_grid = int(round(self.net.x_embedder.num_patches ** 0.5))
            self.cross_ts_head = CrossTimestepHead(
                embed_dim=embed_dim,
                proj_dim=proj_dim,
                proj_hidden=proj_hidden,
                pred_hidden=pred_hidden,
                t_emb_dim=256,
                conv_proj=self.cross_ts_conv_proj,
                spatial_norm=self.cross_ts_spatial_norm,
                grid_size=self._xts_grid,
                conv_kernel=self.cross_ts_conv_kernel,
                no_predictor=self.cross_ts_no_predictor,
                shuffle_tokens=self.cross_ts_shuffle_tokens,
            )
            n_blocks = len(self.net.blocks)
            # Path B (multi-layer geometry): align SEVERAL student->teacher layer
            # pairs simultaneously, each with its own head, summed/averaged. Pure
            # geometry enrichment of the proven mechanism (no new loss form). When
            # --cross_timestep_align_layers is empty this stays the single-pair winner.
            ml = getattr(args, 'cross_timestep_align_layers', '') or ''
            self.cross_ts_multilayer = len(ml.strip()) > 0
            if self.cross_ts_multilayer:
                self.cross_ts_align_layers = [int(s) for s in ml.split(',') if s.strip()]
                # Recompute the flag from the PARSED list so a degenerate string
                # (e.g. ",") that is non-empty but parses to [] falls back to the
                # single-pair path instead of dividing by K=0 at runtime.
                self.cross_ts_multilayer = len(self.cross_ts_align_layers) > 0
            if self.cross_ts_multilayer:
                mlt = getattr(args, 'cross_timestep_align_layers_teacher', '') or ''
                self.cross_ts_align_layers_teacher = (
                    [int(s) for s in mlt.split(',') if s.strip()] if mlt.strip()
                    else list(self.cross_ts_align_layers))
                assert len(self.cross_ts_align_layers) == len(self.cross_ts_align_layers_teacher), (
                    "cross_timestep_align_layers and _teacher must have equal length")
                for sl, tl in zip(self.cross_ts_align_layers, self.cross_ts_align_layers_teacher):
                    assert 1 <= sl <= n_blocks and 1 <= tl <= n_blocks, (
                        f"multilayer align layers must be in [1, {n_blocks}], got ({sl},{tl})")
                # NOTE: self.cross_ts_head above is allocated unconditionally and is
                # NOT used by the multi-layer path (which uses xts_heads instead). It
                # receives no gradient here; DDP tolerates this because
                # find_unused_parameters is True whenever --use_cross_timestep is set.
                # It still costs optimizer state and checkpoint size. Left allocated so
                # single-pair checkpoints stay loadable against a multi-layer build.
                self.xts_heads = nn.ModuleList([
                    CrossTimestepHead(
                        embed_dim=embed_dim, proj_dim=proj_dim, proj_hidden=proj_hidden,
                        pred_hidden=pred_hidden, t_emb_dim=256,
                        conv_proj=self.cross_ts_conv_proj,
                        spatial_norm=self.cross_ts_spatial_norm, grid_size=self._xts_grid,
                        conv_kernel=self.cross_ts_conv_kernel,
                        no_predictor=self.cross_ts_no_predictor,
                        shuffle_tokens=self.cross_ts_shuffle_tokens,
                    )
                    for _ in self.cross_ts_align_layers
                ])
            assert 1 <= self.cross_ts_align_layer <= n_blocks, (
                f"cross_timestep_align_layer must be in [1, {n_blocks}], "
                f"got {self.cross_ts_align_layer}")
            assert 1 <= self.cross_ts_align_layer_teacher <= n_blocks, (
                f"cross_timestep_align_layer_teacher must be in [1, {n_blocks}], "
                f"got {self.cross_ts_align_layer_teacher}")
            # A1: maintain a separate teacher backbone (deepcopy + EMA-updated).
            # Kept here so DDP wraps it (same param-count budget for all ablations).
            if self.cross_ts_use_ema_teacher:
                self.teacher_net = copy.deepcopy(self.net)
                for p in self.teacher_net.parameters():
                    p.requires_grad_(False)

            # XTS-Decorr: FIXED (frozen) random projection of the backbone feature.
            # Built once at init, never trained; unit-norm columns.
            if self.cross_ts_lambda_decorr > 0:
                proj = torch.randn(embed_dim, self.cross_ts_decorr_dim)
                proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-6)
                self.register_buffer('cross_ts_decorr_proj', proj, persistent=False)

            # JEPA-Flow (2026-06-03): masked-token global-inference auxiliary ADDED
            # on top of the xts cross-timestep cosine. A SECOND masked forward
            # replaces a subset of patch tokens with the learned mask sentinel
            # (model_jit.mask_token), deep-captures (> in_context_start so global
            # context exists), and predicts the clean-teacher's features at the
            # MASKED positions via a SEPARATE head. masked-only cosine + masked-
            # subset VICReg; NO FM loss on the masked forward (velocity untouched).
            self.use_jepa_flow = getattr(args, 'use_jepa_flow', False)
            if self.use_jepa_flow:
                self.jepa_mask_ratio = args.jepa_mask_ratio
                self.jepa_lambda = args.lambda_jepa
                self.jepa_lambda_var = (args.lambda_jepa_var if args.lambda_jepa_var >= 0
                                        else self.cross_ts_lambda_var)
                self.jepa_student_layer = args.jepa_student_layer
                self.jepa_teacher_layer = args.jepa_teacher_layer
                self.jepa_keep_content = args.jepa_keep_content   # falsifier: skip sentinel
                assert self.jepa_student_layer > self.net.in_context_start, (
                    f"jepa_student_layer ({self.jepa_student_layer}) must be > in_context_start "
                    f"({self.net.in_context_start}) so global context exists at capture")
                assert 1 <= self.jepa_teacher_layer <= n_blocks
                self.jepa_head = CrossTimestepHead(
                    embed_dim=embed_dim, proj_dim=proj_dim,
                    proj_hidden=proj_hidden, pred_hidden=pred_hidden, t_emb_dim=256,
                )

            # Global-CLS SSL (2026-06-04, user request): cross-timestep cosine SSL on
            # the in-context (global) tokens, RIDING the existing FM student + teacher
            # forwards (no extra forward -> avoids JEPA-Flow's FM-starvation killer).
            # The global tokens are captured at cls_ssl_layer (> in_context_start),
            # aligned student(noisy)->teacher(clean) per-token, with VICReg anti-collapse.
            self.use_cls_ssl = getattr(args, 'use_cls_ssl', False)
            if self.use_cls_ssl:
                assert self.net.in_context_len > 0, "cls SSL requires in_context tokens"
                self.cls_ssl_layer = args.cls_ssl_layer
                self.cls_ssl_lambda = args.lambda_cls_ssl
                self.cls_ssl_lambda_var = (args.lambda_cls_var if args.lambda_cls_var >= 0
                                           else self.cross_ts_lambda_var)
                assert self.cls_ssl_layer > self.net.in_context_start, (
                    f"cls_ssl_layer ({self.cls_ssl_layer}) must be > in_context_start "
                    f"({self.net.in_context_start}) so the global tokens are in the sequence")
                assert self.cls_ssl_layer <= n_blocks
                self.cls_head = CrossTimestepHead(
                    embed_dim=embed_dim, proj_dim=proj_dim,
                    proj_hidden=proj_hidden, pred_hidden=pred_hidden, t_emb_dim=256,
                )
        else:
            self.use_jepa_flow = False
            self.use_cls_ssl = False

        # Self-Flow heterogeneous per-token noise (2026-06-18). JiT-native realization
        # of Self-Flow / Dual-Timestep masking that respects "don't starve the
        # conditional FM forward" ([[feedback_dont_starve_conditioning]]): a subset of
        # patch tokens is noised at a NOISIER per-token timestep on the SAME forward,
        # the model is told each token's noise level (additive per-token t-embed), and
        # the FM velocity target is computed per-token at its own τ — so EVERY token
        # keeps a valid velocity target (no starvation). Sampling is UNCHANGED (uniform
        # t -> t_tokens=None -> byte-identical baseline forward). No new parameters.
        #
        # Self-Flow has TWO separable components (Chefer et al. 2026, §3.3 + §3.4):
        #   (1) Dual-Timestep Scheduling  — the heterogeneous per-token noise above.
        #       Fig. 2b shows this alone already improves FID over vanilla FM.
        #   (2) L_rep — a cross-view feature alignment where the teacher sees the
        #       UNIFORMLY-noised image at τ_min = min(t, s) and the student sees the
        #       mixed τ. This is the actual self-supervised objective; (1) only
        #       creates the information asymmetry that makes (2) non-trivial.
        # `use_selfflow` turns on (1). `--selfflow_lambda_rep > 0` adds (2), which
        # requires the cross-timestep head (--use_cross_timestep) to supply the
        # projector/predictor; that combination is dispatched to
        # _forward_selfflow_rep, NOT to the xts forward.
        self.use_selfflow = getattr(args, 'use_selfflow', False)
        if self.use_selfflow:
            # NOTE: self.use_dino / self.use_repcond are assigned in blocks BELOW this
            # one, so read them from args (not self) to avoid an AttributeError at
            # construction (they don't exist on the module yet).
            assert not (self.use_asymflow or self.use_blurring
                        or getattr(args, 'use_dino', False) or getattr(args, 'use_repcond', False)), (
                "use_selfflow attaches to a standard-style FM forward; disable the "
                "other SSL / asymflow / blurring modes.")
            self.selfflow_mask_ratio = args.selfflow_mask_ratio
            self.selfflow_indep_t = getattr(args, 'selfflow_indep_t', False)
            self.selfflow_lambda_rep = getattr(args, 'selfflow_lambda_rep', 0.0)
            self.selfflow_siam_gap = getattr(args, 'selfflow_siam_gap', False)
            self.selfflow_indep_noise = getattr(args, 'selfflow_indep_noise', False)
            # (2) needs the head; (1) alone does not.
            if self.selfflow_lambda_rep > 0:
                assert self.use_cross_timestep, (
                    "--selfflow_lambda_rep > 0 needs the alignment head; pass "
                    "--use_cross_timestep (its align layers / conv-proj / teacher "
                    "flags configure the Self-Flow L_rep head).")
            assert not (self.selfflow_siam_gap and self.selfflow_lambda_rep <= 0), (
                "--selfflow_siam_gap only affects the L_rep forward; it is a no-op "
                "without --selfflow_lambda_rep > 0.")
        else:
            self.selfflow_lambda_rep = 0.0
            self.selfflow_siam_gap = False
            self.selfflow_indep_noise = False

        # DINO/SwAV prototype-clustering SSL (method ②, 2026-05-29).
        # Same two-view scaffold as cross-timestep (student noisy, teacher cleaner,
        # independent noise, teacher no_grad) but the cosine alignment is replaced
        # by a balanced Sinkhorn assignment to K prototypes + cross-entropy. The
        # Sinkhorn marginal constraint supplies the inter-sample discriminative
        # pressure that cosine alignment lacked.
        self.use_dino = getattr(args, 'use_dino', False)
        if self.use_dino:
            assert not self.use_asymflow, "use_dino is incompatible with use_asymflow"
            assert not self.use_blurring, "use_dino is incompatible with use_blurring"
            assert not self.use_cross_timestep, "use_dino is incompatible with use_cross_timestep"
            self.dino_align_layer = args.dino_align_layer
            self.dino_lambda_ssl = args.dino_lambda_ssl
            self.dino_sinkhorn_eps = args.dino_sinkhorn_eps
            self.dino_sinkhorn_iters = args.dino_sinkhorn_iters
            self.dino_student_temp = args.dino_student_temp
            embed_dim = self.net.hidden_size
            proj_dim = args.dino_proj_dim if args.dino_proj_dim > 0 else 256
            proj_hidden = args.dino_proj_hidden if args.dino_proj_hidden > 0 else 2048
            self.dino_head = PrototypeHead(
                embed_dim=embed_dim,
                proj_dim=proj_dim,
                proj_hidden=proj_hidden,
                n_prototypes=args.dino_n_prototypes,
            )
            n_blocks = len(self.net.blocks)
            assert 1 <= self.dino_align_layer <= n_blocks, (
                f"dino_align_layer must be in [1, {n_blocks}], got {self.dino_align_layer}")

        # Representation-Conditioned Flow Matching (method ①, 2026-05-29).
        # view A (cleaner) -> pooled align-layer feature -> bottleneck r ->
        # adaLN conditioning for view B (noisier) -> FM loss. r is trained purely
        # by the generative loss flowing back through it (no λ_ssl term). r-dropout
        # gives a null path so sampling matches the baseline class-conditional JiT.
        self.use_repcond = getattr(args, 'use_repcond', False)
        if self.use_repcond:
            assert not self.use_asymflow, "use_repcond is incompatible with use_asymflow"
            assert not self.use_blurring, "use_repcond is incompatible with use_blurring"
            assert not self.use_cross_timestep, "use_repcond is incompatible with use_cross_timestep"
            assert not self.use_dino, "use_repcond is incompatible with use_dino"
            self.repcond_align_layer = args.repcond_align_layer
            self.repcond_drop_prob = args.repcond_drop_prob
            self.repcond_lambda_var = args.repcond_lambda_var
            self.repcond_var_gamma = args.repcond_var_gamma
            self.repcond_head = RepCondHead(
                embed_dim=self.net.hidden_size,
                hidden_size=self.net.hidden_size,
                bottleneck_dim=args.repcond_bottleneck_dim,
                noise_std=args.repcond_noise_std,
            )
            n_blocks = len(self.net.blocks)
            assert 1 <= self.repcond_align_layer <= n_blocks, (
                f"repcond_align_layer must be in [1, {n_blocks}], got {self.repcond_align_layer}")

        # Encoder-free FID regularizers (2026-05-29). Both are lightweight aux
        # terms on the SINGLE standard FM forward (no teacher / no extra params),
        # added to improve generative FID — not representation quality.
        #   - Dispersive Loss: repel intermediate features across the batch.
        #   - Contrastive Flow Matching (ΔFM): repel predicted velocity from
        #     other samples' target velocities.
        # They can be enabled independently or together, and stack on baseline JiT.
        self.use_dispersive = getattr(args, 'use_dispersive', False)
        self.use_contrastive_fm = getattr(args, 'use_contrastive_fm', False)
        self.use_fm_reg = self.use_dispersive or self.use_contrastive_fm
        if self.use_fm_reg:
            assert not (self.use_asymflow or self.use_blurring or self.use_cross_timestep
                        or self.use_dino or self.use_repcond), (
                "FM regularizers (dispersive / contrastive_fm) attach to the standard "
                "FM path; disable the other SSL/asymflow/blurring modes to use them.")
            self.dispersive_lambda = args.dispersive_lambda
            self.dispersive_tau = args.dispersive_tau
            self.dispersive_metric = args.dispersive_metric
            self.dispersive_layer = args.dispersive_layer
            self.contrastive_fm_lambda = args.contrastive_fm_lambda
            n_blocks = len(self.net.blocks)
            if self.use_dispersive:
                assert 1 <= self.dispersive_layer <= n_blocks, (
                    f"dispersive_layer must be in [1, {n_blocks}], got {self.dispersive_layer}")

        # Self-Consistent Flow (SCF, 2026-05-29) — ORIGINAL FID regularizer.
        # Exploits the linear-flow identity that the conditional velocity v = x0 - e
        # is CONSTANT along a trajectory (z_t = t*x + (1-t)*e is linear in t). We
        # enforce that constancy as an online self-supervised signal, evaluated at
        # the model's OWN self-generated next point (the off-manifold point the ODE
        # sampler actually visits) — closing the train/sampling gap (exposure bias)
        # and straightening the flow without offline reflow data. No external
        # encoder, no labels beyond the class already used. See _forward_scf.
        self.use_scf = getattr(args, 'use_scf', False)
        if self.use_scf:
            assert not (self.use_asymflow or self.use_blurring or self.use_cross_timestep
                        or self.use_dino or self.use_repcond or self.use_fm_reg), (
                "use_scf attaches to the standard FM path; disable the other modes.")
            self.scf_lambda = args.scf_lambda
            self.scf_delta_max = args.scf_delta_max

        # Pairwise Velocity Identity (PVI, 2026-05-29) — ORIGINAL FID regularizer.
        # With SHARED noise e and SHARED t, two samples satisfy the EXACT identity
        # v_i - v_j = x_i - x_j (since v = x - e). At high noise z_i ≈ z_j (inputs
        # nearly coincide) yet the velocities must differ by the full x_i - x_j,
        # so this forces the field to stay content-DISCRIMINATIVE exactly where FM
        # regresses toward the mean (the over-smoothing / mode-averaging that hurts
        # FID). Weighted by t to stay well-posed near the noise end. See _forward_pvi.
        self.use_pvi = getattr(args, 'use_pvi', False)
        if self.use_pvi:
            assert not (self.use_asymflow or self.use_blurring or self.use_cross_timestep
                        or self.use_dino or self.use_repcond or self.use_fm_reg or self.use_scf), (
                "use_pvi attaches to the standard FM path; disable the other modes.")
            self.pvi_lambda = args.pvi_lambda

        # Time-Marginal Moment Consistency (TMC, 2026-05-29) — ORIGINAL FID regularizer.
        # Two independent noisings of the same batch at (t_s noisier, t_t cleaner).
        # Instead of forcing per-sample x0-estimates equal (wrong: the high-noise
        # posterior mean SHOULD be blurry — forcing equality kills diversity), we
        # only align the SECOND moment: the across-batch variance of the implied
        # clean-image estimate at t_s is pushed toward that at the cleaner t_t
        # (stop-grad). This counters variance-shrinkage / over-smoothing at high
        # noise while preserving per-sample stochasticity. See _forward_tmc.
        self.use_tmc = getattr(args, 'use_tmc', False)
        if self.use_tmc:
            assert not (self.use_asymflow or self.use_blurring or self.use_cross_timestep
                        or self.use_dino or self.use_repcond or self.use_fm_reg
                        or self.use_scf or self.use_pvi), (
                "use_tmc attaches to the standard FM path; disable the other modes.")
            self.tmc_lambda = args.tmc_lambda

        # SMP-v2 — Self-supervised Manifold Pull (2026-06-19). A tiny, gradient-
        # ISOLATED, encoder-free, teacher-free denoising autoencoder D co-trained on
        # the SAME clean ImageNet, used ONLY at sampling to add a bounded image-space
        # pull D(x_pred_g)-x_pred_g to the guided velocity. The trunk FM forward and
        # class conditioning are BYTE-IDENTICAL to baseline (D's loss depends only on
        # x and smp_net -> the trunk gets zero gradient from L_D; D gets zero gradient
        # from the FM loss). SMP can stack on ANY base forward (it wraps forward()
        # AFTER the base dispatch). --use_smp default off => baseline.
        self.use_smp = getattr(args, 'use_smp', False)
        if self.use_smp:
            self.smp_beta = getattr(args, 'smp_beta', 0.3)
            self.smp_tau = getattr(args, 'smp_tau', 0.6)
            self.smp_lambda = getattr(args, 'smp_lambda', 1.0)
            self.smp_gamma = getattr(args, 'smp_gamma', 0.5)
            self.smp_corrupt_lo = getattr(args, 'smp_corrupt_lo', 0.6)
            self.smp_corrupt_hi = getattr(args, 'smp_corrupt_hi', 1.0)
            self.smp_random_d = getattr(args, 'smp_random_d', False)
            self.smp_blur = getattr(args, 'smp_blur', False)
            self.smp_blur_sigma = getattr(args, 'smp_blur_sigma', 1.0)
            # CONTROL SMOOTH (--smp_blur): no learned D is built; sampling uses a
            # fixed Gaussian blur in place of D. Otherwise build the small AE.
            if not self.smp_blur:
                self.smp_net = SMPDenoiser(
                    in_channels=self.net.in_channels,
                    width=getattr(args, 'smp_width', 64),
                )
                # CONTROL RAND (--smp_random_d): freeze D so it is NEVER trained and
                # gets NO gradient (random-weight prior). add_weight_decay /
                # named_parameters skip requires_grad=False params, so a frozen
                # smp_net stays out of the optimizer (EMA still tracks all params).
                if self.smp_random_d:
                    for p in self.smp_net.parameters():
                        p.requires_grad_(False)

    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def _sample_ret_lambda(self, n, device):
        """RET strength per sample: s ~ Beta(a, a) * ret_max, shape (n,).
        In 'mixup' mode this is the mixup weight λ; in 'conv' mode it is the
        additive low-frequency Gaussian scale σ. Beta(a, a) is symmetric on
        [0, 1] (a=2 -> bell-shaped, mass near 0.5); scaling by ret_max caps the
        broadening so the null target stays a mild, higher-entropy reference."""
        beta = torch.distributions.Beta(self.ret_beta_a, self.ret_beta_a)
        lam = beta.sample((n,)).to(device) * self.ret_max
        return lam

    def _get_ret_dct_M(self):
        if self._ret_owns_dct:
            return self.ret_dct_M
        return self.net.x_embedder.dct_M

    def _ret_tgate(self, t):
        """RET-S guidance-band t-gate: Hermite smoothstep s^2*(3-2s) over
        [low, low+delta]. Returns 0 for t<low, the smooth ramp on [low, low+delta],
        and 1 for t>=low+delta. Confines the null-branch broadening to (the start
        of) the cfg guidance band (launches set --interval_min == ret_tgate_low).
        t: (B,) -> (B,)."""
        low, delta = self.ret_tgate_low, self.ret_tgate_delta
        s = ((t - low) / max(delta, 1e-6)).clamp(0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    def _ret_broaden_target(self, x, labels_dropped, t):
        """Shared RET (Reference-Entropy Tilting) target broadening, used by both
        _forward_standard and _forward_cross_timestep.

        Returns (x_tgt, scale). When RET is active (self.use_ret and ret_max>0 and
        self.training), x_tgt is the RET-broadened clean target on the NULL
        (label-dropped) rows only — conditional rows stay BYTE-IDENTICAL to x
        (scale==0 there). When inactive, returns (x, None) WITHOUT any RNG draw, so
        the caller's draw order is preserved exactly.

        t is the ALREADY-reshaped (B,1,1,1) timestep tensor the caller drew; the
        helper itself does NOT draw t or e (the caller owns those), so the active
        RNG order is: caller draws t -> helper draws (ret_lambda, then perm/white)
        -> caller draws e — matching the original _forward_standard exactly.

        Modes:
          'mixup' — x_tgt = (1-λ)·x + λ·x[perm], a per-sample Beta-weighted mixup.
          'conv'  — x_tgt = x + σ·ξ where ξ is a unit-std smooth low-frequency
                    Gaussian field (IDCT of a low-band-masked white DCT spectrum);
                    the conv mode additionally applies the guidance-band t-gate.
        """
        if not (self.use_ret and self.ret_max > 0 and self.training):
            return x, None
        is_null = (labels_dropped == self.num_classes)            # (B,) bool
        scale = self._sample_ret_lambda(x.size(0), device=x.device).to(x.dtype)
        scale = torch.where(is_null, scale, torch.zeros_like(scale))   # 0 for non-null rows
        # T-GATE (conv mode): ramp the broadening in over the cfg guidance band
        # (Hermite smoothstep on [low, low+delta]); launches set --interval_min
        # == ret_tgate_low so the broadening coincides with where cfg guides.
        # Applied AFTER is_null masking, BEFORE the (B,1,1,1) reshape.
        if self.ret_mode == 'conv':
            scale = scale * self._ret_tgate(t.flatten())
        scale = scale.view(-1, *([1] * (x.ndim - 1)))             # (B, 1, 1, 1)
        if self.ret_mode == 'mixup':
            perm = torch.randperm(x.size(0), device=x.device)
            x_tgt = (1 - scale) * x + scale * x[perm]
        else:  # 'conv': additive low-frequency Gaussian field
            eps = 1e-6
            white = torch.randn_like(x)
            dct_M = self._get_ret_dct_M()
            M_b = self.ret_lf_mask.unsqueeze(0).expand(x.size(0), -1)   # (B, P*P)
            xi = apply_frequency_mask(white, M_b, self.ret_patch_size,
                                      dct_M, self.ret_in_channels)
            xi = xi / xi.flatten(1).std(dim=1, keepdim=True).clamp_min(eps).view(
                -1, *([1] * (x.ndim - 1)))
            x_tgt = x + scale * xi
        return x_tgt, scale

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)

    def forward(self, x, labels):
        out = self._forward_dispatch(x, labels)
        # SMP-v2 training integration. Done AFTER the base dispatch so:
        #   (1) the base forward already drew its t / e from the RNG stream, and
        #       the SMP corruption (a, xi) is drawn here AFTER -> the trunk
        #       forward's RNG stream is UNCHANGED -> trunk forward bit-identical.
        #   (2) L_D = _smp_train_loss(x) depends ONLY on x and self.smp_net (never
        #       on any trunk output), and smp_net params are DISJOINT from the trunk
        #       net params, so (loss_base + smp_lambda*L_D).backward() gives the
        #       trunk params gradient ONLY from loss_base -> `net` grads are
        #       bit-identical to baseline, and smp_net gets ZERO grad from the FM
        #       loss. (Assertable unit test: same seed, one step with/without
        #       --use_smp; `net` param grads identical; smp_net params get zero grad
        #       from the FM loss.)
        # Skipped when smp_random_d (frozen D, never trained) or smp_blur (no D).
        if (self.use_smp and self.training
                and not self.smp_random_d and not self.smp_blur):
            loss, extras = self._normalize_out(out)
            L_D = self._smp_train_loss(x)
            loss = loss + self.smp_lambda * L_D
            extras.setdefault('_log', {})['smp_loss'] = L_D.detach()
            return loss, extras
        return out

    def _forward_dispatch(self, x, labels):
        if self.use_selfflow:
            # L_rep on => full Self-Flow (Dual-Timestep + cross-view alignment).
            # Otherwise => Dual-Timestep scheduling only (paper Fig. 2b).
            if self.selfflow_lambda_rep > 0:
                return self._forward_selfflow_rep(x, labels)
            return self._forward_selfflow(x, labels)
        if self.use_cross_timestep:
            return self._forward_cross_timestep(x, labels)
        if self.use_dino:
            return self._forward_dino(x, labels)
        if self.use_repcond:
            return self._forward_repcond(x, labels)
        if self.use_fm_reg:
            return self._forward_fm_reg(x, labels)
        if self.use_scf:
            return self._forward_scf(x, labels)
        if self.use_pvi:
            return self._forward_pvi(x, labels)
        if self.use_tmc:
            return self._forward_tmc(x, labels)
        if self.use_asymflow:
            return self._forward_asymflow(x, labels)
        if self.use_blurring:
            return self._forward_blurring(x, labels)
        return self._forward_standard(x, labels)

    @staticmethod
    def _normalize_out(out):
        """Normalize a base-forward return to (loss, extras_dict).

        Base forwards return either (loss, rate_or_None) (baseline / DCT path) or
        (loss, extras_dict) (RET / asymflow / SSL paths). When extras is a dict it
        is returned as-is (so its 'rate', 't_per_sample', '_log', ... survive for
        the engine); otherwise a fresh extras dict is built carrying the rate (kept
        under 'rate' so the engine's V5/V6 Lagrangian path still works).
        """
        loss, second = out
        if isinstance(second, dict):
            return loss, second
        extras = {'denoise_loss': loss.detach()}
        if second is not None:
            extras['rate'] = second
        return loss, extras

    def _smp_train_loss(self, x):
        """SMP data-prior denoising loss (gradient-isolated to smp_net).

        a ~ U(smp_corrupt_lo, smp_corrupt_hi), shaped (B,1,1,1); the clean-side
        corruption x_tilde = a*x + (1-a)*xi (xi ~ noise_scale*N(0,I)) matches the
        sampler's clean-side (1-t) noise scale. L_D = ||D(x_tilde)-x||^2 +
        gamma*||D(x)-x||^2 (the gamma term anchors clean fixed points so D does not
        over-smooth real images). Depends ONLY on x and self.smp_net -> the trunk
        receives zero gradient from this term."""
        lo, hi = self.smp_corrupt_lo, self.smp_corrupt_hi
        a = torch.rand(x.size(0), device=x.device, dtype=x.dtype) * (hi - lo) + lo
        a = a.view(-1, *([1] * (x.ndim - 1)))                         # (B, 1, 1, 1)
        xi = torch.randn_like(x) * self.noise_scale
        x_tilde = a * x + (1 - a) * xi
        L_D = F.mse_loss(self.smp_net(x_tilde), x)
        if self.smp_gamma > 0:
            L_D = L_D + self.smp_gamma * F.mse_loss(self.smp_net(x), x)
        return L_D

    # ----------------------------------------------------------------
    # AsymFlow helpers
    # ----------------------------------------------------------------
    def _get_dct_M(self):
        if self._asymflow_owns_dct:
            return self.asymflow_dct_M
        return self.net.x_embedder.dct_M

    def _get_asymflow_mask(self, t_scalar, batch_size):
        """Return M_t of shape (B, P*P) shared / (B, C*P*P) per-channel.
        V1: static, V2/V3/V4/V7: time-dependent (V7 uses 'boundary' schedule).
        """
        if self.asymflow_variant == 'v1':
            return self.asymflow_static_mask.unsqueeze(0).expand(batch_size, -1)
        # V2 / V3 / V4 / V7
        return time_dependent_freq_mask(
            t_scalar, self.patch_size, self.in_channels,
            min_rank_per_chan=self.asymflow_min_rank,
            max_rank_per_chan=self.asymflow_rank,
            schedule=self.asymflow_schedule,
            shared_channels=self.asymflow_shared_channels,
            t_star=self.asymflow_t_star,
        )

    def _forward_asymflow(self, x, labels):
        """Unified V1/V2/V3/V4/V5 forward.

        V1: static M, standard forward process (z = t*x + (1-t)*e).
        V2: M_t = time-dependent low-freq cutoff, standard forward.
        V3: M_t = time-dependent low-freq cutoff, AND forward uses x_eff = P_t x_0
            (couples blurring to AsymFlow projection); loss on FULL recovered v.
        V4: Same coupled forward as V3, BUT loss is computed ONLY in the subspace
            P_t. The complement target -Q_t e is *closed-form from z* (= -Q_t z /
            (1-t)) and need not be predicted.
        V5: Per-patch CONTENT-ADAPTIVE projection P_per_patch from a hard-concrete
            gate (the iter-1 DCTPatchEmbed gate), with Lagrangian rate constraint.
            Each patch chooses its own rank and direction. Forward is V1-style
            (no coupling); recovery uses the per-patch mask. The story:

                AsymFlow uses a global static P. We replace it with a per-patch
                P_phi(z, t) learned end-to-end with sparsity-controlled gates.
        V6: Same idea as V5 but with two fixes:
            (a) Standalone gate decoupled from input embedding (input uses
                BottleneckPatchEmbed; the gate is JUST for AsymFlow projection).
            (b) Equality Lagrangian (two-sided dual ascent) so rate is forced to
                exactly target_sparsity instead of just <= it; this prevents the
                gate from collapsing to 0 (V5's failure mode).
            Sampling-time: gate output is binarized to {0,1} to restore the strict
            AsymFlow recovery identity (P^2 = P).

        In all variants the network output is interpreted as v_A. V5/V6 dispatch
        to dedicated branches since their masks come from gates not from a
        precomputed schedule.
        """
        if self.asymflow_variant == 'v5':
            return self._forward_asymflow_v5(x, labels)
        if self.asymflow_variant == 'v6':
            return self._forward_asymflow_v6(x, labels)

        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)

        t_scalar = self.sample_t(bsz, device=x.device)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))                # (B, 1, 1, 1)

        M_t = self._get_asymflow_mask(t_scalar, bsz)
        dct_M = self._get_dct_M()

        # V3 / V4: forward uses blurred clean signal x_eff = P_t x_0.
        if self.asymflow_variant in ('v3', 'v4'):
            x_eff = project_subspace(x, M_t, self.patch_size, dct_M, self.in_channels)
        else:
            x_eff = x

        e = torch.randn_like(x) * self.noise_scale
        z = t * x_eff + (1 - t) * e
        v_target = (x_eff - z) / (1 - t).clamp_min(self.t_eps)      # = x_eff - e

        # Network output reinterpreted as v_A; V2/V3/V4/V7 pass M_t to the model.
        net_M_t = M_t if self.asymflow_variant in ('v2', 'v3', 'v4', 'v7') else None
        v_A_pred, _ = self.net(z, t_scalar, labels_dropped, M_t=net_M_t)

        if self.asymflow_variant == 'v4':
            # V4: loss ONLY in subspace. Complement target is -Q_t e, analytic at
            # sampling; no need to penalize / learn here.
            v_target_sub = project_subspace(v_target, M_t, self.patch_size, dct_M, self.in_channels)
            v_pred_sub   = project_subspace(v_A_pred, M_t, self.patch_size, dct_M, self.in_channels)
            loss_per_sample = ((v_target_sub - v_pred_sub) ** 2).mean(dim=(1, 2, 3))
        else:
            # V1/V2/V3/V7: standard full-MSE on the recovered v.
            v_pred = asymflow_recovery_v(
                v_A_pred, z, t, M_t,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
            loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))

        loss = loss_per_sample.mean()

        extras = {
            'denoise_loss': loss.detach(),
            'M_mean': M_t.mean().detach(),
            # for diagnostic logging (per-t-bucket loss accumulation)
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': loss_per_sample.detach(),
        }
        return loss, extras

    def _forward_asymflow_v5(self, x, labels):
        """V5: per-patch content-adaptive AsymFlow.

        Forward:    z = t * x_0 + (1-t) * e
        Network:    JiT (use_dct=True). DCTPatchEmbed.gate produces a per-patch
                    binary-ish mask m in {0,1}^D with Hard-Concrete; this mask
                    BOTH gates the input embedding AND defines P_per_patch.
        Mask access: self.net.x_embedder._last_mask is set inside the forward.
        Recovery:   v_hat = P v_A + (I-P)(v_A - z)/(1-t),   per-patch.
        Loss:       ||v - v_hat||^2  +  Lagrangian * rate   (Lagrangian applied by engine).

        Returns (denoise_loss, extras_with_rate). The engine sees `rate` in
        extras and applies the Lagrangian dual-ascent the same way it does for
        the standalone iter-1 (use_dct, no asymflow) path.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t_scalar = self.sample_t(x.size(0), device=x.device)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))

        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v_target = (x - z) / (1 - t).clamp_min(self.t_eps)        # = x - e

        # Network forward — use_dct=True path produces rate (mean expected_l0)
        # and stashes the per-patch mask on x_embedder._last_mask.
        v_A_pred, rate = self.net(z, t_scalar, labels_dropped)
        per_patch_mask = self.net.x_embedder._last_mask           # (B, N, D_full)

        dct_M = self._get_dct_M()
        v_pred = asymflow_recovery_v_per_patch(
            v_A_pred, z, t, per_patch_mask,
            patch_size=self.patch_size, dct_M=dct_M,
            in_chans=self.in_channels, t_eps=self.t_eps,
        )

        loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        denoise_loss = loss_per_sample.mean()

        extras = {
            'denoise_loss': denoise_loss.detach(),
            'M_mean': per_patch_mask.mean().detach(),
            'rate': rate,                                # tensor — engine adds Lagrangian
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': loss_per_sample.detach(),
        }
        # Return denoise_loss only; engine will add λ * rate to form the optimization target.
        return denoise_loss, extras

    def _forward_asymflow_v6(self, x, labels):
        """V6: per-patch content-adaptive AsymFlow with FIXED design.

        Fixes V5's two failure modes:
          (1) Input embedding goes through BottleneckPatchEmbed (NOT DCTPatchEmbed),
              so the gate is free to choose any sparsity without destroying the
              network's view of the input.
          (2) The Lagrangian on the gate's rate is two-sided (Equality), so rate
              is driven to exactly target_sparsity and the gate cannot collapse
              to zero (V5's failure mode).

        Forward:    z = t * x_0 + (1-t) * e
        Gate:       self.asymflow_v6_gate(z, t_scalar)  -> (mask, rate)
                    Independent of the network's input embedding.
        Network:    JiT (use_dct=False, BottleneckPatchEmbed). Output v_A_pred.
        Recovery:   v_hat = P v_A + (I-P)(v_A - z)/(1-t),   per-patch.
        Loss:       ||v - v_hat||^2  +  Lagrangian * rate  (engine adds Lagrangian).
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t_scalar = self.sample_t(x.size(0), device=x.device)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))

        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v_target = (x - z) / (1 - t).clamp_min(self.t_eps)

        # V6 gate (standalone) — sees z + t scalar, returns per-patch mask + rate.
        # Training: do NOT binarize (need gradients to flow through the mask).
        per_patch_mask, rate = self.asymflow_v6_gate(z, t_scalar)

        # Network with standard input embedding (BottleneckPatchEmbed). The mask
        # is NOT passed to the net here; V6 deliberately keeps the network
        # unaware of the gate during training, so it learns a robust v_A.
        v_A_pred, _ = self.net(z, t_scalar, labels_dropped)

        dct_M = self._get_dct_M()
        v_pred = asymflow_recovery_v_per_patch(
            v_A_pred, z, t, per_patch_mask,
            patch_size=self.patch_size, dct_M=dct_M,
            in_chans=self.in_channels, t_eps=self.t_eps,
        )

        loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        denoise_loss = loss_per_sample.mean()

        extras = {
            'denoise_loss': denoise_loss.detach(),
            'M_mean': per_patch_mask.mean().detach(),
            'rate': rate,                                # for Equality Lagrangian
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': loss_per_sample.detach(),
        }
        return denoise_loss, extras

    def _forward_standard(self, x, labels):
        """Original JiT + iter-1 path. Returns (loss, rate_or_None).

        RET (Reference-Entropy Tilting): when self.use_ret and ret_max > 0, the
        NULL (label-dropped) rows regress to a deliberately higher-entropy
        "broader" clean target. Two modes:
          'mixup' — x_tgt = (1-λ)·x + λ·x[perm], a per-sample Beta-weighted mixup
                    of two real clean images (regime-dependent; can SHARPEN the
                    reference at large λ/large t).
          'conv'  — x_tgt = x + σ·ξ where ξ is a unit-std SMOOTH low-frequency
                    Gaussian field (IDCT of a low-band-masked white DCT spectrum);
                    provably TEMPERS the reference (de Bruijn / EPI). DEFAULT.
        The CONDITIONAL rows are left BYTE-IDENTICAL to baseline (λ=σ=0 -> x_tgt=x).
        With use_ret False OR ret_max==0 this path is exactly the original baseline
        forward (returns (loss, rate)). Sampling is unchanged. When RET is active
        the return is (loss, extras) so the engine can log the per-mode broadening.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels

        # RET: build a higher-entropy target only for the null (dropped) rows.
        # Short-circuit when ret_max==0 so the tensor ops never run -> baseline.
        ret_active = self.use_ret and self.ret_max > 0 and self.training
        # Draw t FIRST (caller owns the t / e RNG draws), then broaden the target.
        # Active path RNG order: t -> RET draws (inside helper) -> e. Inactive path:
        # t -> (helper draws nothing) -> e. Both BYTE-IDENTICAL to the original.
        t = self.sample_t(x.size(0), device=x.device).view(-1, *([1] * (x.ndim - 1)))
        x_tgt, scale = self._ret_broaden_target(x, labels_dropped, t)

        e = torch.randn_like(x) * self.noise_scale

        z = t * x_tgt + (1 - t) * e
        v = (x_tgt - z) / (1 - t).clamp_min(self.t_eps)

        x_pred, rate = self.net(z, t.flatten(), labels_dropped)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        loss = (v - v_pred) ** 2
        loss = loss.mean(dim=(1, 2, 3)).mean()

        if ret_active:
            is_null = (labels_dropped == self.num_classes)            # (B,) bool
            with torch.no_grad():
                null_n = is_null.sum().clamp_min(1)
                # Mean effective broadening on null rows (λ in mixup, σ in conv).
                scale_null_mean = (scale.flatten() * is_null.to(scale.dtype)).sum() / null_n
            extras = {
                'denoise_loss': loss.detach(),
                'rate': rate,
                't_per_sample': t.flatten().detach(),
                'loss_per_sample': ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).detach(),
                '_log': {
                    'fm_loss': loss.detach(),
                    'ret_scale_null': scale_null_mean.detach(),
                    'ret_null_frac': is_null.float().mean().detach(),
                },
            }
            return loss, extras

        return loss, rate

    def _forward_cross_timestep(self, x, labels):
        """Cross-timestep SSL: paired (t_s, t_t) with t_t > t_s (teacher cleaner
        under JiT's z = t*x + (1-t)*e convention).

        Loss = FM(x_t_s) + λ_ssl · neg_cos(predictor(p_s, t_s, t_t), sg(p_t))
                         + λ_var · VICReg_var(p_s)

        FM loss is computed only on the student view (single-direction); the
        teacher forward is no_grad so it costs only a forward, not a backward.
        Labels are dropped ONCE and shared across both views, so SSL alignment
        is consistent under CFG dropout.

        Ablation flags:
          - shared_noise:   ε_t = ε_s   (SRA-like, same forward trajectory)
          - t_gap_max:      cap on (t_t - t_s); 1.0 = full, 0.2 = SRA-like
          - use_ema_teacher: teacher = EMA-tracked deepcopy of student backbone
          - align_layer_teacher: capture teacher feature at a different layer
        """
        if self.cross_ts_multilayer:
            return self._forward_cross_timestep_multilayer(x, labels)
        bsz = x.size(0)
        labels_dropped = self.drop_labels(labels) if self.training else labels
        n_views = self.cross_ts_n_teacher_views

        # Paired timesteps. t_s ~ training distribution; each teacher view draws
        # its OWN t_t = t_s + k (k capped by t_gap_max) and its OWN noise. With
        # n_views==1 this is exactly the original single-view winner.
        t_s_scalar = self.sample_t(bsz, device=x.device)
        t_s = t_s_scalar.view(-1, *([1] * (x.ndim - 1)))

        # RET: broaden the clean target on NULL rows (gated by t_s). x_tgt replaces
        # x as the per-row clean target for BOTH the student FM target and the
        # teacher SSL view(s) below, so student & teacher align to the SAME law.
        # When RET is inactive this returns (x, None) WITHOUT any RNG draw, so the
        # whole xts forward stays BYTE-IDENTICAL to before. Conditional rows have
        # scale==0 -> x_tgt==x byte-identical there even when RET is active.
        x_tgt, ret_scale = self._ret_broaden_target(x, labels_dropped, t_s)

        def _sample_tt():
            u = torch.rand(bsz, device=x.device)
            gap = u * torch.minimum(
                torch.full_like(t_s_scalar, self.cross_ts_t_gap_max),
                (1.0 - t_s_scalar),
            )
            return t_s_scalar + gap

        tt_scalars = [_sample_tt() for _ in range(max(1, n_views))]
        # Predictor sees the mean teacher timestep (== the single t_t when n_views==1).
        t_t_pred = tt_scalars[0] if n_views <= 1 else torch.stack(tt_scalars, dim=0).mean(dim=0)

        # Student noisy view.
        eps_s = torch.randn_like(x) * self.noise_scale
        z_s = t_s * x_tgt + (1 - t_s) * eps_s
        v_target = (x_tgt - z_s) / (1 - t_s).clamp_min(self.t_eps)

        # Student forward (gradient flows). Captures intermediate feat at the
        # student alignment layer via self.net._last_feat. Also captures the global
        # (in-context) tokens at cls_ssl_layer when CLS-SSL is on — RIDING THIS SAME
        # FM forward (no extra forward).
        _cap_global = self.cls_ssl_layer if self.use_cls_ssl else None
        x_pred, _ = self.net(z_s, t_s_scalar, labels_dropped,
                             capture_feat_layer=self.cross_ts_align_layer,
                             capture_global_layer=_cap_global)
        feat_s = self.net._last_feat
        v_pred = (x_pred - z_s) / (1 - t_s).clamp_min(self.t_eps)
        fm_loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # Student SSL head FIRST (gradient flows through projector + predictor).
        # Done BEFORE the teacher no_grad block so the projector / predictor
        # parameters enter the autograd graph before any no_grad use; otherwise
        # DDP's bucket setup can mis-flag projector params as unused.
        p_s = self.cross_ts_head.project(feat_s)
        q_s = self.cross_ts_head.predict(p_s, t_s_scalar, t_t_pred)

        # Global-CLS SSL student head (same DDP-ordering reason: before the no_grad teacher).
        if self.use_cls_ssl:
            g_s = self.net._last_global
            p_s_cls = self.cls_head.project(g_s)
            q_s_cls = self.cls_head.predict(p_s_cls, t_s_scalar, t_t_pred)

        # Teacher forward(s) (no_grad). MC3: average M independent wide-gap,
        # independent-noise teacher views in projection space (L2-normalize each
        # view before averaging -> directional mean -> lower-variance, non-gameable
        # alignment target). n_views==1 reduces to the original single view, byte
        # for byte (no normalize, raw projection — the alignment loss normalizes).
        teacher_backbone = self.teacher_net if self.cross_ts_use_ema_teacher else self.net
        with torch.no_grad():
            p_t_sum = None
            for tt in tt_scalars:
                tt_v = tt.view(-1, *([1] * (x.ndim - 1)))
                eps_t = eps_s if self.cross_ts_shared_noise else torch.randn_like(x) * self.noise_scale
                z_t = tt_v * x_tgt + (1 - tt_v) * eps_t
                teacher_backbone(z_t, tt, labels_dropped,
                                 capture_feat_layer=self.cross_ts_align_layer_teacher,
                                 capture_global_layer=_cap_global)
                p_t_m = self.cross_ts_head.project(teacher_backbone._last_feat)
                if n_views > 1:
                    p_t_m = F.normalize(p_t_m, dim=-1, eps=1e-6)
                p_t_sum = p_t_m if p_t_sum is None else p_t_sum + p_t_m
            p_t = p_t_sum / len(tt_scalars)
            if self.use_cls_ssl:
                p_t_cls = self.cls_head.project(teacher_backbone._last_global)

        ssl_loss = cross_timestep_alignment_loss(q_s, p_t)
        var_loss = vicreg_variance_loss(p_s, gamma=self.cross_ts_var_gamma)

        total_loss = (
            fm_loss
            + self.cross_ts_lambda_ssl * ssl_loss
            + self.cross_ts_lambda_var * var_loss
        )

        # Global-CLS SSL term (additive; rides the FM forward, no extra forward).
        if self.use_cls_ssl:
            cls_ssl_loss = cross_timestep_alignment_loss(q_s_cls, p_t_cls)
            # Per-slot VICReg (across batch, per global-token slot) — catches the
            # constant-register collapse that the pooled VICReg hides for small M.
            cls_var = vicreg_perslot_loss(p_s_cls, gamma=self.cross_ts_var_gamma)
            total_loss = total_loss + self.cls_ssl_lambda * cls_ssl_loss + self.cls_ssl_lambda_var * cls_var
        else:
            cls_ssl_loss = torch.zeros((), device=x.device)
            cls_var = torch.zeros((), device=x.device)

        # XTS-Decorr: optional additive off-diagonal decorrelation on a FIXED
        # random projection of the backbone student feature (warmed in over the
        # first epochs via aux_warmup_mult). Bounded; cannot diverge.
        if self.cross_ts_lambda_decorr > 0:
            decorr_loss = offdiag_decorr_loss(feat_s, self.cross_ts_decorr_proj)
            total_loss = total_loss + (self.cross_ts_lambda_decorr * self.aux_warmup_mult) * decorr_loss
        else:
            decorr_loss = torch.zeros((), device=x.device)

        # JEPA-Flow: masked-token global-inference auxiliary (additive, default off).
        # A SECOND masked-context student forward predicts the clean-teacher's
        # features at the MASKED positions; the masked tokens carry only the learned
        # sentinel (no content), so matching the target requires attention from the
        # surviving context — true intra-image inference (the xts/SRA-missing piece).
        if self.use_jepa_flow:
            P = self.net.patch_size
            G = x.size(-1) // P
            N = G * G
            M = (torch.rand(bsz, N, device=x.device) < self.jepa_mask_ratio)   # (B,N) bool
            Mf = M.to(x.dtype)
            # Context (student-masked) forward at the student t_s, DEEP capture.
            # Falsifier (jepa_keep_content): skip the sentinel -> tokens keep content
            # -> should collapse to plain xts (self-denoising), proving the sentinel
            # is load-bearing.
            tok_mask = None if self.jepa_keep_content else Mf
            self.net(z_s, t_s_scalar, labels_dropped,
                     capture_feat_layer=self.jepa_student_layer, token_mask=tok_mask)
            feat_ctx = self.net._last_feat                                  # (B, N, hidden)
            p_ctx = self.jepa_head.project(feat_ctx)
            q_ctx = self.jepa_head.predict(p_ctx, t_s_scalar, t_t_pred)
            # Teacher: unmasked near-clean uniform view, independent noise, DEEP capture.
            with torch.no_grad():
                eps_tj = eps_s if self.cross_ts_shared_noise else torch.randn_like(x) * self.noise_scale
                t_hi = t_t_pred.view(-1, *([1] * (x.ndim - 1)))
                z_tj = t_hi * x + (1 - t_hi) * eps_tj
                teacher_backbone(z_tj, t_t_pred, labels_dropped,
                                 capture_feat_layer=self.jepa_teacher_layer, token_mask=None)
                p_tj = self.jepa_head.project(teacher_backbone._last_feat)
            q_n = F.normalize(q_ctx, dim=-1, eps=1e-6)
            t_n = F.normalize(p_tj.detach(), dim=-1, eps=1e-6)
            per_tok = -(q_n * t_n).sum(dim=-1)                              # (B, N)
            jepa_loss = (Mf * per_tok).sum() / Mf.sum().clamp_min(1.0)      # masked-only
            masked_feats = p_ctx[M]                                        # (n_masked, P)
            if masked_feats.numel() > 0:
                jepa_var = vicreg_variance_loss(masked_feats.unsqueeze(0), gamma=self.cross_ts_var_gamma)
            else:
                jepa_var = torch.zeros((), device=x.device)
            total_loss = total_loss + self.jepa_lambda * jepa_loss + self.jepa_lambda_var * jepa_var
        else:
            jepa_loss = torch.zeros((), device=x.device)
            jepa_var = torch.zeros((), device=x.device)

        # Diagnostic: per-dim std of the student projection (averaged over dims).
        # Cheap proxy for "is the projector collapsing" — if this falls below
        # var_gamma, VICReg is being violated.
        #
        # Collapse diagnostic 2 (proj_eff_rank): participation-ratio effective rank
        # of the student projection covariance. Logged for ALL cross-timestep runs so
        # the anti-collapse ablations (var=1 vs var=0) are directly comparable. Cheap +
        # robust: subsample rows, fp32, no_grad, guarded against tiny batches.
        with torch.no_grad():
            p_s_flat = p_s.detach().reshape(-1, p_s.size(-1))
            p_s_std_mean = torch.sqrt(p_s_flat.var(dim=0) + 1e-4).mean()
            # Effective rank (participation ratio) of the P x P projection covariance.
            xr = p_s_flat.float()                                       # (M, P)
            if xr.size(0) > 4096:
                idx = torch.randperm(xr.size(0), device=xr.device)[:4096]
                xr = xr[idx]
            if xr.size(0) >= 2:
                xr = xr - xr.mean(dim=0, keepdim=True)
                cov = (xr.t() @ xr) / (xr.size(0) - 1)                  # (P, P)
                # eigvalsh has no bf16 CUDA kernel, and autocast downcasts the
                # matmul above to bf16 -- force fp32 before the eigendecomposition.
                lam = torch.linalg.eigvalsh(cov.float()).clamp_min(0.0)  # (P,)
                eff_rank = (lam.sum() ** 2) / (lam.pow(2).sum() + 1e-12)
            else:
                eff_rank = torch.zeros((), device=p_s.device)

        extras = {
            'denoise_loss': fm_loss.detach(),
            'fm_loss': fm_loss.detach(),
            'ssl_loss': ssl_loss.detach(),
            'var_loss': var_loss.detach(),
            'decorr_loss': decorr_loss.detach(),
            'jepa_loss': jepa_loss.detach(),
            'jepa_var': jepa_var.detach(),
            'cls_ssl_loss': cls_ssl_loss.detach(),
            'cls_var': cls_var.detach(),
            'p_s_std': p_s_std_mean.detach(),
            'proj_eff_rank': eff_rank.detach(),
            't_per_sample': t_s_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            't_t_per_sample': t_t_pred.detach(),
        }
        # RET logging: ret_scale is non-None only when RET is active. The engine
        # turns on use_generic_log whenever use_ret is set, and then unconditionally
        # iterates extras['_log'] — so a '_log' key MUST be present here when RET is
        # active (and is harmless to add: the engine only reads its values). Mirrors
        # _forward_standard's _log (mean null-row broadening + null fraction).
        if ret_scale is not None:
            is_null = (labels_dropped == self.num_classes)            # (B,) bool
            with torch.no_grad():
                null_n = is_null.sum().clamp_min(1)
                scale_null_mean = (ret_scale.flatten() * is_null.to(ret_scale.dtype)).sum() / null_n
            extras['_log'] = {
                'fm_loss': fm_loss.detach(),
                'ret_scale_null': scale_null_mean.detach(),
                'ret_null_frac': is_null.float().mean().detach(),
            }
        return total_loss, extras

    def _forward_cross_timestep_multilayer(self, x, labels):
        """Multi-layer cross-timestep alignment (Path B): align SEVERAL
        student->teacher layer pairs simultaneously, each with its own head.
        Pure geometry enrichment of the proven single-pair winner — same loss
        form (neg-cosine + VICReg), one student forward + one teacher forward.
        Per-pair losses are AVERAGED so λ_ssl / λ_var keep their single-pair scale.
        """
        # NOTE: RET is NOT wired into this multi-layer path — the from-scratch
        # xts-4to18 + RET-S config uses the single-view _forward_cross_timestep
        # above. Wire _ret_broaden_target here too if RET is ever combined with
        # cross_ts_multilayer.
        bsz = x.size(0)
        labels_dropped = self.drop_labels(labels) if self.training else labels
        student_layers = self.cross_ts_align_layers
        teacher_layers = self.cross_ts_align_layers_teacher
        K = len(student_layers)

        # Paired timesteps (single teacher view, full-range gap capped by t_gap_max).
        t_s_scalar = self.sample_t(bsz, device=x.device)
        t_s = t_s_scalar.view(-1, *([1] * (x.ndim - 1)))
        u = torch.rand(bsz, device=x.device)
        gap = u * torch.minimum(
            torch.full_like(t_s_scalar, self.cross_ts_t_gap_max),
            (1.0 - t_s_scalar),
        )
        t_t_scalar = t_s_scalar + gap

        eps_s = torch.randn_like(x) * self.noise_scale
        z_s = t_s * x + (1 - t_s) * eps_s
        v_target = (x - z_s) / (1 - t_s).clamp_min(self.t_eps)

        # Student forward (grad) capturing ALL student layers in one pass.
        x_pred, _ = self.net(z_s, t_s_scalar, labels_dropped,
                             capture_feat_layers=set(student_layers))
        # Copy the dict, do not alias it. Under the default stop-grad teacher,
        # teacher_backbone IS self.net, and its forward reassigns self._last_feats.
        # That currently rebinds rather than clears, so aliasing happens to survive,
        # but relying on that is fragile — one `.clear()` in model_jit.py would empty
        # feats_s out from under us. The tensors themselves are shared (no copy cost);
        # only the mapping is snapshotted.
        feats_s = dict(self.net._last_feats)
        v_pred = (x_pred - z_s) / (1 - t_s).clamp_min(self.t_eps)
        fm_loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # Student heads FIRST (DDP bucket-ordering: head params must enter the graph
        # in a grad context before the no_grad teacher use).
        q_list, p_s_list = [], []
        for k, sl in enumerate(student_layers):
            p_s = self.xts_heads[k].project(feats_s[sl])
            q_list.append(self.xts_heads[k].predict(p_s, t_s_scalar, t_t_scalar))
            p_s_list.append(p_s)

        # Teacher forward (no_grad), cleaner timestep, shared-weight backbone.
        teacher_backbone = self.teacher_net if self.cross_ts_use_ema_teacher else self.net
        with torch.no_grad():
            eps_t = eps_s if self.cross_ts_shared_noise else torch.randn_like(x) * self.noise_scale
            t_t = t_t_scalar.view(-1, *([1] * (x.ndim - 1)))
            z_t = t_t * x + (1 - t_t) * eps_t
            teacher_backbone(z_t, t_t_scalar, labels_dropped,
                             capture_feat_layers=set(teacher_layers))
            feats_t = teacher_backbone._last_feats
            p_t_list = [self.xts_heads[k].project(feats_t[tl])
                        for k, tl in enumerate(teacher_layers)]

        ssl_loss = sum(cross_timestep_alignment_loss(q_list[k], p_t_list[k])
                       for k in range(K)) / K
        var_loss = sum(vicreg_variance_loss(p_s_list[k], gamma=self.cross_ts_var_gamma)
                       for k in range(K)) / K

        total_loss = (
            fm_loss
            + self.cross_ts_lambda_ssl * ssl_loss
            + self.cross_ts_lambda_var * var_loss
        )

        with torch.no_grad():
            # Collapse diagnostics, averaged over the K heads (the single-pair path
            # reports the same two quantities for its one head, so the wandb panels
            # line up across single- and multi-layer runs).
            stds, ranks = [], []
            for p in p_s_list:
                pf = p.detach().reshape(-1, p.size(-1))
                stds.append(torch.sqrt(pf.var(dim=0) + 1e-4).mean())
                xr = pf.float()
                if xr.size(0) > 4096:
                    # Deterministic stride subsample: unlike torch.randperm this
                    # consumes no RNG, so adding this diagnostic cannot perturb the
                    # training noise stream.
                    xr = xr[:: max(1, xr.size(0) // 4096)][:4096]
                if xr.size(0) >= 2:
                    xr = xr - xr.mean(dim=0, keepdim=True)
                    cov = (xr.t() @ xr) / (xr.size(0) - 1)
                    # eigvalsh has no bf16 CUDA kernel and autocast downcasts the
                    # matmul above; force fp32 before the eigendecomposition.
                    lam = torch.linalg.eigvalsh(cov.float()).clamp_min(0.0)
                    ranks.append((lam.sum() ** 2) / (lam.pow(2).sum() + 1e-12))
            p_s_std_mean = torch.stack(stds).mean()
            eff_rank = (torch.stack(ranks).mean() if ranks
                        else torch.zeros((), device=x.device))

        extras = {
            'denoise_loss': fm_loss.detach(),
            'fm_loss': fm_loss.detach(),
            'ssl_loss': ssl_loss.detach(),
            'var_loss': var_loss.detach(),
            'p_s_std': p_s_std_mean.detach(),
            'proj_eff_rank': eff_rank.detach(),
            't_per_sample': t_s_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            't_t_per_sample': t_t_scalar.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'ssl_loss': ssl_loss.detach(),
                'var_loss': var_loss.detach(),
                'p_s_std': p_s_std_mean.detach(),
                'proj_eff_rank': eff_rank.detach(),
                'n_pairs': torch.tensor(float(K), device=x.device),
            },
        }
        return total_loss, extras

    def _forward_selfflow(self, x, labels):
        """Self-Flow heterogeneous per-token noise on a single FM forward (Path A).

        A random subset (selfflow_mask_ratio) of patch tokens is noised at a NOISIER
        per-token timestep τ_m < t_s; the rest use the per-sample base t_s. The model
        is told each patch's τ via an additive per-token t-embedding (adaLN still
        carries the per-sample base t). The FM velocity target is x - e (constant in t
        for linear flow), so EVERY token has a valid target at its own noise level —
        the conditional velocity field is never starved ([[feedback_dont_starve_conditioning]]).
        The kept (cleaner) tokens give intra-image context the model must use to denoise
        the noisier masked tokens. Sampling is UNCHANGED (uniform t -> t_tokens=None).
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)
        P = self.net.patch_size
        G = x.size(-1) // P
        N = G * G

        # Per-sample base (kept-token) timestep; masked-token timestep is noisier.
        t_s = self.sample_t(bsz, device=x.device)                       # (B,)
        if self.selfflow_indep_t:
            t_m = self.sample_t(bsz, device=x.device)                   # independent draw
        else:
            t_m = t_s * torch.rand(bsz, device=x.device)                # strictly noisier: (0, t_s)

        mask = torch.rand(bsz, N, device=x.device) < self.selfflow_mask_ratio   # (B, N) bool
        T = torch.where(mask, t_m.unsqueeze(1), t_s.unsqueeze(1))        # (B, N) per-token t

        # Expand per-token t to pixel space: token n -> its P×P patch block.
        T_img = T.view(bsz, 1, G, G)
        T_img = T_img.repeat_interleave(P, dim=2).repeat_interleave(P, dim=3)    # (B,1,H,W)

        e = torch.randn_like(x) * self.noise_scale
        z = T_img * x + (1 - T_img) * e
        # Per-token velocity target. Algebraically (x - z)/(1-T) == x - e, but using
        # the SAME clamp_min(t_eps) denominator as the prediction (and as baseline
        # _forward_standard) keeps the high-t tail (t>1-t_eps) byte-consistent with
        # baseline FM — target and pred share the clamp, so x_pred still targets x.
        v_target = (x - z) / (1 - T_img).clamp_min(self.t_eps)

        x_pred, _ = self.net(z, t_s, labels_dropped, t_tokens=T)
        v_pred = (x_pred - z) / (1 - T_img).clamp_min(self.t_eps)
        loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        loss = loss_per_sample.mean()

        with torch.no_grad():
            mask_frac = mask.float().mean()

        extras = {
            'denoise_loss': loss.detach(),
            't_per_sample': t_s.detach(),
            'loss_per_sample': loss_per_sample.detach(),
            '_log': {
                'fm_loss': loss.detach(),
                'mask_frac': mask_frac.detach(),
                't_m_mean': t_m.mean().detach(),
            },
        }
        return loss, extras

    def _forward_selfflow_rep(self, x, labels):
        """Full Self-Flow: Dual-Timestep Scheduling + cross-view feature alignment.

        Faithful port of Chefer et al. (2026) §3.3-3.4 to pixel-space JiT, with the
        one convention change JiT forces. Paper convention is x_t = (1-t)x_0 + t*x_1
        (t=1 pure noise); JiT is z = t*x_0 + (1-t)*e (t=1 CLEAN). So the paper's
        tau_min = min(t, s) — the CLEANER of the two draws — becomes tau_max = max
        here. Everything below is written in JiT convention; "cleaner" always means
        larger t.

        Paper Eq. 4-7, in JiT convention:
          1. draw two timesteps t, s ~ p(t)                                  (Eq. "1.")
          2. draw a mask M with ratio R_M <= 0.5                             (Eq. "2.")
          3. tau_i = s if i in M else t   -> the student's mixed input       (Eq. 4, 5)
             tau_clean = max(t, s)        -> the teacher's UNIFORM input
          4. L_rep = -cos( h(f_theta(x_tau, tau)),  f_theta'(x_tau_clean, tau_clean) )
                                                                             (Eq. 6)
          5. L = L_gen + gamma * L_rep                                       (Eq. 7)

        Two things distinguish this from our cross-timestep (xts) forward, and they
        are exactly what the comparison is meant to isolate:
          * the STUDENT sees heterogeneous per-token noise (xts's student view is
            uniformly noised), so matching the teacher requires reading the cleaner
            tokens to infer the noisier ones — intra-image inference;
          * the TEACHER sees a uniformly-noised image at the cleaner of the two
            draws, so the two views share x_0 but differ in per-token corruption.

        The generative loss is the Dual-Timestep per-token FM loss (every token keeps
        a valid velocity target at its own tau, so the conditional field is never
        starved), identical to _forward_selfflow.

        Teacher is EMA when --cross_timestep_use_ema_teacher (the paper's choice,
        decay 0.9999), else the live network under stop-grad (our JiT-L/16 finding).
        The alignment head, its layer pair, and the projector variant are supplied by
        the cross-timestep flags, so this shares one head implementation with xts and
        the two methods stay parameter-matched.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)
        P = self.net.patch_size
        G = x.size(-1) // P
        N = G * G

        # --- 1. two timesteps; 2. mask; 3. the dual-timestep vector tau -----------
        # Self-Flow draws t, s ~ p(t) INDEPENDENTLY, so the pair straddles whatever
        # gap the training distribution happens to give. SiamFlow instead draws a
        # student t_s and then a teacher at t_s + U*(1-t_s), which guarantees a
        # cleaner teacher and lets us cap the gap. selfflow_siam_gap selects the
        # SiamFlow pairing while keeping the dual-timestep student view — that is the
        # "masking stacked onto SiamFlow" arm, isolating the view construction from
        # the timestep pairing.
        if self.selfflow_siam_gap:
            # SiamFlow pairing: a student level t_s and a strictly cleaner partner.
            # The partner is the TEACHER's level and must NOT leak into the student's
            # own per-token tau — in SiamFlow the t_s+U(1-t_s) draw never touches the
            # generative loss. So the student's tokens straddle t_s: unmasked tokens
            # stay AT t_s (exactly SiamFlow's student view) and only the masked
            # minority is pushed noisier, into (0, t_s). That keeps this arm a change
            # of the student's VIEW alone, which is the whole point of the arm.
            t_base = self.sample_t(bsz, device=x.device)
            u = torch.rand(bsz, device=x.device)
            gap = u * torch.minimum(
                torch.full_like(t_base, self.cross_ts_t_gap_max),
                (1.0 - t_base),
            )
            t_clean = t_base + gap              # teacher level (alignment only)
            t_lo = t_base * torch.rand(bsz, device=x.device)   # masked tokens: noisier
            tau_masked, tau_kept = t_lo, t_base
            t_adaln = t_base
            t_noisy = t_lo
        else:
            # Paper §3.3: "Sample two timesteps: t, s ~ p(t)"; Eq. 4 assigns s to the
            # masked set and t otherwise. t and s are EXCHANGEABLE — there is no
            # min/max on the student side. That exchangeability is exactly what gives
            # Dual-Timestep Scheduling the property the paper names as its central
            # virtue: "while maintaining the marginal timestep distribution per
            # token." Sorting here would make the masked marginal min(t,s) and the
            # unmasked marginal max(t,s); under this repo's p(t) that shifts the
            # per-token mean from 0.332 to 0.376 at R_M=0.25, i.e. the generative
            # loss would train on systematically cleaner images than baseline and
            # SiamFlow, confounding the FID comparison with a different training
            # distribution. Only the TEACHER takes an extremum (paper's tau_min,
            # which is max here because JiT inverts t).
            t_a = self.sample_t(bsz, device=x.device)                    # (B,)  "t"
            t_b = self.sample_t(bsz, device=x.device)                    # (B,)  "s"
            tau_masked, tau_kept = t_b, t_a
            t_clean = torch.maximum(t_a, t_b)    # paper tau_min -> teacher level
            t_noisy = torch.minimum(t_a, t_b)    # logging only
            # adaLN gets a per-sample scalar; use the unmasked majority's level so the
            # conditioning distribution stays p(t) rather than the shifted max.
            t_adaln = t_a

        mask = torch.rand(bsz, N, device=x.device) < self.selfflow_mask_ratio
        T = torch.where(mask, tau_masked.unsqueeze(1), tau_kept.unsqueeze(1))   # (B, N)

        # Per-token tau -> pixel space (token n covers its PxP block; row-major,
        # matching x_embedder's flatten(2).transpose(1,2) and unpatchify).
        T_img = T.view(bsz, 1, G, G).repeat_interleave(P, dim=2).repeat_interleave(P, dim=3)

        # --- student view: heterogeneously noised (Eq. 5) -------------------------
        e_s = torch.randn_like(x) * self.noise_scale
        z_s = T_img * x + (1 - T_img) * e_s
        v_target = (x - z_s) / (1 - T_img).clamp_min(self.t_eps)

        # adaLN carries a per-sample base timestep; t_tokens carries each patch's own
        # tau additively. t_adaln is the unmasked majority's level, so the per-sample
        # conditioning distribution matches baseline/SiamFlow (see the comment above);
        # the per-token embedding then acts as a correction on the masked minority.
        x_pred, _ = self.net(z_s, t_adaln, labels_dropped,
                             t_tokens=T,
                             capture_feat_layer=self.cross_ts_align_layer)
        feat_s = self.net._last_feat
        v_pred = (x_pred - z_s) / (1 - T_img).clamp_min(self.t_eps)
        fm_loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # --- student head first (DDP bucket ordering, as in _forward_cross_timestep)
        p_s = self.cross_ts_head.project(feat_s)
        q_s = self.cross_ts_head.predict(p_s, t_noisy, t_clean)

        # --- teacher view: UNIFORMLY noised at the cleaner draw (Eq. 6) -----------
        # NOISE DRAW — the one place a faithful port has a real choice to make.
        # Paper Eq. 5 is x_tau = diag(1-tau) x_0 + diag(tau) x_1 with a SINGLE x_1
        # shared by both views, so the paper's student and teacher differ ONLY by the
        # per-token timestep: on unmasked tokens (a 1-R_M = 0.75 majority) the two
        # inputs are then bit-identical, and the alignment there is trivially
        # satisfiable without reading image content. Our shared-vs-independent noise
        # ablation measured exactly this shortcut on the whole-image construction
        # (shared 2.36 vs independent 2.18).
        # Default here is the PAPER's shared draw, so the reproduction is faithful.
        # --selfflow_indep_noise switches to an independent teacher draw, which is our
        # fix rather than the paper's method; report it as a variant, not as Self-Flow.
        teacher_backbone = self.teacher_net if self.cross_ts_use_ema_teacher else self.net
        with torch.no_grad():
            t_clean_img = t_clean.view(-1, *([1] * (x.ndim - 1)))
            e_t = torch.randn_like(x) * self.noise_scale if self.selfflow_indep_noise else e_s
            z_t = t_clean_img * x + (1 - t_clean_img) * e_t
            teacher_backbone(z_t, t_clean, labels_dropped,
                             capture_feat_layer=self.cross_ts_align_layer_teacher)
            p_t = self.cross_ts_head.project(teacher_backbone._last_feat)

        rep_loss = cross_timestep_alignment_loss(q_s, p_t)
        var_loss = vicreg_variance_loss(p_s, gamma=self.cross_ts_var_gamma)

        # Eq. 7 (plus our VICReg guard, which is load-bearing on the stop-grad path).
        total_loss = (
            fm_loss
            + self.selfflow_lambda_rep * rep_loss
            + self.cross_ts_lambda_var * var_loss
        )

        with torch.no_grad():
            p_s_std = p_s.float().reshape(-1, p_s.size(-1)).std(dim=0).mean()

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_clean.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            # These four must be TOP-LEVEL, not nested in '_log': the engine reads
            # extras['fm_loss'] etc. unconditionally on every step whenever
            # use_cross_timestep is set (engine_jit.py), and this forward requires
            # that flag to get its head. Nesting them raises KeyError on step 1.
            # Keeping the same names as _forward_cross_timestep also keeps the
            # wandb panels comparable across the two methods.
            'fm_loss': fm_loss.detach(),
            'ssl_loss': rep_loss.detach(),
            'var_loss': var_loss.detach(),
            'p_s_std': p_s_std.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'ssl_loss': rep_loss.detach(),
                'var_loss': var_loss.detach(),
                'p_s_std': p_s_std.detach(),
                'mask_frac': mask.float().mean().detach(),
                't_noisy_mean': t_noisy.mean().detach(),
                't_clean_mean': t_clean.mean().detach(),
                't_gap_mean': (t_clean - t_noisy).mean().detach(),
                'tau_marginal_mean': T.mean().detach(),
                'adaln_t_mean': t_adaln.mean().detach(),
            },
        }
        return total_loss, extras

    def _sample_paired_t(self, bsz, device):
        """Sample (t_s, t_t) with t_t >= t_s (teacher cleaner under JiT's
        z = t*x + (1-t)*e convention). Full-range gap. Shared by DINO / RepCond.
        Returns (t_s_scalar, t_t_scalar) each (B,)."""
        t_s_scalar = self.sample_t(bsz, device=device)
        u = torch.rand(bsz, device=device)
        t_t_scalar = t_s_scalar + u * (1.0 - t_s_scalar)
        return t_s_scalar, t_t_scalar

    def _forward_dino(self, x, labels):
        """DINO/SwAV prototype-clustering SSL (method ②).

        Loss = FM(view_s) + λ_ssl · CE(student_softmax, sinkhorn(teacher_scores)).

        Two views of the same x_0 at (t_s noisier, t_t cleaner) with INDEPENDENT
        noise, shared backbone. Teacher forward is no_grad. The student's
        per-token prototype scores are trained to match the balanced Sinkhorn
        assignment of the teacher's per-token scores. The Sinkhorn marginal
        equalization (each prototype gets a uniform share of tokens) is the
        inter-sample / anti-collapse mechanism — no EMA, no negatives, no VICReg.
        """
        bsz = x.size(0)
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t_s_scalar, t_t_scalar = self._sample_paired_t(bsz, x.device)
        t_s = t_s_scalar.view(-1, *([1] * (x.ndim - 1)))
        t_t = t_t_scalar.view(-1, *([1] * (x.ndim - 1)))

        eps_s = torch.randn_like(x) * self.noise_scale
        eps_t = torch.randn_like(x) * self.noise_scale
        z_s = t_s * x + (1 - t_s) * eps_s
        z_t = t_t * x + (1 - t_t) * eps_t

        v_target = (x - z_s) / (1 - t_s).clamp_min(self.t_eps)

        # Student forward (grad). Capture align-layer features for clustering.
        x_pred, _ = self.net(z_s, t_s_scalar, labels_dropped,
                             capture_feat_layer=self.dino_align_layer)
        feat_s = self.net._last_feat
        v_pred = (x_pred - z_s) / (1 - t_s).clamp_min(self.t_eps)
        fm_loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # Student prototype scores FIRST so the head's params enter autograd in a
        # grad context before the teacher no_grad use (DDP bucket-ordering, same
        # fix as cross-timestep).
        scores_s = self.dino_head(feat_s)                       # (B, N, K)

        # Teacher forward (no_grad), cleaner timestep, same backbone.
        with torch.no_grad():
            self.net(z_t, t_t_scalar, labels_dropped,
                     capture_feat_layer=self.dino_align_layer)
            feat_t = self.net._last_feat
            scores_t = self.dino_head(feat_t)                   # (B, N, K)
            B, N, K = scores_t.shape
            codes_t = sinkhorn_knopp(
                scores_t.reshape(B * N, K),
                eps=self.dino_sinkhorn_eps, n_iters=self.dino_sinkhorn_iters,
            ).reshape(B, N, K)

        ssl_loss = swav_ce_loss(scores_s, codes_t, temp=self.dino_student_temp)
        total_loss = fm_loss + self.dino_lambda_ssl * ssl_loss

        with torch.no_grad():
            ent = prototype_entropy(scores_s, temp=self.dino_student_temp)

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_s_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'ssl_loss': ssl_loss.detach(),
                'proto_entropy': ent.detach(),
            },
        }
        return total_loss, extras

    def _forward_repcond(self, x, labels):
        """Representation-Conditioned Flow Matching (method ①).

        view A (cleaner t_t): backbone -> pooled align feature -> bottleneck r.
        view B (noisier t_s): backbone CONDITIONED on r -> velocity -> FM loss.

        FM loss back-propagates through r into the encoder, forcing r (and hence
        the align-layer features the probe reads) to encode the semantic content
        of x. r-dropout swaps in a learned null token so the model also learns an
        unconditional path; sampling uses the null and tracks the baseline JiT.
        Optional VICReg variance on r guards against representation collapse.
        """
        bsz = x.size(0)
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t_s_scalar, t_t_scalar = self._sample_paired_t(bsz, x.device)   # s noisier, t cleaner
        t_s = t_s_scalar.view(-1, *([1] * (x.ndim - 1)))
        t_t = t_t_scalar.view(-1, *([1] * (x.ndim - 1)))

        eps_s = torch.randn_like(x) * self.noise_scale
        eps_t = torch.randn_like(x) * self.noise_scale
        z_s = t_s * x + (1 - t_s) * eps_s                              # denoised (FM) view
        z_t = t_t * x + (1 - t_t) * eps_t                              # representation view

        # Encoder forward (grad) on the cleaner view -> representation r.
        self.net(z_t, t_t_scalar, labels_dropped,
                 capture_feat_layer=self.repcond_align_layer)
        pooled_t = self.net._last_feat.mean(dim=1)                     # (B, D)
        r = self.repcond_head.encode(pooled_t)                        # (B, btl)
        cond_vec = self.repcond_head.cond(r)                          # (B, hidden)

        # r-dropout: replace cond_vec with the learned null for a random subset.
        if self.training and self.repcond_drop_prob > 0:
            drop = (torch.rand(bsz, device=x.device) < self.repcond_drop_prob).view(-1, 1)
            null = self.repcond_head.null.unsqueeze(0).expand_as(cond_vec)
            cond_vec = torch.where(drop, null, cond_vec)

        # Denoiser forward (grad) on the noisier view, conditioned on r.
        v_target = (x - z_s) / (1 - t_s).clamp_min(self.t_eps)
        x_pred, _ = self.net(z_s, t_s_scalar, labels_dropped, cond_vec=cond_vec)
        v_pred = (x_pred - z_s) / (1 - t_s).clamp_min(self.t_eps)
        fm_loss_per_sample = ((v_target - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        var_loss = vicreg_variance_loss(r, gamma=self.repcond_var_gamma)
        total_loss = fm_loss + self.repcond_lambda_var * var_loss

        with torch.no_grad():
            r_std = torch.sqrt(r.detach().float().var(dim=0) + 1e-4).mean()

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_s_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'var_loss': var_loss.detach(),
                'r_std': r_std.detach(),
            },
        }
        return total_loss, extras

    def _forward_fm_reg(self, x, labels):
        """Standard flow matching + encoder-free FID regularizers (single forward).

        L = L_FM
            + λ_disp · dispersive(pooled intermediate feature)        [if enabled]
            - λ_cfm  · ‖v_pred - v_other‖²                            [if enabled]

        Dispersive repels different samples' features apart (anti feature-collapse,
        Wang & He 2025). Contrastive FM repels a sample's predicted velocity from
        another sample's target velocity, making per-condition flows separable
        (ΔFM, Stoica et al. 2025). Both target FID, add no parameters, and reuse
        the same forward as baseline JiT — so the FID delta is a clean ablation.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)

        t = self.sample_t(bsz, device=x.device).view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)

        capture = self.dispersive_layer if self.use_dispersive else None
        x_pred, _ = self.net(z, t.flatten(), labels_dropped, capture_feat_layer=capture)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        fm_loss_per_sample = ((v - v_pred) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()
        total_loss = fm_loss
        logd = {'fm_loss': fm_loss.detach()}

        if self.use_dispersive:
            z_feat = self.net._last_feat.mean(dim=1)                 # (B, D) pooled
            disp = dispersive_loss(z_feat, tau=self.dispersive_tau,
                                   metric=self.dispersive_metric)
            total_loss = total_loss + self.dispersive_lambda * disp
            logd['disp_loss'] = disp.detach()

        if self.use_contrastive_fm:
            perm = batch_derangement(bsz, x.device)
            neg_dist = ((v_pred - v[perm]) ** 2).mean(dim=(1, 2, 3)).mean()
            total_loss = total_loss - self.contrastive_fm_lambda * neg_dist
            logd['cfm_neg_dist'] = neg_dist.detach()

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t.flatten().detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': logd,
        }
        return total_loss, extras

    def _forward_scf(self, x, labels):
        """Self-Consistent Flow (SCF) — original online trajectory self-consistency.

        Linear flow has a CONSTANT conditional velocity along a trajectory:
            z_t = t*x + (1-t)*e   =>   dz/dt = x - e = v   (independent of t).
        So a perfect field predicts the same velocity at every point of an
        integral curve. SCF enforces this as a self-supervised signal, evaluated
        at the model's OWN self-generated next point — the off-manifold point the
        ODE sampler actually visits — which the teacher-forced FM loss never sees:

            v1 = v_θ(z_t, t)                       # FM forward (grad)
            L_FM  = ||v1 - (x - e)||^2
            t' = clamp(t + δ, <= 1-ε),  δ ~ U(0, δ_max)
            z' = z_t + (t'-t) * sg(v1)             # model's own Euler step
            v2 = v_θ(z', t')                       # second forward (grad)
            L_SCF = ||v2 - sg(v1)||^2              # velocity constant along own flow
            L = L_FM + λ * L_SCF

        Effect: trains on self-visited points (closes the exposure-bias gap) and
        straightens the flow online (no offline reflow). Small δ_max keeps it a
        LOCAL consistency to avoid over-straightening toward the high-noise mean.
        Two grad forwards => ~2x step cost.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)

        t_scalar = self.sample_t(bsz, device=x.device)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v_target = (x - z) / (1 - t).clamp_min(self.t_eps)            # = x - e

        v1, _ = self.net(z, t_scalar, labels_dropped)
        fm_loss_per_sample = ((v_target - v1) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # Look-ahead along the model's OWN field (toward the clean end t->1, the
        # sampling direction in generate()). sg(v1) so gradient flows only through
        # the second forward; z' is treated as a fixed self-generated point.
        v1_d = v1.detach()
        delta = torch.rand(bsz, device=x.device) * self.scf_delta_max
        t_next_scalar = torch.clamp(t_scalar + delta, max=1.0 - self.t_eps)
        dt = (t_next_scalar - t_scalar).view(-1, *([1] * (x.ndim - 1)))
        z_next = z + dt * v1_d

        v2, _ = self.net(z_next, t_next_scalar, labels_dropped)
        scf_loss_per_sample = ((v2 - v1_d) ** 2).mean(dim=(1, 2, 3))
        scf_loss = scf_loss_per_sample.mean()

        total_loss = fm_loss + self.scf_lambda * scf_loss

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'scf_loss': scf_loss.detach(),
                'scf_dt_mean': dt.mean().detach(),
            },
        }
        return total_loss, extras

    def _forward_pvi(self, x, labels):
        """Pairwise Velocity Identity (PVI) — original FID regularizer.

        For a pair (i, j) sharing the SAME noise e and SAME t:
            z_i = t·x_i + (1-t)·e,  z_j = t·x_j + (1-t)·e
            true v_i - v_j = (x_i - e) - (x_j - e) = x_i - x_j   (exact, t-independent)
        and z_i - z_j = t·(x_i - x_j), so at high noise (small t) the two inputs
        nearly coincide while the velocities must still differ by the FULL x_i-x_j.
        Enforcing this pushes the field to stay content-discriminative exactly
        where FM collapses toward the posterior mean (the over-smoothing that hurts
        FID). The term is weighted by t to stay well-posed at the noise end (where
        the inputs genuinely coincide and the task is ill-posed).

            L = ||v̂_i - (x_i - e)||²  +  λ · t · ||(v̂_i - v̂_j) - (x_i - x_j)||²

        Two grad forwards (~2x step).
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)

        t_scalar = self.sample_t(bsz, device=x.device)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v_target = (x - z) / (1 - t).clamp_min(self.t_eps)             # = x - e

        v_hat, _ = self.net(z, t_scalar, labels_dropped)
        fm_loss_per_sample = ((v_target - v_hat) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        # Partner view: re-noise permuted images with the SAME t and SAME e.
        perm = batch_derangement(bsz, x.device)
        x_p = x[perm]
        z_p = t * x_p + (1 - t) * e
        v_hat_p, _ = self.net(z_p, t_scalar, labels_dropped[perm])

        rel_pred = v_hat - v_hat_p
        rel_target = x - x_p                                          # exact relative velocity
        pvi_mse = ((rel_pred - rel_target) ** 2).mean(dim=(1, 2, 3))
        pvi_loss = (t_scalar * pvi_mse).mean()                        # down-weight noise end

        total_loss = fm_loss + self.pvi_lambda * pvi_loss

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'pvi_loss': pvi_loss.detach(),
            },
        }
        return total_loss, extras

    def _forward_tmc(self, x, labels):
        """Time-Marginal Moment Consistency (TMC) — original FID regularizer.

        Two independent noisings of the SAME batch at (t_s noisier, t_t cleaner).
        The implied clean-image estimate is x̂0 = z + (1-t)·v_θ. Forcing per-sample
        x̂0 equality across timesteps is WRONG (the high-noise posterior mean is
        legitimately blurry; forcing it sharp kills diversity). Instead we align
        only the SECOND moment — the across-batch variance of x̂0 at t_s is pushed
        toward that at the cleaner t_t (stop-grad). This counters the variance
        shrinkage / over-smoothing at high noise (a known FID failure) while
        preserving per-sample stochasticity.

            L = ||v_s - (x - e_s)||²  +  λ · || Var_batch(x̂0_s) - sg(Var_batch(x̂0_t)) ||²

        One grad + one no_grad forward (cheap, like cross-timestep).
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels
        bsz = x.size(0)

        t_s_scalar, t_t_scalar = self._sample_paired_t(bsz, x.device)   # s noisier, t cleaner
        t_s = t_s_scalar.view(-1, *([1] * (x.ndim - 1)))
        t_t = t_t_scalar.view(-1, *([1] * (x.ndim - 1)))

        eps_s = torch.randn_like(x) * self.noise_scale
        eps_t = torch.randn_like(x) * self.noise_scale
        z_s = t_s * x + (1 - t_s) * eps_s
        z_t = t_t * x + (1 - t_t) * eps_t

        v_target = (x - z_s) / (1 - t_s).clamp_min(self.t_eps)
        v_s, _ = self.net(z_s, t_s_scalar, labels_dropped)
        fm_loss_per_sample = ((v_target - v_s) ** 2).mean(dim=(1, 2, 3))
        fm_loss = fm_loss_per_sample.mean()

        x0_s = z_s + (1 - t_s) * v_s                                  # implied clean estimate (grad)
        var_s = x0_s.float().var(dim=0)                               # (C, H, W) across batch

        with torch.no_grad():
            v_t, _ = self.net(z_t, t_t_scalar, labels_dropped)
            x0_t = z_t + (1 - t_t) * v_t
            var_t = x0_t.float().var(dim=0)

        tmc_loss = ((var_s - var_t) ** 2).mean()
        total_loss = fm_loss + self.tmc_lambda * tmc_loss

        with torch.no_grad():
            var_ratio = (var_s.mean() / var_t.mean().clamp_min(1e-6))

        extras = {
            'denoise_loss': fm_loss.detach(),
            't_per_sample': t_s_scalar.detach(),
            'loss_per_sample': fm_loss_per_sample.detach(),
            '_log': {
                'fm_loss': fm_loss.detach(),
                'tmc_loss': tmc_loss.detach(),
                'tmc_var_ratio': var_ratio.detach(),
            },
        }
        return total_loss, extras

    def _forward_blurring(self, x, labels):
        """Iter 2 A+: frequency-progressive forward process.

        B_t = IDCT(M_phi(t) ⊙ DCT(x))          # blurred clean signal
        z_t = t * B_t + (1 - t) * e            # flow matching on B_t
        v   = B_t - e                          # velocity target (treats B_t as fixed clean signal)

        Model is conditioned on both t and M_phi(t) explicitly (via adaLN), so it knows
        which frequencies the input signal currently carries.

        Returns (loss, extras) where extras is a dict the engine will unpack and log.
        """
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t_scalar = self.sample_t(x.size(0), device=x.device)                       # (B,)
        t = t_scalar.view(-1, *([1] * (x.ndim - 1)))                               # (B, 1, 1, 1)

        # Current frequency mask M_phi(t); (B, _M_dim)
        M_t = self.freq_schedule(t_scalar)

        # Blur clean signal with the learned mask
        B_t = apply_frequency_mask(
            x, M_t, self.net.patch_size, self.net.x_embedder.dct_M, self.in_channels,
        )

        # Standard flow matching on B_t
        e = torch.randn_like(x) * self.noise_scale
        z = t * B_t + (1 - t) * e
        v = (B_t - z) / (1 - t).clamp_min(self.t_eps)                              # = B_t - e

        # Denoiser conditioned on t, y, and M_t
        x_pred, _ = self.net(z, t_scalar, labels_dropped, M_t=M_t)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        denoise_loss_per_sample = ((v - v_pred) ** 2).mean(dim=(1, 2, 3))
        denoise_loss = denoise_loss_per_sample.mean()

        # Regularizers on the schedule
        mono_reg = monotone_regularizer(self.freq_schedule, device=x.device)
        smooth_reg = smoothness_regularizer(self.freq_schedule, device=x.device)

        total_loss = denoise_loss + self.lambda_mono * mono_reg + self.lambda_smooth * smooth_reg

        extras = {
            'denoise_loss': denoise_loss.detach(),
            'mono_reg': mono_reg.detach(),
            'smooth_reg': smooth_reg.detach(),
            'M_mean': M_t.mean().detach(),
            't_per_sample': t_scalar.detach(),
            'loss_per_sample': denoise_loss_per_sample.detach(),
        }
        return total_loss, extras

    @torch.no_grad()
    def generate(self, labels):
        device = labels.device
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, 3, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps+1, device=device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        # ode
        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, labels)
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
        return z

    @torch.no_grad()
    def _forward_sample(self, z, t, labels):
        # AsymFlow path: build M_t for current t and convert v_A predictions
        if self.use_asymflow:
            return self._forward_sample_asymflow(z, t, labels)

        # Build M_t when blurring is active, pass as extra conditioning
        M_t = None
        if self.use_blurring:
            M_t = self.freq_schedule(t.flatten())

        # RepCond (method ①): condition on the learned null at sampling time, so
        # generation reduces to the ordinary class-conditional JiT path.
        cond_vec = self.repcond_head.null_cond(z.size(0)) if getattr(self, 'use_repcond', False) else None

        # conditional
        x_cond, _ = self.net(z, t.flatten(), labels, M_t=M_t, cond_vec=cond_vec)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)

        # unconditional
        x_uncond, _ = self.net(z, t.flatten(), torch.full_like(labels, self.num_classes),
                               M_t=M_t, cond_vec=cond_vec)
        v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

        # cfg interval
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)

        v_cfg = v_uncond + cfg_scale_interval * (v_cond - v_uncond)

        # SMP-v2 manifold pull (sampler-side; runs under generate()'s @no_grad, so
        # the D / blur forward is grad-free). Form the guided predicted clean
        # endpoint x_pred_g = z + (1-t)*v_cfg and add the bounded image-space
        # residual (ref - x_pred_g) DIRECTLY at the velocity level (NO 1/(1-t)
        # divisor -> the per-step displacement (t_next-t)*beta*(ref-x_pred_g) is
        # bounded as t->1, no clean-side blowup). gate=(t>tau) restricts the pull to
        # the clean side. smp_beta==0 (or use_smp off) returns v_cfg byte-identical
        # to baseline (built-in falsifier). beta<0 is CONTROL SIGN (anti-pull).
        if self.use_smp and self.smp_beta != 0.0:
            x_pred_g = z + (1.0 - t) * v_cfg
            if self.smp_blur:
                ref = gaussian_blur(x_pred_g, self.smp_blur_sigma)      # CONTROL SMOOTH
            else:
                ref = self.smp_net(x_pred_g)
            gate = (t > self.smp_tau).to(v_cfg.dtype)
            return v_cfg + self.smp_beta * gate * (ref - x_pred_g)
        return v_cfg

    @torch.no_grad()
    def _forward_sample_asymflow(self, z, t, labels):
        """Sampling-time forward for AsymFlow: net outputs v_A, convert to v.
        V1/V2/V3 use asymflow_recovery_v; V4 uses the strict (analytic complement) form;
        V5/V6 use per-patch recovery with the gate-derived mask. V6 also binarizes
        the mask to {0,1} at sampling, restoring the strict P^2 = P identity.
        """
        bsz = z.size(0)
        t_flat = t.flatten()
        dct_M = self._get_dct_M()

        if self.asymflow_variant == 'v5':
            # Conditional
            v_A_cond, _ = self.net(z, t_flat, labels)
            mask_cond = self.net.x_embedder._last_mask
            v_cond = asymflow_recovery_v_per_patch(
                v_A_cond, z, t, mask_cond,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
            # Unconditional
            uncond_labels = torch.full_like(labels, self.num_classes)
            v_A_uncond, _ = self.net(z, t_flat, uncond_labels)
            mask_uncond = self.net.x_embedder._last_mask
            v_uncond = asymflow_recovery_v_per_patch(
                v_A_uncond, z, t, mask_uncond,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
        elif self.asymflow_variant == 'v6':
            # Compute mask once (mask depends only on z + t, not on labels).
            # Conditional / unconditional v_A predictions both reuse the SAME mask.
            mask, _ = self.asymflow_v6_gate(z, t_flat)
            if self.asymflow_v6_binarize_sample:
                # Strict binary -> P^2 = P recovers exactly.
                mask = (mask > 0.5).to(mask.dtype)
            # Conditional
            v_A_cond, _ = self.net(z, t_flat, labels)
            v_cond = asymflow_recovery_v_per_patch(
                v_A_cond, z, t, mask,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
            # Unconditional
            uncond_labels = torch.full_like(labels, self.num_classes)
            v_A_uncond, _ = self.net(z, t_flat, uncond_labels)
            v_uncond = asymflow_recovery_v_per_patch(
                v_A_uncond, z, t, mask,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
        else:
            M_t = self._get_asymflow_mask(t_flat, bsz)
            net_M_t = M_t if self.asymflow_variant in ('v2', 'v3', 'v4', 'v7') else None
            recover = asymflow_recovery_v_strict if self.asymflow_variant == 'v4' else asymflow_recovery_v

            # conditional
            v_A_cond, _ = self.net(z, t_flat, labels, M_t=net_M_t)
            v_cond = recover(
                v_A_cond, z, t, M_t,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )
            # unconditional
            uncond_labels = torch.full_like(labels, self.num_classes)
            v_A_uncond, _ = self.net(z, t_flat, uncond_labels, M_t=net_M_t)
            v_uncond = recover(
                v_A_uncond, z, t, M_t,
                patch_size=self.patch_size, dct_M=dct_M,
                in_chans=self.in_channels, t_eps=self.t_eps,
            )

        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)
        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels):
        v_pred = self._forward_sample(z, t, labels)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels):
        v_pred_t = self._forward_sample(z, t, labels)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def update_ema(self):
        source_params = list(self.parameters())
        for targ, src in zip(self.ema_params1, source_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
        for targ, src in zip(self.ema_params2, source_params):
            targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)

        # Cross-timestep EMA teacher (A1 ablation): track student backbone with
        # SRA-style decay. Buffers are not EMA'd here — copy them at first call,
        # then leave alone (matches SRA: "α=0.9999 unchanged works surprisingly well").
        if getattr(self, 'cross_ts_use_ema_teacher', False):
            decay = self.cross_ts_ema_decay
            for tp, sp in zip(self.teacher_net.parameters(), self.net.parameters()):
                tp.detach().mul_(decay).add_(sp.detach(), alpha=1.0 - decay)
            for tb, sb in zip(self.teacher_net.buffers(), self.net.buffers()):
                tb.copy_(sb)
