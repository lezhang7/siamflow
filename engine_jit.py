import math
import sys
import os
import shutil

import torch
import numpy as np
import cv2

import util.misc as misc
import util.lr_sched as lr_sched
from util.exp_log import TBucketAccumulator
import torch_fidelity
import copy


def train_one_epoch(model, model_without_ddp, data_loader, optimizer, device, epoch,
                    log_writer=None, args=None, rate_controller=None, wandb_run=None,
                    exp_log=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    use_dct = getattr(args, 'use_dct', False)
    use_blurring = getattr(args, 'use_blurring', False)
    use_asymflow = getattr(args, 'use_asymflow', False)
    use_cross_timestep = getattr(args, 'use_cross_timestep', False)
    use_dino = getattr(args, 'use_dino', False)
    use_repcond = getattr(args, 'use_repcond', False)
    use_fm_reg = getattr(args, 'use_dispersive', False) or getattr(args, 'use_contrastive_fm', False)
    use_scf = getattr(args, 'use_scf', False)
    use_pvi = getattr(args, 'use_pvi', False)
    use_tmc = getattr(args, 'use_tmc', False)
    use_selfflow = getattr(args, 'use_selfflow', False)
    # RET rides the standard FM forward; _forward_standard returns (loss, extras)
    # ONLY when RET is actually active (use_ret AND ret_max>0). When ret_max==0 the
    # forward stays byte-identical baseline and returns (loss, rate) — so the engine
    # must key off the SAME active condition to pick the unpacking branch.
    use_ret = getattr(args, 'use_ret', False) and getattr(args, 'ret_max', 0.0) > 0
    # SMP-v2: the forward() wrap converts the base return to (loss, extras) with a
    # '_log'['smp_loss'] entry ONLY when SMP training actually fires — i.e. when
    # --use_smp AND NOT the random-frozen-D control AND NOT the Gaussian-blur control
    # (those skip the wrap and pass the raw base output through untouched). Key the
    # engine off the SAME condition so it unpacks extras exactly when present.
    use_smp = (getattr(args, 'use_smp', False)
               and not getattr(args, 'smp_random_d', False)
               and not getattr(args, 'smp_blur', False))
    use_generic_log = (use_dino or use_repcond or use_fm_reg or use_scf or use_pvi
                       or use_tmc or use_selfflow or use_ret or use_smp)
    returns_extras = (use_blurring or use_asymflow or use_cross_timestep
                      or use_dino or use_repcond or use_fm_reg or use_scf or use_pvi or use_tmc
                      or use_selfflow or use_ret or use_smp)

    # Per-t-bucket loss accumulator (rank-0 diagnostic for AsymFlow / blurring)
    t_bucket = TBucketAccumulator(num_buckets=10) if (returns_extras and exp_log is not None) else None
    epoch_loss_sum = 0.0
    epoch_loss_n = 0

    for data_iter_step, (x, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        # XTS-Decorr warmup: linearly ramp the decorr-term multiplier 0->1 over the
        # first N epochs (applies only to the decorr term inside the cross-ts forward).
        if use_cross_timestep:
            we = getattr(args, 'cross_timestep_decorr_warmup_epochs', 0.0)
            if we and we > 0:
                prog = epoch + data_iter_step / len(data_loader)
                model_without_ddp.aux_warmup_mult = min(1.0, prog / we)
            else:
                model_without_ddp.aux_warmup_mult = 1.0

        # normalize image to [-1, 1]
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        x = x * 2.0 - 1.0
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, labels)

        # Unified unpacking of the model output across iter 1 / iter 2 / asymflow / baseline.
        # iter 1 / baseline:   (denoise_loss, rate_or_None)
        # iter 2 / asymflow:   (denoise_loss, extras_dict)   (extras may contain 'rate' for V5/V6)
        rate = None
        extras = None
        if returns_extras:
            primary_loss, extras = out
            # V5/V6 put the gate's expected_l0 ('rate') into extras; engine applies
            # the Lagrangian dual-ascent (one-sided for V5, two-sided for V6 via
            # the controller class chosen in main_jit).
            rate_in_extras = extras.get('rate', None) if isinstance(extras, dict) else None
            if rate_in_extras is not None and rate_controller is not None:
                rate = rate_in_extras
                lam = rate_controller.effective_lambda()
                total_loss = primary_loss + lam * rate
            else:
                total_loss = primary_loss
            denoise_loss = extras['denoise_loss']
        else:
            denoise_loss, rate = out
            if rate is not None and rate_controller is not None:
                lam = rate_controller.effective_lambda()
                total_loss = denoise_loss + lam * rate
            else:
                total_loss = denoise_loss

        loss_value = total_loss.item()
        denoise_value = denoise_loss.item() if isinstance(denoise_loss, torch.Tensor) else denoise_loss
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()
        total_loss.backward()
        # Per-component grad norms are computed BEFORE clipping (post-clip values would be scaled).
        # Only collected on log steps to avoid per-step host syncs.
        is_log_step = (log_writer is not None) and (data_iter_step % args.log_freq == 0)
        comp_norms = None
        if is_log_step:
            comp_sqsum = {}
            for name, p in model_without_ddp.named_parameters():
                if p.grad is None:
                    continue
                top = name.split('.')[0]
                sq = p.grad.detach().float().pow(2).sum()
                comp_sqsum[top] = comp_sqsum[top] + sq if top in comp_sqsum else sq
            comp_norms = {k: v.sqrt().item() for k, v in comp_sqsum.items()}
        # Measure total grad-norm (pre-clip). Clip when --grad_clip > 0, else pass inf (no-op).
        clip_val = getattr(args, 'grad_clip', 0.0)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), clip_val if clip_val > 0 else float('inf')
        )
        was_clipped = bool(clip_val > 0 and grad_norm.item() > clip_val)
        optimizer.step()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()

        # dual-ascent update of rate multiplier (iter 1 standalone OR V5/V6 in extras)
        rate_value = None
        if rate is not None:
            rate_value = misc.all_reduce_mean(rate.item())
            if rate_controller is not None:
                rate_controller.step(rate_value)

        metric_logger.update(loss=loss_value, denoise_loss=denoise_value,
                             grad_norm=grad_norm.item())
        if rate_value is not None and rate_controller is not None:
            metric_logger.update(
                rate=rate_value,
                lam=rate_controller.lam,
                lam_eff=rate_controller.effective_lambda(),
            )
        if use_blurring and extras is not None:
            metric_logger.update(
                mono=extras['mono_reg'].item(),
                smooth=extras['smooth_reg'].item(),
                M_mean=extras['M_mean'].item(),
            )
        if use_asymflow and extras is not None:
            metric_logger.update(M_mean=extras['M_mean'].item())
        if use_cross_timestep and extras is not None:
            metric_logger.update(
                fm_loss=extras['fm_loss'].item(),
                ssl_loss=extras['ssl_loss'].item(),
                var_loss=extras['var_loss'].item(),
                p_s_std=extras['p_s_std'].item(),
            )
            if 'proj_eff_rank' in extras:
                metric_logger.update(proj_eff_rank=extras['proj_eff_rank'].item())
            if 'jepa_loss' in extras:
                metric_logger.update(jepa_loss=extras['jepa_loss'].item())
            if 'cls_ssl_loss' in extras:
                metric_logger.update(cls_ssl_loss=extras['cls_ssl_loss'].item())
        if use_generic_log and extras is not None:
            metric_logger.update(**{k: v.item() for k, v in extras['_log'].items()})
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        # Per-t-bucket loss accumulation (rank-0, no all-reduce — local stats are sufficient
        # for diagnosis since each rank sees IID-sampled t).
        if t_bucket is not None and extras is not None and 't_per_sample' in extras:
            t_bucket.update(extras['t_per_sample'], extras['loss_per_sample'])
        epoch_loss_sum += float(denoise_value)
        epoch_loss_n += 1

        loss_value_reduce = misc.all_reduce_mean(denoise_value)

        if log_writer is not None:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            if data_iter_step % args.log_freq == 0:
                log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
                log_writer.add_scalar('lr', lr, epoch_1000x)
                log_writer.add_scalar('grad/norm', grad_norm.item(), epoch_1000x)
                log_writer.add_scalar('grad/clipped', float(was_clipped), epoch_1000x)
                if comp_norms is not None:
                    for k, v in comp_norms.items():
                        log_writer.add_scalar(f'grad/norm_{k}', v, epoch_1000x)
                if rate_value is not None and rate_controller is not None:
                    log_writer.add_scalar('dct/rate', rate_value, epoch_1000x)
                    log_writer.add_scalar('dct/lambda', rate_controller.lam, epoch_1000x)
                    log_writer.add_scalar('dct/lambda_effective',
                                          rate_controller.effective_lambda(), epoch_1000x)
                if use_blurring and extras is not None:
                    log_writer.add_scalar('blur/mono_reg', extras['mono_reg'].item(), epoch_1000x)
                    log_writer.add_scalar('blur/smooth_reg', extras['smooth_reg'].item(), epoch_1000x)
                    log_writer.add_scalar('blur/M_mean', extras['M_mean'].item(), epoch_1000x)
                if use_asymflow and extras is not None:
                    log_writer.add_scalar('asymflow/M_mean', extras['M_mean'].item(), epoch_1000x)
                if use_cross_timestep and extras is not None:
                    log_writer.add_scalar('xts/fm_loss', extras['fm_loss'].item(), epoch_1000x)
                    log_writer.add_scalar('xts/ssl_loss', extras['ssl_loss'].item(), epoch_1000x)
                    log_writer.add_scalar('xts/var_loss', extras['var_loss'].item(), epoch_1000x)
                    if 'decorr_loss' in extras:
                        log_writer.add_scalar('xts/decorr_loss', extras['decorr_loss'].item(), epoch_1000x)
                    if 'jepa_loss' in extras:
                        log_writer.add_scalar('xts/jepa_loss', extras['jepa_loss'].item(), epoch_1000x)
                        log_writer.add_scalar('xts/jepa_var', extras['jepa_var'].item(), epoch_1000x)
                    if 'cls_ssl_loss' in extras:
                        log_writer.add_scalar('xts/cls_ssl_loss', extras['cls_ssl_loss'].item(), epoch_1000x)
                        log_writer.add_scalar('xts/cls_var', extras['cls_var'].item(), epoch_1000x)
                    log_writer.add_scalar('xts/p_s_std', extras['p_s_std'].item(), epoch_1000x)
                    if 'proj_eff_rank' in extras:
                        log_writer.add_scalar('xts/proj_eff_rank', extras['proj_eff_rank'].item(), epoch_1000x)
                if use_generic_log and extras is not None:
                    for k, v in extras['_log'].items():
                        log_writer.add_scalar(f'ssl/{k}', v.item(), epoch_1000x)
                if wandb_run is not None:
                    wandb_payload = {
                        'train/loss': loss_value_reduce,
                        'train/lr': lr,
                        'train/epoch': epoch + data_iter_step / len(data_loader),
                        'train/grad_norm': grad_norm.item(),
                        'train/grad_clipped': float(was_clipped),
                    }
                    if comp_norms is not None:
                        for k, v in comp_norms.items():
                            wandb_payload[f'train/grad_norm_{k}'] = v
                    if rate_value is not None and rate_controller is not None:
                        wandb_payload['dct/rate'] = rate_value
                        wandb_payload['dct/lambda'] = rate_controller.lam
                        wandb_payload['dct/lambda_effective'] = rate_controller.effective_lambda()
                        wandb_payload['dct/warmup_step'] = rate_controller.step_count
                    if use_blurring and extras is not None:
                        wandb_payload['blur/mono_reg'] = extras['mono_reg'].item()
                        wandb_payload['blur/smooth_reg'] = extras['smooth_reg'].item()
                        wandb_payload['blur/M_mean'] = extras['M_mean'].item()
                        # snapshot per-t means (rank-0, cheap: K=8 evaluations)
                        try:
                            from util.frequency_schedule import summarize_schedule
                            snap = summarize_schedule(model_without_ddp.freq_schedule,
                                                      num_samples=8, device=device)
                            for k, v in snap.items():
                                wandb_payload[f'blur/{k}'] = v
                        except Exception:
                            pass
                    if use_asymflow and extras is not None:
                        wandb_payload['asymflow/M_mean'] = extras['M_mean'].item()
                        wandb_payload['asymflow/rank'] = model_without_ddp.asymflow_rank
                    if use_cross_timestep and extras is not None:
                        wandb_payload['xts/fm_loss'] = extras['fm_loss'].item()
                        wandb_payload['xts/ssl_loss'] = extras['ssl_loss'].item()
                        wandb_payload['xts/var_loss'] = extras['var_loss'].item()
                        if 'decorr_loss' in extras:
                            wandb_payload['xts/decorr_loss'] = extras['decorr_loss'].item()
                        if 'jepa_loss' in extras:
                            wandb_payload['xts/jepa_loss'] = extras['jepa_loss'].item()
                            wandb_payload['xts/jepa_var'] = extras['jepa_var'].item()
                        if 'cls_ssl_loss' in extras:
                            wandb_payload['xts/cls_ssl_loss'] = extras['cls_ssl_loss'].item()
                            wandb_payload['xts/cls_var'] = extras['cls_var'].item()
                        wandb_payload['xts/p_s_std'] = extras['p_s_std'].item()
                        if 'proj_eff_rank' in extras:
                            wandb_payload['xts/proj_eff_rank'] = extras['proj_eff_rank'].item()
                    if use_generic_log and extras is not None:
                        for k, v in extras['_log'].items():
                            wandb_payload[f'ssl/{k}'] = v.item()
                    wandb_run.log(wandb_payload, step=epoch_1000x)

                # JSONL diagnostic — rank-0 only, written every log_freq steps.
                if exp_log is not None and misc.is_main_process():
                    payload = {
                        'event': 'train_step',
                        'epoch': epoch,
                        'epoch_step_frac': epoch + data_iter_step / len(data_loader),
                        'iter_step': data_iter_step,
                        'loss_reduced': float(loss_value_reduce),
                        'denoise_loss_local': float(denoise_value),
                        'grad_norm': float(grad_norm.item()),
                        'grad_clipped': bool(was_clipped),
                        'lr': float(lr),
                    }
                    if extras is not None and 't_per_sample' in extras:
                        t_local = extras['t_per_sample']
                        payload['t_mean'] = float(t_local.mean().item())
                        payload['t_std']  = float(t_local.std().item()) if t_local.numel() > 1 else 0.0
                        payload['loss_per_sample_min']  = float(extras['loss_per_sample'].min().item())
                        payload['loss_per_sample_max']  = float(extras['loss_per_sample'].max().item())
                    if use_asymflow and extras is not None:
                        payload['asymflow_M_mean'] = float(extras['M_mean'].item())
                        payload['asymflow_variant'] = model_without_ddp.asymflow_variant
                        payload['asymflow_rank']   = int(model_without_ddp.asymflow_rank)
                    if use_blurring and extras is not None:
                        payload['blur_M_mean']    = float(extras['M_mean'].item())
                        payload['blur_mono_reg']  = float(extras['mono_reg'].item())
                        payload['blur_smooth_reg']= float(extras['smooth_reg'].item())
                    if use_cross_timestep and extras is not None:
                        payload['xts_fm_loss']  = float(extras['fm_loss'].item())
                        payload['xts_ssl_loss'] = float(extras['ssl_loss'].item())
                        payload['xts_var_loss'] = float(extras['var_loss'].item())
                        payload['xts_p_s_std']  = float(extras['p_s_std'].item())
                        payload['xts_align_layer'] = int(model_without_ddp.cross_ts_align_layer)
                    if use_generic_log and extras is not None:
                        for k, v in extras['_log'].items():
                            payload[f'ssl_{k}'] = float(v.item())
                    if rate_value is not None and rate_controller is not None:
                        payload['dct_rate']       = float(rate_value)
                        payload['dct_lambda']     = float(rate_controller.lam)
                        payload['dct_lambda_eff'] = float(rate_controller.effective_lambda())
                    exp_log.log(payload)

    # End-of-epoch summary (rank-0 only): epoch mean loss + per-t-bucket mean loss
    if exp_log is not None and misc.is_main_process():
        epoch_payload = {
            'event': 'epoch_summary',
            'epoch': epoch,
            'mean_loss_local': (epoch_loss_sum / epoch_loss_n) if epoch_loss_n > 0 else None,
            'num_steps': epoch_loss_n,
        }
        if t_bucket is not None:
            epoch_payload['t_buckets'] = t_bucket.summary()
            t_bucket.reset()
        exp_log.log(epoch_payload)


def evaluate(model_without_ddp, args, epoch, batch_size=64, log_writer=None, wandb_run=None,
             exp_log=None):

    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    num_steps = args.num_images // (batch_size * world_size) + 1

    # Construct the folder name for saving generated images.
    save_folder = os.path.join(
        args.output_dir,
        "{}-steps{}-cfg{}-interval{}-{}-image{}-res{}".format(
            model_without_ddp.method, model_without_ddp.steps, model_without_ddp.cfg_scale,
            model_without_ddp.cfg_interval[0], model_without_ddp.cfg_interval[1], args.num_images, args.img_size
        )
    )
    print("Save to:", save_folder)
    if misc.get_rank() == 0 and not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # switch to ema params, hard-coded to be the first one
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
        assert name in ema_state_dict
        ema_state_dict[name] = model_without_ddp.ema_params1[i]
    print("Switch to ema")
    model_without_ddp.load_state_dict(ema_state_dict)

    # ensure that the number of images per class is equal.
    class_num = args.class_num
    assert args.num_images % class_num == 0, "Number of images per class must be the same"
    class_label_gen_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    class_label_gen_world = np.hstack([class_label_gen_world, np.zeros(50000)])

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        labels_gen = class_label_gen_world[start_idx:end_idx]
        labels_gen = torch.Tensor(labels_gen).long().cuda()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sampled_images = model_without_ddp.generate(labels_gen)

        torch.distributed.barrier()

        # denormalize images
        sampled_images = (sampled_images + 1) / 2
        sampled_images = sampled_images.detach().cpu()

        # distributed save images
        for b_id in range(sampled_images.size(0)):
            img_id = i * sampled_images.size(0) * world_size + local_rank * sampled_images.size(0) + b_id
            if img_id >= args.num_images:
                break
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)

    torch.distributed.barrier()

    # back to no ema
    print("Switch back from ema")
    model_without_ddp.load_state_dict(model_state_dict)

    # compute FID and IS
    if log_writer is not None:
        if args.img_size == 256:
            fid_statistics_file = 'fid_stats/jit_in256_stats.npz'
        elif args.img_size == 512:
            fid_statistics_file = 'fid_stats/jit_in512_stats.npz'
        else:
            raise NotImplementedError
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder,
            input2=None,
            fid_statistics_file=fid_statistics_file,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        fid = metrics_dict['frechet_inception_distance']
        inception_score = metrics_dict['inception_score_mean']
        postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
        log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
        log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
        if wandb_run is not None:
            wandb_run.log({
                'eval/fid{}'.format(postfix): fid,
                'eval/is{}'.format(postfix): inception_score,
                'eval/epoch': epoch,
            })
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        if exp_log is not None and misc.is_main_process():
            exp_log.log({
                'event': 'eval',
                'epoch': epoch,
                'fid': float(fid),
                'inception_score': float(inception_score),
                'cfg': float(model_without_ddp.cfg_scale),
                'img_size': int(args.img_size),
                'num_images': int(args.num_images),
                'sampling_method': str(model_without_ddp.method),
                'num_sampling_steps': int(model_without_ddp.steps),
            })
        shutil.rmtree(save_folder)

    torch.distributed.barrier()
