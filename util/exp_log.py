"""
Lightweight JSONL experiment logger for AsymFlow runs.

Goal: produce a single download-able file per run that captures everything
needed to diagnose convergence behavior, separately from wandb / TensorBoard.

File:
    {output_dir}/exp_log.jsonl

Each line is a JSON object with at least:
    {"event": "<str>", "t": <unix_ts>, ... payload ...}

Event types:
    "config"       — args at the start of the run (and after resume)
    "train_step"   — per-(log_freq) training metrics
    "epoch_summary"— end-of-epoch averages + per-t bucket loss
    "eval"         — FID / IS evaluation result
    "note"         — any free-form note

Designed to be:
    - rank-0 only (caller must guard)
    - line-buffered so the file is usable mid-run
    - dependency-free, robust to non-JSON-serializable values
"""
import json
import os
import time


def _to_jsonable(obj):
    """Coerce common non-JSON types to something JSON-friendly."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    # numpy / torch scalars
    if hasattr(obj, 'item'):
        try:
            return obj.item()
        except Exception:
            pass
    # tensors: only summarize
    if hasattr(obj, 'shape') and hasattr(obj, 'tolist'):
        try:
            arr = obj.detach().cpu().tolist() if hasattr(obj, 'detach') else obj.tolist()
            return arr
        except Exception:
            pass
    return str(obj)


class ExpLog:
    """JSONL append-only logger. Caller must guard for rank-0."""

    def __init__(self, output_dir, args=None, filename='exp_log.jsonl'):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, filename)
        self._fh = None
        self.start_time = time.time()
        if args is not None:
            self.log({
                'event': 'config',
                'args': {k: _to_jsonable(v) for k, v in vars(args).items()},
            })

    def _open(self):
        if self._fh is None:
            self._fh = open(self.path, 'a', buffering=1)  # line-buffered

    def log(self, payload):
        self._open()
        record = {
            't_unix': time.time(),
            't_rel_sec': time.time() - self.start_time,
            **{k: _to_jsonable(v) for k, v in payload.items()},
        }
        self._fh.write(json.dumps(record) + '\n')

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class TBucketAccumulator:
    """Bucket per-sample losses by training timestep t in [0, 1].

    Useful for diagnosing whether AsymFlow loss is stuck in specific t-ranges
    (e.g., near t=1 where the recovery formula has 1/(1-t) blowup, or near t=0
    where M_t is most extreme).
    """

    def __init__(self, num_buckets: int = 10):
        self.num_buckets = num_buckets
        self.reset()

    def reset(self):
        self.sum = [0.0] * self.num_buckets
        self.count = [0] * self.num_buckets

    def update(self, t, per_sample_loss):
        """t: 1D tensor (B,) in [0,1]; per_sample_loss: 1D tensor (B,)."""
        # detach and CPU once
        t_list = t.detach().clamp_(0.0, 1.0 - 1e-6).cpu().tolist()
        l_list = per_sample_loss.detach().cpu().tolist()
        N = self.num_buckets
        for tv, lv in zip(t_list, l_list):
            b = min(int(tv * N), N - 1)
            self.sum[b] += float(lv)
            self.count[b] += 1

    def summary(self):
        """Return {'t[0.0,0.1)': avg_loss, ..., 't[0.9,1.0)': avg_loss,
                  '_n[0.0,0.1)': count, ...}"""
        out = {}
        for i in range(self.num_buckets):
            lo = i / self.num_buckets
            hi = (i + 1) / self.num_buckets
            n = self.count[i]
            avg = (self.sum[i] / n) if n > 0 else None
            key_loss = f't_{lo:.1f}_{hi:.1f}'
            out[key_loss] = avg
            out[f'n_{lo:.1f}_{hi:.1f}'] = n
        return out
