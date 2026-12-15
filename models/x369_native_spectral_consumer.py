"""Thin bridge from the original LILA metric chart to SLR native arithmetic.

Johl Brown / DASHI, ChatGPT-assisted. Original Leech-LILA Anatolii
Kornienko; original C3² wave chart and Fourier prior art separately credited.
No learning-path mutation, GPU claim, or full-source observation assumption.
"""
from pathlib import Path
import math
import struct
import subprocess
import torch
from scripts.x369_route_geometry384 import metric_chart

_SCHEMA = "SL-SPECTRAL-PAIR-V1"
def _hex(x):
    return struct.pack(">d", float(x)).hex()
def _float(x):
    if len(x) != 16:
        raise ValueError("native binary64 receipt")
    y = struct.unpack(">d", bytes.fromhex(x))[0]
    if not math.isfinite(y):
        raise ValueError("nonfinite native receipt")
    return y

@torch.no_grad()
def native_pair_scores(features, weight, *, tolerance, executable):
    """Frozen linear consumer in the existing metric chart, no fallback.

    Native gate certifies exact-real dot products of the represented chart
    coefficients. It does NOT certify FP chart conversion or the original
    GPU matmul's rounding. Full inputs are present for certificate payment.
    This is opt-in host calibration, not resident learning or sparse sensor
    acquisition. Refused scores return None, never a default approximation.
    """
    if (features.ndim != 2 or weight.ndim != 2 or features.shape[1] != weight.shape[1]
            or features.shape[1] == 0 or features.shape[1] % 24
            or features.dtype != weight.dtype or features.device != weight.device
            or features.dtype not in (torch.float32, torch.float64)
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("aligned original metric chart and tolerance")
    path = Path(executable).expanduser().resolve(strict=True)
    count = features.shape[0] * weight.shape[0]
    n = features.shape[1]
    if count == 0 or count*n > 400000:
        raise ValueError("native packet budget")
    # Existing chart computes actual four real conjugate pairs per 8D lane.
    x = metric_chart(features).detach().cpu().double().tolist()
    w = metric_chart(weight).detach().cpu().double().tolist()
    lines = [f"{_SCHEMA} {count} {n} {_hex(tolerance)}"]
    for a in x:
        for b in w:
            lines.append(" ".join(map(_hex, a)))
            lines.append(" ".join(map(_hex, b)))
    proc = subprocess.run([str(path)], input="\n".join(lines)+"\n",
                          capture_output=True, text=True, timeout=90, check=True)
    rows = proc.stdout.splitlines()
    if not rows or rows[0] != f"{_SCHEMA} {count}" or len(rows) != count+1:
        raise ValueError("native receipt shape")
    out = []
    for line in rows[1:]:
        fields = line.split()
        if fields == ["REFUSE"]:
            out.append(None)
            continue
        if len(fields) != 7 or fields[0] != "PASS":
            raise ValueError("native receipt schema")
        pairs = int(fields[1])
        score, ex, ew, rounding, error = map(_float, fields[2:])
        if not 0 <= pairs <= 4 or min(ex, ew, rounding, error) < 0 or error > tolerance:
            raise ValueError("native receipt range")
        out.append(dict(pairs_per_block=pairs, score=score,
                        omitted_state_energy_upper=ex, omitted_covector_energy_upper=ew,
                        acquisition_error_upper=rounding, total_error_upper=error))
    return dict(shape=(len(x), len(w)), receipts=out,
                represented_metric_chart=True, chart_rounding_certified=False,
                full_input_observed=True, training_path_mutated=False)
