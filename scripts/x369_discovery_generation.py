"""Read-only admission of the actual device-discovery checkpoint into generation.

Reuse the existing integrated host receipt and the existing supervisor.
This bridge does not create devices, recover leases, or authorize a run.
Only the fixed-source, byte-identical host/device witness is admitted here.
"""
import json
import math
from pathlib import Path
import subprocess
from scripts.x369_packed_display_plan import require, sha

def requested(a):
    return getattr(a, "weld_discovery_prior", None) is not None

def admit(a, host, manifest, cp):
    """Validate raw operator-local evidence, never the remote summary."""
    root = a.weld_discovery_prior.resolve(strict=True)
    pin = a.weld_discovery_prior_sha256
    receipt = root / "receipt.json"
    require(sha(receipt) == pin, "exact device discovery predecessor")
    q = json.loads(receipt.read_bytes())
    require(q["schema"] == "x369.history-device-discovery.v1" and
            q["status"] == "PASS_DEVICE_HISTORY_DISCOVERY" and
            q["native_device_execution"] is True and q["full_score_parity"] is True and
            q["heldout_used_for_training"] is False and
            q["counts_as_new_training"] is False and
            q["new_transitions"] == q["new_asset_groups"] == 0 and
            q["core_head"] == a.core_head and
            q["preflight_sha256"] == a.preflight_sha256 and
            q["prepared_sha256"] == a.generation_prepared_sha256 and
            q["training_identity"] == manifest["training_identity"] and
            q["parent_receipt_sha256"] == a.weld_qualification_sha256,
            "fixed-source device discovery scope")
    require(cp == (root / "weld-model.x369").resolve(strict=True) and
            cp.is_relative_to(root) and
            sha(cp) == q["model_sha256"] == host["model_sha256"] == a.generation_checkpoint_sha256 and
            sha(cp.with_suffix(".credit")) == q["credit_sha256"] == host["credit_sha256"] and
            sha(root / "discovery-quality.jsonl") == q["stdout_sha256"] == host["development_report_sha256"] and
            sha(root / "gpu-history-discovery.u32") == q["table_sha256"],
            "actual device-produced checkpoint, credit and original quality parity")
    for name, key in (("history-discovery-diagnostic.json", "diagnostic_sha256"),
                      ("display-progress.json", "display_sha256"),
                      ("display-runtime.json", "runtime_sha256")):
        require(sha(root / name) == q[key], "discovery evidence digest: " + name)
    diag = json.loads((root / "history-discovery-diagnostic.json").read_bytes())
    display = json.loads((root / "display-progress.json").read_bytes())
    runtime = json.loads((root / "display-runtime.json").read_bytes())
    require(diag["schema"] == "x369.resident.history-discovery.v1" and
            diag["native_device_execution"] is True and diag["full_score_parity"] is True and
            diag["counts_as_new_training"] is False and
            all(diag[k] == q[k] for k in ("model_sha256", "credit_sha256", "stdout_sha256",
                                          "table_sha256", "packet_sha256", "training_identity",
                                          "prepared_sha256", "preflight_sha256")) and
            diag["source_head"] == q["core_head"] and
            display["positive_during"] is True and display["positive_after"] is True and
            runtime["graphics_compute_verified"] is True,
            "observed device discovery parity")
    obs = q["observer_id"]
    require(isinstance(obs, str) and obs and Path(obs).name == obs and obs not in (".", ".."),
            "discovery observer identity")
    finish = root / "runtime" / ("observer_" + obs) / "finish.json"
    require(sha(finish) == q["observer_finish_sha256"], "discovery observer finish digest")
    o = json.loads(finish.read_bytes())
    require(o["session_id"] == obs and o["boot_id"] == q["boot_id"] and
            o["host_observation_complete"] is True and not o["errors"],
            "complete independent predecessor observation")
    require(sha(receipt) == pin, "discovery predecessor changed")
    return q, dict(discovery_prior=str(root), discovery_receipt_sha256=pin,
                   discovery_source_head=q["source_head"], discovery_table_sha256=q["table_sha256"],
                   discovery_credit_sha256=q["credit_sha256"], discovery_driver_sha256=runtime["driver_sha256"])

def current(a, local, source_head, host, manifest, cp):
    """Check the predecessor against the current lease before arming."""
    q, lineage = admit(a, host, manifest, cp)
    old = q["source_head"]
    require(isinstance(old, str) and len(old) == 40 and all(c in "0123456789abcdef" for c in old),
            "exact historical source commit")
    root = Path(__file__).resolve().parents[1]
    require(subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", old, source_head],
                           timeout=5, check=False).returncode == 0,
            "generation source must descend from observed discovery source")
    require(q["boot_id"] == local.boot_id and q["lease_sha256"] == sha(local.state),
            "discovery is not the current observed lease predecessor")
    return lineage

def completion(diag, steps, vocab):
    """Operational parity is not useful generation or sustained training."""
    generated = diag["generated"]
    require(type(steps) is int and 1 <= steps <= 128 and
            isinstance(generated, list) and all(type(x) is int and 0 <= x < vocab for x in generated) and
            diag["requested_steps"] == steps and diag["generated_tokens"] == len(generated) <= steps and
            type(diag["invalid_readout_stop"]) is bool and
            diag["native_device_execution"] is True and
            diag["output_parity"] is True and diag["history_parity"] is True,
            "actual native generation completion evidence")
    def rate(seconds):
        require(type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0,
                "positive generation timing")
        return len(generated) / seconds
    gpu = rate(diag["submit_to_fence_ms"] / 1000)
    resident = rate(diag["wall_ms"] / 1000)
    end_to_end = rate(diag["end_to_end_seconds"])
    require(math.isclose(gpu, diag["actual_generated_tokens_per_second"], rel_tol=1e-9) and
            math.isclose(resident, diag["resident_wall_tokens_per_second"], rel_tol=1e-9),
            "generation rate parity")
    full = len(generated) == steps and not diag["invalid_readout_stop"]
    grams = [tuple(generated[i:i+8]) for i in range(max(0, len(generated)-7))]
    return dict(full_generation=full, generated_tokens=len(generated), requested_steps=steps,
                gpu_tokens_per_second=gpu, resident_tokens_per_second=resident,
                end_to_end_tokens_per_second=end_to_end, minimum_resident_tokens_per_second=900,
                rate_pass=resident >= 900, bounded_example_pass=full and resident >= 900,
                unique_tokens=len(set(generated)), repeated_output_8grams=len(grams)-len(set(grams)),
                sustained_training_qualified=False, sustained_language_quality_qualified=False)
