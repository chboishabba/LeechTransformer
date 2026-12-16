"""Read-only admission of the actual device-discovery checkpoint into generation.

Reuse the existing integrated host receipt and the existing supervisor.
This bridge does not create devices, recover leases, or authorize a run.
Fixed source uses the host parity witness; extension uses the admitted source union.
"""
import json
import math
from pathlib import Path
import subprocess
from scripts.x369_packed_display_plan import require, sha

# Exact reviewed source successor only; never relabel old native evidence.
BASE_CORE="d22eaa71e17a5a68643990b99c848d5fb4617f06"
STREAMED_CORE="8389ccdb499eae607f1218e4b62ab48b21da9f6b"
QUALIFIED_CHAIN_CORE="eff329e8c2087275ee81790d992dbfa4742e4f2d"
SEALED_CHAIN_CORE="a8e0161d77382e80826a1a244cbb80eb80c40507"
HISTORY_CACHE_CORE="a2133f7a35a40820ab1f87cd4e90913576ce418b"
EVENT_FABRIC_CORE="ddf61c3593293406c3b49fcdba5efd64891d3834"
DECISION_D2H_CORE="6450c719329e86b846575b1e9b7989e9567e3d00"
REVERSE_INDEX_CORE="8899edcd76b53391da1d4935cc325a2b9b5003af"
ARCHIVE_16M_CORE="c9aa804d8b9db8cffb04a400c01ec03a0e0b8bd8"
CHAIN_CORE="e7e4e1f391de7d06516d28b2f20e40b1e64c739b"
STREAMED_CORES=(STREAMED_CORE,QUALIFIED_CHAIN_CORE,SEALED_CHAIN_CORE,HISTORY_CACHE_CORE,EVENT_FABRIC_CORE,DECISION_D2H_CORE,REVERSE_INDEX_CORE,ARCHIVE_16M_CORE,CHAIN_CORE)

def parent_native_identity(a,q):
    if q["core_head"]==a.core_head:
        require(q["preflight_sha256"]==a.preflight_sha256,"same-core predecessor preflight")
    else:
        require(a.core_head in STREAMED_CORES and q["core_head"] in (BASE_CORE,STREAMED_CORE,QUALIFIED_CHAIN_CORE,SEALED_CHAIN_CORE,HISTORY_CACHE_CORE,EVENT_FABRIC_CORE,DECISION_D2H_CORE,REVERSE_INDEX_CORE,ARCHIVE_16M_CORE) and
                (q["core_head"]==BASE_CORE or a.core_head in (QUALIFIED_CHAIN_CORE,SEALED_CHAIN_CORE,HISTORY_CACHE_CORE,EVENT_FABRIC_CORE,DECISION_D2H_CORE,REVERSE_INDEX_CORE,ARCHIVE_16M_CORE,CHAIN_CORE)) and
                q["schema"]=="x369.history-device-discovery.v1" and
                q["status"]=="PASS_DEVICE_HISTORY_DISCOVERY",
                "only exact streamed-native successor may reopen old device evidence")
        require(subprocess.run(["git","-C",str(a.core),"merge-base","--is-ancestor",q["core_head"],a.core_head],
                timeout=5,check=False).returncode==0,"streamed native source ancestry")
    return q["core_head"],q["preflight_sha256"]

def requested(a):
    return getattr(a, "weld_discovery_prior", None) is not None

def observed(root, pin, core_head, preflight_sha256, prepared_sha256, manifest, cp):
    """Reopen the immutable device result and all observed evidence."""
    root = root.resolve(strict=True)
    receipt = root / "receipt.json"
    require(sha(receipt) == pin, "exact device discovery predecessor")
    q = json.loads(receipt.read_bytes())
    require(q["schema"] == "x369.history-device-discovery.v1" and
            q["status"] == "PASS_DEVICE_HISTORY_DISCOVERY" and
            q["native_device_execution"] is True and
            (q.get("full_score_parity") is True or q.get("terminal_decision_parity") is True) and
            q["heldout_used_for_training"] is False and
            q["core_head"] == core_head and q["preflight_sha256"] == preflight_sha256 and
            q["prepared_sha256"] == prepared_sha256 and q["training_identity"] == manifest["training_identity"],
            "observed device discovery scope")
    if q["counts_as_new_training"] is True:
        require("extension" in manifest,"extension manifest required for new training")
        e = manifest["extension"]
        require(q["new_transitions"] == e["new_transitions"] > 0 and
                q["new_asset_groups"] == e["new_asset_groups"] > 0,
                "actual disjoint device training extent")
    else:
        require(q["counts_as_new_training"] is False and q["new_transitions"] == q["new_asset_groups"] == 0,
                "fixed-source device discovery extent")
    require(cp == (root / "weld-model.x369").resolve(strict=True) and cp.is_relative_to(root) and
            sha(cp) == q["model_sha256"] and sha(cp.with_suffix(".credit")) == q["credit_sha256"] and
            sha(root / "discovery-quality.jsonl") == q["stdout_sha256"],
            "actual device-produced checkpoint and credit")
    if q.get("terminal_decision_parity") is True:
        require(q.get("full_score_parity") is False and
            q.get("device_evidence_kind")=="terminal-decisions" and
            sha(root/"gpu-history-decisions.u32")==q["device_evidence_sha256"],
            "actual terminal device decision evidence")
    else:
        require(q.get("full_score_parity") is True and
            sha(root/"gpu-history-discovery.u32")==q["table_sha256"],
            "historical full device table evidence")
    for name, key in (("history-discovery-diagnostic.json", "diagnostic_sha256"),
                      ("display-progress.json", "display_sha256"),
                      ("display-runtime.json", "runtime_sha256")):
        require(sha(root / name) == q[key], "discovery evidence digest: " + name)
    diag = json.loads((root / "history-discovery-diagnostic.json").read_bytes())
    display = json.loads((root / "display-progress.json").read_bytes())
    runtime = json.loads((root / "display-runtime.json").read_bytes())
    require(diag["schema"] == "x369.resident.history-discovery.v1" and
            diag["native_device_execution"] is True and
            (diag.get("full_score_parity") is True or diag.get("terminal_decision_parity") is True) and
            diag["counts_as_new_training"] is q["counts_as_new_training"] and
            all(diag[k] == q[k] for k in ("model_sha256", "credit_sha256", "stdout_sha256",
                                          "packet_sha256", "training_identity",
                                          "prepared_sha256", "preflight_sha256")) and
            diag["source_head"] == q["core_head"] and
            display["positive_during"] is True and display["positive_after"] is True and
            runtime["graphics_compute_verified"] is True,
            "observed device discovery parity")
    if "feature_cache_sha256" in q:
        require(q["counts_as_new_training"] is True and
            sha(root/"weld-model.features")==q["feature_cache_sha256"]==diag["feature_cache_sha256"] and
            q["feature_cache_audit"]==diag["feature_cache_audit"],"actual retained feature credit")
    if "credit_index_sha256" in q:
        require(q["counts_as_new_training"] is True and sha(root/"weld-model.index")==q["credit_index_sha256"]==
            diag["credit_index_sha256"] and q["credit_index_use"]==diag["credit_index_use"],
            "actual sparse reverse credit index")
    if q["counts_as_new_training"]:
        require(diag["new_transitions"]==q["new_transitions"] and diag["new_asset_groups"]==q["new_asset_groups"] and
                q["delta_sha256"]==manifest["extension"]["delta_sha256"] and
                q["parent_device_receipt_sha256"]==q["parent_receipt_sha256"],
                "verified new source extent and actual device predecessor")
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
    evidence=q.get("device_evidence_sha256",q.get("table_sha256"))
    return q, dict(discovery_prior=str(root), discovery_receipt_sha256=pin,
                   discovery_source_head=q["source_head"], discovery_evidence_sha256=evidence,
                   discovery_credit_sha256=q["credit_sha256"], discovery_driver_sha256=runtime["driver_sha256"])

def admit(a, host, manifest, cp):
    """Fixed source requires host parity; extension requires exact parent union admission."""
    q, lineage = observed(a.weld_discovery_prior, a.weld_discovery_prior_sha256,
        a.core_head, a.preflight_sha256, a.generation_prepared_sha256, manifest, cp)
    require(q["parent_receipt_sha256"] == a.weld_qualification_sha256 and
            q["model_sha256"] == a.generation_checkpoint_sha256,"device parent/checkpoint binding")
    if getattr(a,"weld_parent_prepared",None) is None:
        require(q["counts_as_new_training"] is False and
                q["model_sha256"] == host["model_sha256"] and q["credit_sha256"] == host["credit_sha256"] and
                q["stdout_sha256"] == host["development_report_sha256"], "fixed-source host/device parity")
    else:
        require(q["counts_as_new_training"] is True, "genuine extended device checkpoint")
    return q, lineage

def current_predecessor(q, local, source_head):
    require(q.get("terminal_acquisition",True) is True,"only terminal observed acquisition may authorize a new GPU attempt")
    old = q["source_head"]
    require(isinstance(old, str) and len(old) == 40 and all(c in "0123456789abcdef" for c in old),
            "exact historical source commit")
    root = Path(__file__).resolve().parents[1]
    require(subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", old, source_head],
                           timeout=5, check=False).returncode == 0,
            "current source must descend from observed discovery source")
    require(q["boot_id"] == local.boot_id and q["lease_sha256"] == sha(local.state),
            "discovery is not the current observed lease predecessor")

def current(a, local, source_head, host, manifest, cp):
    q, lineage = admit(a, host, manifest, cp)
    return read_only_predecessor(a,local,source_head,q,lineage)

def continuation_predecessor(a, local, source_head, cp):
    """Require an observed device predecessor for a new device delta.
    A read-only generation return may intervene, but no unrelated GPU job.
    The original supervisor still controls the current operational lease.
    """
    parent = a.weld_parent_prepared.resolve(strict=True)
    manifest_path = parent / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    root = a.weld_qualification.resolve(strict=True)
    receipt=root/"receipt.json"
    require(sha(receipt)==a.weld_qualification_sha256,"exact historical device receipt")
    old=json.loads(receipt.read_bytes())
    parent_core,parent_gate=parent_native_identity(a,old)
    q, lineage = observed(root, a.weld_qualification_sha256, parent_core,
        parent_gate, sha(manifest_path), manifest, cp)
    return read_only_predecessor(a,local,source_head,q,lineage)

def generation_return(bridge,pin,q,lineage):
    """Immutable evidence only; current lease is checked by the caller.

    A return remains a read-only consumer of the same original discovery,
    including when earlier read-only returns preceded it.
    """
    bridge = bridge.resolve(strict=True)
    f = bridge / "display-weld-generation-accepted.json"
    require(sha(f)==pin,"exact observed generation return")
    g = json.loads(f.read_bytes())
    require(g["schema"]=="x369.packed-display-weld-generation-accepted.v1" and
        g["discovery_receipt_sha256"]==lineage["discovery_receipt_sha256"] and
        g["discovery_prior"]==lineage["discovery_prior"] and g["checkpoint_sha256"]==q["model_sha256"] and
        g["core_head"]==q["core_head"] and g["prepared_sha256"]==q["prepared_sha256"] and
        g["boot_id"]==q["boot_id"] and g["discovery_credit_sha256"]==q["credit_sha256"],
        "generation return must consume the same learned checkpoint")
    for name,key in (("generation-diagnostic.json","diagnostic_sha256"),
                     ("display-progress.json","display_sha256"),("display-runtime.json","runtime_sha256")):
        require(sha(bridge/name)==g[key],"generation evidence digest")
    d=json.loads((bridge/"generation-diagnostic.json").read_bytes())
    v=json.loads((bridge/"display-progress.json").read_bytes())
    x=json.loads((bridge/"display-runtime.json").read_bytes())
    require(d["schema"]=="x369.resident.weld-generation.v1" and
        d["checkpoint_sha256"]==q["model_sha256"] and d["source_head"]==q["core_head"] and
        d["prepared_sha256"]==q["prepared_sha256"] and d["preflight_sha256"]==q["preflight_sha256"] and
        d["native_device_execution"] is True and d["output_parity"] is True and d["history_parity"] is True and
        v["positive_during"] is True and v["positive_after"] is True and
        x["graphics_compute_verified"] is True and x["driver_sha256"]==lineage["discovery_driver_sha256"],
        "observed read-only generation parity")
    obs=g["observer_id"]
    require(isinstance(obs,str) and obs and Path(obs).name==obs and obs not in (".",".."),
        "generation observer identity")
    finish=bridge/"runtime"/("observer_"+obs)/"finish.json"
    require(sha(finish)==g["observer_finish_sha256"],"generation observer digest")
    o=json.loads(finish.read_bytes())
    require(o["session_id"]==obs and o["boot_id"]==g["boot_id"] and
        o["host_observation_complete"] is True and not o["errors"],"generation observation complete")
    require(sha(f)==pin,"generation predecessor changed")
    return g,dict(generation_prior=str(bridge),generation_receipt_sha256=pin)

def read_only_predecessor(a,local,source_head,q,lineage):
    require(q.get("terminal_acquisition",True) is True,"only terminal observed acquisition may authorize GPU continuation")
    bridge=getattr(a,"weld_generation_prior",None)
    pin=getattr(a,"weld_generation_prior_sha256",None)
    require((bridge is None)==(pin is None),"paired read-only generation return")
    if bridge is None:
        current_predecessor(q,local,source_head)
        return lineage
    g,returned=generation_return(bridge,pin,q,lineage)
    current_predecessor(g,local,source_head)
    return {**lineage,**returned}

def generation_publication_predecessor(a,q,lineage,workload,registered_lease,boot_id):
    """After a successful child the lease has advanced. Reopen the exact
    registered pre-child evidence, never equate it with the new lease."""
    bridge=getattr(a,"weld_generation_prior",None)
    pin=getattr(a,"weld_generation_prior_sha256",None)
    require((bridge is None)==(pin is None),"paired read-only generation return")
    prior=q;extra={}
    if bridge is not None:
        prior,extra=generation_return(bridge,pin,q,lineage)
    expected={**lineage,**extra}
    require(all(workload.get(k)==v for k,v in expected.items()) and
        ("generation_receipt_sha256" in workload)==bool(extra) and
        prior["lease_sha256"]==registered_lease and prior["boot_id"]==boot_id,
        "exact observed generation predecessor at registration")
    return expected

def training_completion(diag, transitions):
    """Bounded new target-token rate, not weighted scores or original B64 training."""
    require(type(transitions) is int and transitions > 0 and
            diag["counts_as_new_training"] is True and diag["new_transitions"] == transitions and
            diag["native_device_execution"] is True and
            (diag.get("full_score_parity") is True or diag.get("terminal_decision_parity") is True),
            "actual new source learning")
    elapsed = diag["end_to_end_seconds"]
    require(type(elapsed) in (float,int) and math.isfinite(elapsed) and elapsed > 0,
            "positive child end-to-end learning time")
    rate = transitions / elapsed
    return dict(new_target_tokens=transitions, child_end_to_end_seconds=elapsed,
                new_target_tokens_per_second=rate, bounded_rate_pass=rate >= 900,
                sustained_training_qualified=False)

def completion(diag, steps, vocab):
    """Operational parity is not useful generation or sustained training."""
    generated = diag["generated"]
    require(type(steps) is int and 1 <= steps <= 4096 and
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
