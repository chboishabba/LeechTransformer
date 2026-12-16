"""Same-boot operational admission after a proven display sampling gap.

No GPU dispatch. The old supervisor latch is retained as evidence, not erased.
Only the observation-gap case is covered, not a timeout, hang or hardware fault.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from scripts import x369_device_lease as lease
from scripts.x369_packed_display_execution import delta, snapshot


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def display_gap(report, device, old):
    require(report.get("schema") == "x369.display-progress.v1"
            and report.get("device") == device
            and report.get("physical_retirement_certified") is False,
            "original display report required")
    rows = report["samples"]
    require(len(rows) >= 3 and rows[0]["phase"] == "before",
            "incomplete original display samples")
    gaps = []
    for a, b in zip(rows, rows[1:]):
        movement = delta(a, b)
        require(movement == b["delta_gfx_ns"], "display sample delta changed")
        if (a["phase"] == "before" and b["phase"] == "during"
                and b["monotonic_ns"] - a["monotonic_ns"] > 5_000_000_000
                and b["monotonic_ns"] >= old["monotonic_ns"]):
            gaps.append((a["monotonic_ns"], b["monotonic_ns"]))
    require(len(gaps) == 1, "expected initial pre-run to during sampling gap")
    require(any(r["phase"] == "before" and r["delta_gfx_ns"] > 0 for r in rows),
            "original positive pre-run activity missing")
    return rows[-1], gaps[0]


def passive_display(device, previous):
    first = snapshot(device)
    if previous is not None:
        delta(previous, first)
    limit = time.monotonic() + 5
    while time.monotonic() < limit:
        time.sleep(.25)
        last = snapshot(device)
        if delta(first, last) > 0:
            return first, last
    raise ValueError("no fresh positive KWin progress")


def journal_check(cursor, boot_id):
    q = lease.kernel_since(cursor, include_rows=True)
    require(q.get("complete") is True and q.get("cursor") == cursor
            and not q.get("fault_lines") and q.get("end_cursor"),
            "incomplete or fault-containing kernel interval")
    records = q.pop("records")
    require(records and records[0].get("__CURSOR") == cursor
            and records[-1].get("__CURSOR") == q["end_cursor"]
            and all(r.get("_BOOT_ID", "").replace("-", "") == boot_id.replace("-", "")
                    for r in records), "kernel interval identity mismatch")
    return q, records


def requalify(local, marker, report_path, *, accept_observation_gap_risk=False,
              proc_root=Path("/proc"), kfd_root=Path("/sys/class/kfd/kfd/proc"),
              pci_root=Path("/sys/bus/pci/devices")):
    """Caller holds both supervisor and lease locks, with check=False."""
    require(accept_observation_gap_risk is True, "explicit operational risk acknowledgement required")
    marker = Path(marker)
    require(marker.parent.resolve() == local.root.resolve() and not marker.is_symlink()
            and marker.name.startswith("supervisor-fault-") and marker.suffix == ".json"
            and list(local.root.glob("supervisor-fault-*.json")) == [marker],
            "exact single unresolved supervisor latch required")
    marker_raw = marker.read_bytes()
    m = json.loads(marker_raw)
    prior_raw = local.state.read_bytes()
    old = json.loads(prior_raw)
    pid = m.get("pid")
    pre_arm = (
        m.get("schema") == "x369.supervisor-fault.v1"
        and m.get("device") == old.get("device") == local.device
        and m.get("boot_id") == old.get("boot_id") == local.boot_id
        and m.get("reason") == "termination_required"
        and m.get("exit_at_latch") is None
        and m.get("physical_retirement_certified") is False
        and type(pid) is int and pid > 0
        and old.get("attempt_id") == m.get("previous_attempt_id")
        and old.get("status") == "complete"
        and old.get("physical_retirement_certified") is False
    )
    obs_budget_gap = (
        m.get("schema") == "x369.supervisor-fault.v1"
        and m.get("device") == old.get("device") == local.device
        and m.get("boot_id") == old.get("boot_id") == local.boot_id
        and m.get("reason") == "termination_required"
        and m.get("exit_at_latch") is None
        and m.get("physical_retirement_certified") is False
        and type(pid) is int and pid > 0 and old.get("pid") == pid
        and old.get("attempt_id") != m.get("previous_attempt_id")
        and old.get("status") == "blocked"
        and old.get("physical_retirement_certified") is False
        and old.get("exit_returncode") == -9
        and old.get("stage") == "missing_child_attempt"
        and (old.get("kernel_observation") or {}).get("observer_error") == "ValueError('passive observation session budget insufficient for child')"
    )
    require(pre_arm or obs_budget_gap or (
            m.get("schema") == "x369.supervisor-fault.v1"
            and m.get("device") == old.get("device") == local.device
            and m.get("boot_id") == old.get("boot_id") == local.boot_id
            and m.get("reason") == "termination_required"
            and m.get("exit_at_latch") is None
            and m.get("physical_retirement_certified") is False
            and type(pid) is int and pid > 0 and old.get("pid") == pid
            and old.get("attempt_id") != m.get("previous_attempt_id")
            and old.get("status") == "blocked"
            and old.get("physical_retirement_certified") is False
            and old.get("exit_returncode") == -9 and old.get("exit_observed_ns")
            and str(old.get("stage", "")).startswith("resident_x369_")),
            "not an independently observed resident child terminated after a non-deadline supervision refusal")
    if obs_budget_gap and "cold_boot_receipt" not in old:
        prev_log = local.root / f"attempt-{m['previous_attempt_id']}.jsonl"
        prev = json.loads(prev_log.read_text().splitlines()[0])
        old = {**old, "requires_passive_observer": prev.get("requires_passive_observer"), "cold_boot_receipt": prev.get("cold_boot_receipt")}
    local._verify_boot_receipt(old)
    ko = old.get("kernel_observation") or {}
    if pre_arm or obs_budget_gap:
        capture_raw = None
        report_raw = Path(report_path).read_bytes() if report_path and Path(report_path).exists() else None
        if report_raw is not None and not obs_budget_gap and not m.get("deadline_exceeded"):
            previous, gap = display_gap(json.loads(report_raw), local.device, old)
        else:
            previous, gap = None, [0, 0]
    else:
        require(ko.get("cursor") == m.get("kernel_cursor") and ko.get("end_cursor")
                and ko.get("observer_session_id") and not ko.get("fault_lines")
                and not any(ko.get(k) for k in ("error", "observer_error", "headless_error"))
                and (ko.get("complete") is True or
                     (ko.get("complete") is False and ko.get("supervisor_cleanup_failed") is True))
                and not ko.get("coredump_info_error")
                and (ko.get("coredump_info") or {}).get("returncode", 1) != 0,
                "prior kernel or exit evidence does not support observation-only refusal")
        capture = Path(ko["kernel_capture_path"])
        capture_raw = capture.read_bytes()
        require(digest(capture_raw) == ko.get("kernel_capture_sha256"), "original journal capture changed")
        cap = json.loads(capture_raw)
        records = cap["records"]
        require(cap["device"] == local.device and cap["boot_id"] == local.boot_id
                and records and records[0].get("__CURSOR") == m["kernel_cursor"]
                and records[-1].get("__CURSOR") == ko["end_cursor"]
                and not any(lease.FAULT_PATTERN.search(str(r.get("MESSAGE", ""))) for r in records),
                "original journal capture scope or contents refused")
        report_path = Path(report_path)
        report_raw = report_path.read_bytes()
        if not m.get("deadline_exceeded"):
            previous, gap = display_gap(json.loads(report_raw), local.device, old)
        else:
            previous, gap = None, [0, 0]

    def check_inactive():
        require(not (Path(proc_root)/str(pid)).exists(), "old child PID remains")
        require(Path(kfd_root).is_dir() and not any(Path(kfd_root).iterdir()),
                "KFD process inventory unavailable or not empty")
        dev = Path(pci_root)/local.device
        require(dev.is_dir() and not (dev/"devcoredump").exists()
                and not any((dev/"drm").glob("card*/device/devcoredump")),
                "device absent or devcoredump present")

    check_inactive()
    full = lease.kernel_full_boot(local.device, local.boot_id)
    require(full.get("complete") is True and not full.get("fault_lines"),
            "full boot kernel coverage refused")
    first, last = passive_display(local.device, previous)
    # Reopen the whole interval, including all time spent sampling KWin.
    journal, fresh_records = journal_check(m["kernel_cursor"], local.boot_id)
    require(pre_arm or any(r.get("__CURSOR") == ko["end_cursor"] for r in fresh_records),
            "prior observed-exit cursor not retained")
    check_inactive()
    require(local.state.read_bytes() == prior_raw and marker.read_bytes() == marker_raw
            and list(local.root.glob("supervisor-fault-*.json")) == [marker],
            "incident changed during observation")

    archive = local.root/("same-boot-supervisor-gap-"+uuid.uuid4().hex)
    archive.mkdir(mode=0o700)
    # Exact bytes, not reconstructed documents. Persist evidence before
    # publishing a replacement lease. The active latch remains until last.
    for name, raw in (("prior-state.json", prior_raw), ("prior-marker.json", marker_raw),
                      ("prior-display.json", report_raw), ("prior-kernel.json", capture_raw)):
        if raw is None:
            continue
        with (archive/name).open("xb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
    lease.write_atomic(archive/"fresh-kernel.json", dict(records=fresh_records))
    receipt = dict(schema="x369.same-boot-supervisor-gap.v1",
        device=local.device, boot_id=local.boot_id, prior_pid=pid,
        prior_attempt_id=old["attempt_id"], prior_state_sha256=digest(prior_raw),
        prior_marker_sha256=digest(marker_raw),
        prior_display_sha256=(digest(report_raw) if report_raw is not None else None),
        prior_kernel_sha256=(digest(capture_raw) if capture_raw is not None else None),
        fresh_kernel_sha256=lease.sha(archive/"fresh-kernel.json"),
        gap_monotonic_ns=list(gap), current_display=[first,last],
        full_boot_kernel_rows=full["rows"], kernel_observation=journal,
        operator_observation_gap_risk_accepted=True, pid_reaped=True,
        kfd_active_procs=0, gpu_commands=0, physical_retirement_certified=False,
        real_recovery_admitted=False, prior_workload_accepted=False)
    receipt_path = archive/"receipt.json"
    lease.write_atomic(receipt_path, receipt)
    local.row = dict(schema="x369.device-lease.v1", status="complete",
        device=local.device, boot_id=local.boot_id, pid=None,
        attempt_id=uuid.uuid4().hex, reset_generation=None,
        stage="same_boot_supervisor_gap_requalified", requires_passive_observer=True,
        physical_retirement_certified=False, real_recovery_admitted=False,
        prior_workload_accepted=False, cold_boot_receipt=old["cold_boot_receipt"],
        same_boot_requal_receipt=dict(path=str(receipt_path),sha256=lease.sha(receipt_path)),
        kernel_observation=journal, realtime_ns=time.time_ns())
    local.persist()
    # If interrupted before this move the still-active latch refuses all
    # execution, even though the replacement state is already durable.
    os.rename(marker, archive/"resolved-marker.json")
    for directory in (archive, local.root):
        fd=os.open(directory,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    local.check_current_cold_boot()
    return receipt_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--marker", required=True, type=Path)
    p.add_argument("--display-progress", required=True, type=Path)
    p.add_argument("--accept-observation-gap-risk", action="store_true")
    a = p.parse_args()
    if not a.accept_observation_gap_risk:
        p.error("explicit operational risk acknowledgement required")
    local = lease.local_lease()
    with (local.root/"supervisor.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with local.lock(check=False):
            result = requalify(local,a.marker,a.display_progress,
                               accept_observation_gap_risk=True)
    print(json.dumps(dict(receipt=str(result),state=local.read()),indent=2))


if __name__ == "__main__":
    main()
