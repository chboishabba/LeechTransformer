"""Explicit milestone-retained checkpoint contract for NEW Gate F runs.

Historical full-retention registrations are unchanged. This policy keeps
all ordered receipts, the latest resumable state, and every registered
anchor. Non-anchor payloads are deliberately disposable AFTER a verified
successor is durably published. Their historical bytes are NOT recoverable
or claimed audited. No pruning of unregistered paths or old runs.
"""
import os,shutil
from pathlib import Path

def policy(reg):
    p=reg.get("spec",{}).get("checkpoint_retention")
    if p is None:return None
    if (not isinstance(p,dict) or set(p)!={"kind","anchors","reserve_bytes","max_checkpoint_bytes"}
        or p["kind"]!="milestone_latest_v1" or not isinstance(p["anchors"],list)
        or any(type(x) is not int for x in p["anchors"])
        or p["anchors"]!=sorted(set(p["anchors"]))
        or not set(p["anchors"])<=set(reg["schedule"]) or reg["schedule"][-1] not in p["anchors"]
        or type(p["reserve_bytes"]) is not int or p["reserve_bytes"]<0
        or type(p["max_checkpoint_bytes"]) is not int or p["max_checkpoint_bytes"]<=0
        or reg.get("continuation") is not None or reg.get("spec",{}).get("continuation") is not None
        or reg.get("method")=="process_federated"):
        raise ValueError("explicit fresh milestone checkpoint retention")
    return p

def paths(root,step):
    return (root/f"step_{step:06d}.pt",root/f"receipt_{step:06d}.json",
            root/f"retired_{step:06d}.json")

def marker(root,step,successor,registration_sha,sha,read):
    cp,rp,_=paths(root,step);_,sp,_=paths(root,successor)
    q=read(rp.read_bytes());s=read(sp.read_bytes())
    if q["registration_sha256"]!=registration_sha or s["registration_sha256"]!=registration_sha:
        raise ValueError("retirement registration")
    if q["step"]!=step or s["step"]!=successor or successor<=step:
        raise ValueError("retirement order")
    return dict(schema="x369.retired-payload.v1",registration_sha256=registration_sha,
        step=step,checkpoint_sha256=q["checkpoint_sha256"],receipt_sha256=sha(rp),
        successor_step=successor,successor_receipt_sha256=sha(sp),
        historical_payload_recoverable=False)

def validate_marker(root,reg,step,registration_sha,sha,read):
    p=policy(reg);cp,rp,mp=paths(root,step)
    if not mp.exists():return False
    if p is None or step in p["anchors"]:raise ValueError("unexpected retirement marker")
    m=read(mp.read_bytes());successor=m["successor_step"]
    if type(successor) is not int or successor not in reg["schedule"] or successor<=step:
        raise ValueError("retirement successor")
    if m!=marker(root,step,successor,registration_sha,sha,read):
        raise ValueError("retirement identity")
    return True

def planned_payload_budget(anchors,arms,max_checkpoint_bytes,reserve_bytes):
    """Conservative simultaneous payload allowance, not a disk guarantee.
    Each arm retains all anchors plus one latest nonanchor, with one
    publication temporary across serial arms. Receipt/trace bytes and
    other filesystem work must fit the reserve.
    """
    if type(anchors) is not int or anchors<1 or type(arms) is not int or arms<1:
        raise ValueError("positive anchor and arm count")
    if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes<=0 or type(reserve_bytes) is not int or reserve_bytes<0:
        raise ValueError("explicit checkpoint and reserve size")
    count=arms*(anchors+1)+1
    return dict(max_simultaneous_payloads=count,payload_allowance_bytes=count*max_checkpoint_bytes,
        total_allowance_bytes=count*max_checkpoint_bytes+reserve_bytes,
        receipt_bytes_in_reserve=True,old_payload_recovery_claimed=False)

def admit_space(root,reg):
    p=policy(reg)
    if p is None:return
    # One new checkpoint is written as a same-filesystem temp file and
    # linked into place. Reserve includes receipt/trace and unrelated IO.
    if shutil.disk_usage(root).free < p["reserve_bytes"]+p["max_checkpoint_bytes"]:
        raise ValueError("checkpoint reserve exhausted; no automatic deletion or cadence change")

def retire(root,reg,latest,sha,read,publish):
    p=policy(reg)
    if p is None:return []
    root=Path(root);lc,lr,_=paths(root,latest)
    registration_sha=sha(root/"registration.json")
    if not lc.is_file() or not lr.is_file() or read(lr.read_bytes())["checkpoint_sha256"]!=sha(lc):
        raise ValueError("retirement requires verified durable successor")
    retired=[]
    for step in reg["schedule"]:
        if step>=latest:break
        if step in p["anchors"]:continue
        cp,rp,mp=paths(root,step)
        if not rp.is_file():raise ValueError("retirement receipt missing")
        if not cp.exists():
            if not validate_marker(root,reg,step,registration_sha,sha,read):
                raise ValueError("unmarked missing payload")
            continue
        if cp.is_symlink() or sha(cp)!=read(rp.read_bytes())["checkpoint_sha256"]:
            raise ValueError("retiring payload identity")
        if mp.exists():validate_marker(root,reg,step,registration_sha,sha,read)
        else:publish(mp,marker(root,step,latest,registration_sha,sha,read))
        # Crash before unlink leaves extra valid bytes; crash after unlink
        # leaves the already durable retirement marker. Never delete receipts.
        cp.unlink()
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        retired.append(step)
    return retired
