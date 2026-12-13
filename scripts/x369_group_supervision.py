"""Qualification-only bounded process-group supervision for isolated owners.

Existing lease admission, passive observer, journal interval and independent
fault latch remain authoritative. Only controlled descendants that inherit
the private supervisor guard and stay in this session may own a GPU.
"""
import os
import signal
import subprocess
import sys
import time
import uuid
from scripts.x369_device_lease import (begin_supervision,end_supervision,
    require_cleanup,write_atomic)

def require(ok,msg):
    if not ok:raise ValueError(msg)

def group_alive(pgid):
    require(type(pgid) is int and pgid>1 and pgid!=os.getpgrp(),"distinct owned child process group")
    try:os.killpg(pgid,0)
    except ProcessLookupError:return False
    except PermissionError:return True
    return True

def group_identity(expected,guard_fd):
    """Called in both real owners before runtime initialization."""
    require(type(expected) is int and expected>1 and os.getpgrp()==os.getsid(0)==expected,
            "both owners must remain in the supervised session")
    require(type(guard_fd) is int and guard_fd>=0,"inherited supervisor guard")
    os.fstat(guard_fd)
    return dict(pid=os.getpid(),pgid=os.getpgrp(),sid=os.getsid(0))

def spawn_group(token,cmd,*,cwd):
    fd=token.guard.fileno()
    env=dict(os.environ,X369_GROUP_SUPERVISOR_FD=str(fd))
    return subprocess.Popen(cmd,cwd=cwd,env=env,pass_fds=(fd,),start_new_session=True)

def latch(token,p,reason,deadline):
    lease=token.lease
    write_atomic(lease.root/("supervisor-fault-"+uuid.uuid4().hex+".json"),
        dict(schema="x369.supervisor-fault.v1",device=lease.device,boot_id=lease.boot_id,
             pid=p.pid,pgid=p.pid,previous_attempt_id=token[0],kernel_cursor=token[1],
             reason=reason,deadline_exceeded=deadline,exit_at_latch=p.poll(),
             realtime_ns=time.time_ns(),physical_retirement_certified=False))

def retire_group(p,token,*,primary=None,grace=2.0):
    # A returned leader is insufficient: a resident descendant can still
    # own the device and inherit the supervisor lock. Latch before signalling.
    live=group_alive(p.pid)
    abnormal=primary is not None or p.poll() is None or live
    if abnormal:
        latch(token,p,"isolated_process_group_termination_required",
              isinstance(primary,subprocess.TimeoutExpired))
        deadline=time.monotonic()+grace
        if live:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        if p.poll() is None:p.wait(timeout=max(0.,deadline-time.monotonic()))
        while group_alive(p.pid):
            if time.monotonic()>=deadline:
                raise subprocess.TimeoutExpired("isolated process group retirement",grace)
            time.sleep(.02)
    require(p.poll() is not None and not group_alive(p.pid),"whole group returned")
    token.group_observation=dict(pgid=p.pid,leader_reaped=True,group_absent=True,
        abnormal=abnormal,physical_retirement_certified=False,
        scope="controlled nonescaping process group; not physical retirement")

def group_wait_limit(cmd,*,cwd,timeout):
    if 0<timeout<=90:return timeout
    # The only longer wait is the separately sealed, explicitly selected
    # five-minute qualification. All fence and observer guards remain.
    from pathlib import Path
    from scripts.x369_persistent_transition import phase_order
    from scripts.x369_queue_transition import read,sha,STABILITY_BY_PLAN
    require(timeout in (420,780,2100) and len(cmd)==7 and cmd[:3]==[sys.executable,"-m","scripts.x369_persistent_owner"]
            and cmd[3]=="--root" and cmd[5:]==["--phase","uninterrupted"],
            "only fixed five-minute resident group may use extended wait")
    root=Path(cmd[4]).resolve(strict=True)
    plan=read(root/"plan.json");spec=read(root/"uninterrupted.json")
    profile=STABILITY_BY_PLAN.get(plan["schema"])
    require(profile is not None and profile["wait"]==timeout and phase_order(plan)==("spv_model","spv_local","uninterrupted")
            and plan["steps"]==[8,profile["end"]] and spec["steps"]==profile["end"] and spec["chunk_steps"]==profile["updates"]
            and spec["queue_transition"]["schema"]==profile["transition"]
            and plan["specs"]["uninterrupted"]==sha(root/"uninterrupted.json")
            and os.environ.get("X369_TRANSITION_PLAN_SHA")==sha(root/"plan.json"),
            "exact registered extended profile")
    return timeout

def supervised_group_run(cmd,*,cwd,timeout):
    timeout=group_wait_limit(cmd,cwd=cwd,timeout=timeout)
    with begin_supervision(observer_timeout=max(90,timeout)) as token:
        p=spawn_group(token,cmd,cwd=cwd)
        try:
            rc=p.wait(timeout=timeout)
            if rc:raise subprocess.CalledProcessError(rc,cmd)
            require(not group_alive(p.pid),"resident descendant remains after leader exit")
        finally:
            primary=sys.exc_info()[1];errors=[]
            try:retire_group(p,token,primary=primary)
            except BaseException as exc:
                errors.append(exc);token.cleanup_failed=True
            # Never publish a positive observed exit while a descendant may
            # survive. The independent latch survives lock loss or a hang.
            if getattr(token,"group_observation",None) is not None:
                try:end_supervision(p.pid,p.returncode,token)
                except BaseException as exc:errors.append(exc)
            require_cleanup(errors,primary)
