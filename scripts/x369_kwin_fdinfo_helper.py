#!/usr/bin/python3 -I
"""Restricted sudo reader: only the invoking user's system KWin gfx counters."""
import json
import os
from pathlib import Path
import re
import stat
import sys
import select
import time

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def identity(p, uid, generation, executable):
    require((p/"comm").read_text().strip()=="kwin_wayland","not KWin")
    uids=next(x for x in (p/"status").read_text().splitlines() if x.startswith("Uid:")).split()[1:]
    require(uids==[str(uid)]*4,"KWin UID mismatch")
    require((p/"stat").read_text().rsplit(")",1)[1].split()[19]==generation,"KWin generation changed")
    require((p/"exe").resolve(strict=True)==executable,"KWin executable mismatch")

def collect(proc,pid,uid,generation,device,executable):
    require(re.fullmatch(r"[1-9][0-9]*",pid) and re.fullmatch(r"[0-9]+",generation)
        and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",device)
        and type(uid) is int and uid>0,"invalid process/device identity")
    p=proc/pid
    identity(p,uid,generation,executable)
    counters={}
    for fd in (p/"fdinfo").iterdir():
        if not re.fullmatch(r"[0-9]+",fd.name):continue
        try:
            fields=dict((k.strip(),v.strip()) for line in fd.read_text().splitlines()
                        if ":" in line for k,v in [line.split(":",1)])
        except FileNotFoundError:continue
        if fields.get("drm-driver")!="amdgpu" or fields.get("drm-pdev")!=device:continue
        k=fields.get("drm-client-id","")
        m=re.fullmatch(r"([0-9]+) ns",fields.get("drm-engine-gfx",""))
        if re.fullmatch(r"[0-9]+",k) and m:
            counters[k]=max(counters.get(k,0),int(m.group(1)))
    identity(p,uid,generation,executable)
    return dict(schema="x369.kwin-counter-read.v1",pid=pid,uid=uid,
                generation=generation,device=device,counters=counters)

def serve(collect_one,source,sink,*,seconds=3600):
    """Fixed identity, read-only bounded pipe protocol; EOF retires owner."""
    deadline=time.monotonic()+seconds
    while True:
        left=deadline-time.monotonic()
        if left<=0 or not select.select([source],[],[],left)[0]:return
        # One byte at a time, no arbitrary paths, commands or changing PID.
        op=os.read(source.fileno(),1)
        if not op:return
        require(op==b"r","invalid counter session operation")
        sink.write((json.dumps(collect_one(),allow_nan=False)+"\n").encode("ascii"))
        sink.flush()

def main():
    require(os.geteuid()==0 and (len(sys.argv)==4 or
        len(sys.argv)==5 and sys.argv[4]=="--session"),"sudo helper PID GENERATION BDF [--session]")
    uid=os.environ.get("SUDO_UID","")
    require(re.fullmatch(r"[1-9][0-9]*",uid),"invoking sudo UID required")
    exe=Path("/usr/bin/kwin_wayland").resolve(strict=True)
    s=exe.stat()
    require(s.st_uid==0 and stat.S_ISREG(s.st_mode) and not s.st_mode&0o022,
            "trusted system KWin executable required")
    read=lambda:collect(Path("/proc"),sys.argv[1],int(uid),sys.argv[2],sys.argv[3],exe)
    if len(sys.argv)==5:serve(read,sys.stdin.buffer,sys.stdout.buffer)
    else:print(json.dumps(read(),allow_nan=False))

if __name__=="__main__":main()
