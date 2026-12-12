"""Passive text-mode admission for the sole gfx803 display GPU.

No device opens or service mutation. Observations cannot prove exclusive
hardware ownership: inaccessible processes, kernel clients and new opens
between samples remain possible. Refuse known desktop/session/client activity.
"""
import os,re,stat,subprocess,time
from pathlib import Path

DESKTOP=re.compile(r"^(?:plasmashell|kwin(?:_wayland|_x11)?|Xorg|Xwayland|sddm(?:-helper|-greeter)?|gnome-shell|weston|sway|Hyprland|gamescope)$",re.I)

def query(*args):
    return subprocess.run(args,capture_output=True,text=True,check=True,timeout=5).stdout.strip()

def snapshot(device,proc=Path("/proc"),sys=Path("/sys"),dev=Path("/dev")):
    state=query("systemctl","show","display-manager.service","--property=ActiveState","--value")
    if state!="inactive":
        raise ValueError("stop display-manager.service from a VT/SSH session; state="+state)
    sessions=[]
    for line in query("loginctl","list-sessions","--no-legend","--no-pager").splitlines():
        sid=line.split()[0]
        kind=query("loginctl","show-session",sid,"--property=Type","--value")
        if not kind:raise ValueError("unknown logind session type: "+sid)
        sessions.append(dict(id=sid,type=kind))
        if kind in ("x11","wayland","mir"):
            raise ValueError("graphical session remains: "+sid+" "+kind)
    nodes=[]
    for p in (sys/"bus/pci/devices"/device/"drm").iterdir():
        if re.fullmatch(r"(?:card|renderD)\d+",p.name):
            node=dev/"dri"/p.name
            mode=node.stat()
            if not stat.S_ISCHR(mode.st_mode):raise ValueError("not DRM character device: "+str(node))
            nodes.append((str(node),mode.st_rdev))
    if not nodes:raise ValueError("selected GPU DRM nodes unavailable")
    kfd=(dev/"kfd").stat()
    if not stat.S_ISCHR(kfd.st_mode):raise ValueError("not KFD character device")
    nodes.append((str(dev/"kfd"),kfd.st_rdev))
    numbers={n for _,n in nodes};clients=[];unreadable=0;desktop=[]
    for pid in proc.iterdir():
        if not pid.name.isdecimal():continue
        try:
            name=(pid/"comm").read_text().strip()
            if DESKTOP.fullmatch(name):desktop.append(dict(pid=int(pid.name),comm=name))
            for fd in (pid/"fd").iterdir():
                try:
                    f=fd.stat()
                except (FileNotFoundError,ProcessLookupError):continue
                except PermissionError:
                    unreadable+=1;continue
                if stat.S_ISCHR(f.st_mode) and f.st_rdev in numbers:
                    clients.append(dict(pid=int(pid.name),comm=name,fd=fd.name))
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:unreadable+=1
    return dict(device=device,display_manager=state,sessions=sessions,desktop=desktop,
        visible_gpu_clients=clients,unreadable_proc_entries=unreadable,
        device_nodes=[n for n,_ in nodes],monotonic_ns=time.monotonic_ns(),
        scope="passive visible clients and logind; not exclusive ownership or physical retirement")

def admit(device):
    q=snapshot(device)
    if q["desktop"] or q["visible_gpu_clients"]:
        raise ValueError("GPU still shared: "+repr(q))
    return q

if __name__=="__main__":
    import json
    from scripts.x369_device_lease import identity
    print(json.dumps(admit(identity()),allow_nan=False))
