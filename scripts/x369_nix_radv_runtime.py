"""Nix-only Vulkan runtime identity; no Vulkan calls or recovery authority."""
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

STORE=re.compile(r"/nix/store/[0-9a-z]{32}-[^/]+")
SHARED=re.compile(r"\.so(?:[.-]|$)")
OVERRIDES=("LD_LIBRARY_PATH","LD_PRELOAD","LD_AUDIT","NIX_LD","NIX_LD_LIBRARY_PATH",
           "PYTHONHOME","VK_ADD_DRIVER_FILES","VK_LOADER_DRIVERS_SELECT","VK_LOADER_DRIVERS_DISABLE",
           "VK_INSTANCE_LAYERS","VK_LAYER_PATH","VK_ADD_LAYER_PATH","RADV_QUEUE_DISABLE")

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def store_member(path,roots):
    p=Path(path)
    return p.is_absolute() and any(p.is_relative_to(Path(root)) for root in roots)

def exact_file(path,roots):
    p=Path(path)
    require(p.is_file() and p.resolve(strict=True)==p and store_member(p,roots),
            "runtime file outside exact Nix closure: "+str(p))
    return p

def read_runtime(env,icd,driver):
    """Validate the built immutable manifest before opening a Vulkan device."""
    raw=env.get("GFX803_RADV_RUNTIME")
    require(bool(raw),"use the gfx803-radv-python Nix closure wrapper")
    manifest=Path(raw).resolve(strict=True)
    require(str(manifest)==raw and manifest.name=="runtime.json" and
            manifest.parent.name=="gfx803" and manifest.parent.parent.name=="share" and
            STORE.fullmatch(str(manifest.parent.parent.parent)) is not None,
            "runtime manifest must be the immutable Nix bundle")
    require(not any(env.get(k) for k in OVERRIDES),"host/ROCm loader override present")
    require(env.get("VK_LOADER_LAYERS_DISABLE")=="~all~" and env.get("PYTHONNOUSERSITE") in ("1","true"),
            "explicit isolated layer and Python policy required")
    doc=json.loads(manifest.read_text())
    require(doc.get("schema")=="gfx803.radv-nix-closure.v1" and
            doc.get("gpu_executed") is False and doc.get("physical_retirement_certified") is False,
            "Nix userspace build identity only")
    roots=doc["store_paths"]
    require(isinstance(roots,list) and roots==sorted(set(roots)) and roots and
            all(isinstance(p,str) and STORE.fullmatch(p) and Path(p).is_dir() or
                isinstance(p,str) and STORE.fullmatch(p) and Path(p).is_file() for p in roots),
            "malformed or missing store closure")
    require(str(icd)==doc["icd"]==str(manifest.parent/"radeon_icd.json")
            and sha(icd)==doc["icd_sha256"],"Nix ICD mismatch")
    require(env.get("VK_DRIVER_FILES")==str(icd) and env.get("VK_ICD_FILENAMES")==str(icd),
            "both loader variables must select the sole Nix ICD")
    d=exact_file(doc["driver"],roots);loader=exact_file(doc["loader"],roots)
    require(d==driver and sha(d)==doc["driver_sha256"] and
            loader.name.startswith("libvulkan.so") and sha(loader)==doc["loader_sha256"],
            "RADV or loader bytes mismatch")
    deps=doc["linked_dependencies"]
    require(isinstance(deps,list) and deps==sorted(set(deps)) and deps,"empty ELF dependency audit")
    for path in deps:exact_file(path,roots)
    require(store_member(Path(sys.executable).resolve(strict=True),roots),"Python outside Nix closure")
    for name in ("numpy","vulkan"):
        spec=importlib.util.find_spec(name)
        require(spec is not None and spec.origin is not None and
                store_member(Path(spec.origin).resolve(strict=True),roots),
                name+" outside Nix closure")
    for tool in ("glslc","spirv-val"):
        path=shutil.which(tool)
        require(path is not None and store_member(Path(path).resolve(strict=True),roots),
                tool+" outside Nix closure")
    return dict(manifest=str(manifest),manifest_sha256=sha(manifest),document=doc)

def mapping_policy(paths,doc,*,driver_required):
    """Evaluate actual resolved shared-object paths; no physical claims."""
    paths={str(p) for p in paths}
    roots=doc["store_paths"]
    require(all(store_member(p,roots) for p in paths),"mapped shared object outside Nix closure")
    drivers={p for p in paths if Path(p).name.startswith("libvulkan_radeon.so")}
    loaders={p for p in paths if Path(p).name.startswith("libvulkan.so")}
    llvm={p for p in paths if Path(p).name.startswith("libLLVM")}
    expected_llvm={p for p in doc["linked_dependencies"] if Path(p).name.startswith("libLLVM")}
    require(loaders=={doc["loader"]},"mapped Vulkan loader mismatch")
    require(drivers=={doc["driver"]} if driver_required else drivers<={doc["driver"]},
            "mapped RADV mismatch")
    require(llvm==expected_llvm if driver_required else llvm<=expected_llvm,
            "mapped LLVM does not match the RADV dependency audit")
    return dict(loader=doc["loader"],llvm=sorted(llvm),shared_objects=sorted(paths),
                driver_loaded=bool(drivers))

def loaded_identity(runtime,*,driver_required):
    q=runtime["nix_closure"];path=Path(q["manifest"])
    require(sha(path)==q["manifest_sha256"] and json.loads(path.read_text())==q["document"],
            "Nix manifest changed after plan")
    mapped=set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields=line.split(None,5)
        if len(fields)!=6 or not fields[5].startswith("/"):continue
        name=fields[5]
        if not SHARED.search(Path(name.removesuffix(" (deleted)")).name):continue
        require(not name.endswith(" (deleted)"),"deleted shared library mapping")
        mapped.add(str(Path(name).resolve(strict=True)))
    return mapping_policy(mapped,q["document"],driver_required=driver_required)
