"""Compile and validate every tracked LILA compute shader before GPU work.

Same glslc invocation as DASHICORE compile_shader, with independent
spirv-val, bounded child deadlines, and no mutations to the shader tree.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def validate(*,binary_dir=None):
    if binary_dir is not None:
        binary_dir=Path(binary_dir);binary_dir.mkdir(mode=0o700,exist_ok=False)
    tracked=subprocess.check_output(["git","-C",str(ROOT),"ls-files","-z","--","spv/comp/*.comp"],timeout=10).decode().split("\x00")
    paths=sorted(ROOT/n for n in tracked if n and Path(n).parent==Path("spv/comp"))
    if not paths:raise ValueError("missing LILA shader sources")
    versions={tool:subprocess.check_output([tool,"--version"],text=True,timeout=10).strip()
        for tool in ("glslc","spirv-val")}
    rows=[]
    with tempfile.TemporaryDirectory(prefix="x369-shader-admission-") as tmp:
        for path in paths:
            out=Path(tmp)/(path.stem+".spv")
            raw=path.read_bytes()
            subprocess.run(["glslc",str(path),"-o",str(out)],check=True,timeout=30)
            subprocess.run(["spirv-val",str(out)],check=True,timeout=30)
            if path.read_bytes()!=raw:raise ValueError("shader source changed during admission")
            code=out.read_bytes();digest=hashlib.sha256(code).hexdigest()
            if binary_dir is not None:
                if b"#include" in raw or b"GL_GOOGLE_include_directive" in raw:raise ValueError("self-contained shader required")
                target=binary_dir/(digest+".spv")
                if target.exists():
                    if target.read_bytes()!=code:raise ValueError("shader digest collision")
                else:
                    import os
                    with target.open("xb") as f:f.write(code);f.flush();os.fsync(f.fileno())
            rows.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),spv_sha256=digest))
    return dict(schema="x369.shader-admission.v1",passed=True,tools=versions,shaders=rows,
        gpu_executed=False)
if __name__=="__main__":print(json.dumps(validate(),allow_nan=False))
