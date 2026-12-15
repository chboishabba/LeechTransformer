"""Restricted independent Lean check of reviewed standalone task goals.

Only a small fixed tactic alphabet is accepted from model output. The
operator owns the trusted task-to-goal mapping and import environment.
No arbitrary generated source is executed. No host filesystem fallback.
"""
import argparse,json,os,re,subprocess,tempfile
from pathlib import Path
from scripts.x369_corpus_admission import digest,require,strict_json
from scripts.x369_formal_completion import canonical

TACTICS=frozenset(("rfl","ring","ring_nf","omega","norm_num","simp","decide","trivial","assumption"))
NAME="x369_checked_goal"
MARK="__X369_TACTIC__"

def build(task,candidate,policy,template):
    require(task["family"]=="lean" and task["mode"]=="proof-body","Lean proof body only")
    require(candidate["id"]==task["id"] and
            candidate["task_sha256"]==policy["task_sha256"]==digest(canonical(task)),
            "task identity")
    require(policy["schema"]=="x369.reviewed-lean-goal.v1" and
            policy["reviewed_standalone_goal"] is True and
            policy["template_sha256"]==digest(template),"reviewed goal template")
    text=template.decode("utf-8")
    require(text.count(MARK)==1 and text.endswith("  "+MARK+"\n") and
            ("theorem "+NAME+" ") in text,"trusted template shape")
    tactic=candidate["answer"].strip()
    if tactic.startswith("by "):tactic=tactic[3:].strip()
    if tactic not in TACTICS:return None
    return (text.replace(MARK,tactic)+"\n#print axioms "+NAME+"\n").encode()

def axiom_report(stdout,stderr,rc,allowed):
    if rc!=0 or stderr.strip():return dict(status="rejected_process",axioms=None)
    # Only trusted checker output; refuse extra messages or unexpected format.
    text=stdout.strip()
    if text==f"'{NAME}' does not depend on any axioms":
        axioms=[]
    else:
        m=re.fullmatch(r"'"+NAME+r"' depends on axioms: \[([^\]]*)\]",text)
        if not m:return dict(status="unrecognized_checker_output",axioms=None)
        axioms=[x.strip() for x in m.group(1).split(",") if x.strip()]
    if any(x not in allowed or x=="sorryAx" for x in axioms):
        return dict(status="rejected_axioms",axioms=axioms)
    return dict(status="restricted_goal_checked",axioms=axioms)

def tree_hash(root):
    """Hash actual mounted regular bytes and symlink targets (no symlink walk)."""
    h=__import__("hashlib").sha256()
    root=Path(root)
    require(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir(),"canonical mount")
    for path in sorted(root.rglob("*")):
        rel=str(path.relative_to(root))
        if path.is_symlink(): entry=[rel,"link",os.readlink(path)]
        elif path.is_dir():entry=[rel,"dir"]
        elif path.is_file():
            f=__import__("hashlib").sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b""):f.update(chunk)
            entry=[rel,"file",f.hexdigest(),path.stat().st_mode & 0o777]
        else:raise ValueError("unsupported mount entry")
        h.update(canonical(entry)+b"\n")
    return h.hexdigest()

def checked_mounts(environment):
    roots=[]
    for item in environment["mounts"]:
        p=Path(item["path"])
        require(p.is_absolute() and p!=Path("/") and
                not any(p==x or p.is_relative_to(x) or x.is_relative_to(p) for x in roots),
                "mount overlap/root")
        require(tree_hash(p)==item["tree_sha256"],"mount bytes changed")
        roots.append(p)
    def covered(p):return any(p.is_relative_to(x) for x in roots)
    for root in roots:
        for p in root.rglob("*"):
            if p.is_symlink():require(covered(p.resolve(strict=True)),"symlink outside mounted closure")
    compiler=Path(environment["lean"])
    require(compiler.is_absolute() and covered(compiler.resolve(strict=True))
            and digest(compiler.read_bytes())==environment["lean_sha256"],"compiler identity")
    for p in environment["lean_path"]:
        p=Path(p);require(p.is_absolute() and covered(p.resolve(strict=True)),"LEAN_PATH closure")
    return roots

def run(a):
    require(0<a.seconds<=90 and not a.output.exists(),"execution scope")
    data={}
    for k in ("prompts","completion","policy","template","environment"):
        raw=getattr(a,k).read_bytes()
        require(digest(raw)==getattr(a,k+"_sha256"),"input identity "+k)
        data[k]=raw if k=="template" else strict_json(raw)
    p,c,policy,env=(data[k] for k in ("prompts","completion","policy","environment"))
    require(p["schema"]=="x369.formal-completion-prompts.v1" and
            c["schema"]=="x369.formal-causal-completion.v1" and
            c["prompts_sha256"]==digest(canonical(p)),"prompt identity")
    matches=[t for t in p["tasks"] if t["id"]==c["candidate"]["id"]]
    require(len(matches)==1 and matches[0]["split"]==c["split"],"task selection")
    source=build(matches[0],c["candidate"],policy,data["template"])
    out=dict(schema="x369.restricted-lean-goal.v1",task_sha256=policy["task_sha256"],
        completion_sha256=a.completion_sha256,template_sha256=a.template_sha256,
        environment_sha256=a.environment_sha256,policy_sha256=a.policy_sha256,
        restricted_goal_checked=False,original_file_kernel_acceptance=False,
        original_statement_mapping="operator_reviewed",release_admitted=False)
    stdout=stderr=b""
    if source is None:out["status"]="unsupported_candidate"
    else:
        require(env["schema"]=="x369.lean-mount-closure.v1","environment schema")
        roots=checked_mounts(env)
        bwrap=a.bwrap.resolve(strict=True)
        require(digest(bwrap.read_bytes())==a.bwrap_sha256,"sandbox binary identity")
        allowed=policy["allowed_axioms"]
        require(isinstance(allowed,list) and all(isinstance(x,str) for x in allowed)
                and "sorryAx" not in allowed,"axiom policy")
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"Check.lean";f.write_bytes(source)
            cmd=[str(bwrap),"--unshare-all","--die-with-parent","--new-session",
                 "--clearenv","--proc","/proc","--dev","/dev","--tmpfs","/tmp",
                 "--dir","/work","--chdir","/work","--setenv","HOME","/tmp",
                 "--setenv","LEAN_PATH",":".join(env["lean_path"])]
            for root in roots:cmd.extend(["--ro-bind",str(root),str(root)])
            cmd.extend(["--ro-bind",str(f),"/work/Check.lean",
                        env["lean"],"-DwarningAsError=true","/work/Check.lean"])
            try:
                q=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                 timeout=a.seconds,check=False)
                stdout,stderr=q.stdout,q.stderr
                out.update(axiom_report(stdout.decode("utf-8",errors="replace"),
                                        stderr.decode("utf-8",errors="replace"),
                                        q.returncode,allowed),returncode=q.returncode)
            except subprocess.TimeoutExpired as e:
                stdout,stderr=e.stdout or b"",e.stderr or b""
                out["status"]="timeout"
        checked_mounts(env)
        out["restricted_goal_checked"]=out["status"]=="restricted_goal_checked"
        out["checker_source_sha256"]=digest(source)
        out["sandbox_sha256"]=a.bwrap_sha256
    a.output.mkdir(mode=0o700)
    for name,raw in (("stdout.log",stdout),("stderr.log",stderr),
                     ("receipt.json",canonical(out))):
        with (a.output/name).open("xb") as f:f.write(raw)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prompts","completion","policy","template","environment","bwrap","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("prompts","completion","policy","template","environment","bwrap"):
        p.add_argument("--"+k+"-sha256",required=True)
    p.add_argument("--seconds",type=int,default=90)
    print(json.dumps(run(p.parse_args())))
if __name__=="__main__":main()
