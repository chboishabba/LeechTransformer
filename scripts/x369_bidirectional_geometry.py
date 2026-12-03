"""Bidirectional functional geometry on matched causal events.

Reuse existing Stanford scaled Procrustes and shared PCA charts.
Fit on train event families only. Audit independent heldout states and
transitions, not just algebraic cycle closure on an imposed common chart.
No teacher invocation in the recipient objective.
"""
import torch
from scripts.x369_teacher_geometry import fit_charts,fit_plato_key,transport,split

def validate(bank):
    if not bank or not isinstance(bank,list):raise ValueError("event ledger")
    ids=set();families={};revisions=None
    for r in bank:
        if r["split"] not in ("train","dev","heldout") or not r["family"] or not r["event_id"] or r["event_id"] in ids:
            raise ValueError("unique causal event")
        ids.add(r["event_id"])
        if families.setdefault(r["family"],r["split"])!=r["split"]:raise ValueError("family leakage")
        rev=(r["cns_revision"],r["lila_revision"],r["port_revision"])
        if not all(rev):raise ValueError("source identity")
        if revisions is None:revisions=rev
        if revisions!=rev:raise ValueError("mixed revisions")
    return revisions

def rows(bank,split_name,device):
    subset=[r for r in bank if r["split"]==split_name]
    if len(subset)<2:raise ValueError("nonempty matched split")
    names=("cns","lila","cns_next","lila_next","action","consumer")
    out={k:torch.tensor([r[k] for r in subset],dtype=torch.float64,device=device) for k in names}
    if any(v.ndim!=2 or not v.shape[1] or not torch.isfinite(v).all() for v in out.values()):
        raise ValueError("finite typed event coordinates")
    if out["cns"].shape!=out["cns_next"].shape or out["lila"].shape!=out["lila_next"].shape:
        raise ValueError("state transition chart")
    return out

def normalized_error(x,y):
    return float((x-y).norm()/y.norm().clamp_min(1e-12))

def centered_gram_alignment(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    # Feature cross-product identity avoids an event-square Gram.
    den=(x.T@x).norm()*(y.T@y).norm()
    if not bool(den>0):raise ValueError("collapsed state geometry")
    return float((x.T@y).square().sum()/den)

def fit_predictor(x,a,y,ridge):
    d=torch.cat((x,a,torch.ones_like(x[:,:1])),1)
    eye=torch.eye(d.shape[1],dtype=d.dtype,device=d.device)
    return torch.linalg.solve(d.T@d+ridge*eye,d.T@y)

def predict(w,x,a):
    return torch.cat((x,a,torch.ones_like(x[:,:1])),1)@w

@torch.no_grad()
def audit(bank,rank,*,device="cuda",evaluate="dev",ridge=1e-4):
    rev=validate(bank)
    if evaluate not in ("dev","heldout") or not 0<ridge<float("inf"):raise ValueError("frozen evaluation policy")
    tr=rows(bank,"train",device);ev=rows(bank,evaluate,device)
    c,l=fit_charts(tr["cns"],tr["lila"],rank)
    cl=fit_plato_key(tr["cns"],tr["lila"])
    lc=fit_plato_key(tr["lila"],tr["cns"])
    # Negative control uses the exact same donor marginals with a cyclic
    # mismatch of causal anchors, not a different dimensionality or fit.
    null=fit_plato_key(tr["cns"].roll(1,0),tr["lila"])
    reverse_null=fit_plato_key(tr["lila"].roll(1,0),tr["cns"])
    result=dict(rank=rank,split=evaluate,revisions=rev,train=len(tr["cns"]),evaluation=len(ev["cns"]),
        cns_to_lila=normalized_error(cl(ev["cns"]),ev["lila"]),
        lila_to_cns=normalized_error(lc(ev["lila"]),ev["cns"]),
        forward_null=normalized_error(null(ev["cns"]),ev["lila"]),
        reverse_null=normalized_error(reverse_null(ev["lila"]),ev["cns"]),
        cns_independent_roundtrip=normalized_error(lc(cl(ev["cns"])),ev["cns"]),
        lila_independent_roundtrip=normalized_error(cl(lc(ev["lila"])),ev["lila"]),
        centered_gram_alignment=centered_gram_alignment(ev["cns"],ev["lila"]))
    for name,chart in (("cns",c),("lila",l)):
        z,res=split(chart,ev[name]);result[name+"_residual"]=normalized_error(res,ev[name]-chart.mean)
    # Independently fitted local transition/readout probes in the common
    # chart, with identical action features. A probe is not the native
    # network; this tests transferable dynamics, not execution identity.
    zc,zl=c.encode(tr["cns"]),l.encode(tr["lila"])
    ec,el=c.encode(ev["cns"]),l.encode(ev["lila"])
    nc,nl=c.encode(ev["cns_next"]),l.encode(ev["lila_next"])
    wc=fit_predictor(zc,tr["action"],c.encode(tr["cns_next"]),ridge)
    wl=fit_predictor(zl,tr["action"],l.encode(tr["lila_next"]),ridge)
    rc=fit_predictor(zc,tr["action"],tr["consumer"],ridge)
    rl=fit_predictor(zl,tr["action"],tr["consumer"],ridge)
    a=ev["action"];y=ev["consumer"]
    result.update(cns_transition_native_probe=normalized_error(predict(wc,ec,a),nc),
        lila_transition_native_probe=normalized_error(predict(wl,el,a),nl),
        cns_to_lila_transition_probe=normalized_error(predict(wl,ec,a),nl),
        lila_to_cns_transition_probe=normalized_error(predict(wc,el,a),nc),
        cns_to_lila_consumer_probe=normalized_error(predict(rl,ec,a),y),
        lila_to_cns_consumer_probe=normalized_error(predict(rc,el,a),y),
        cns_consumer_probe=normalized_error(predict(rc,ec,a),y),
        lila_consumer_probe=normalized_error(predict(rl,el,a),y),
        consumer_mean_control=normalized_error(tr["consumer"].mean(0).expand_as(y),y),
        functional_native_intervention=False,universal_invariant=False)
    return result
