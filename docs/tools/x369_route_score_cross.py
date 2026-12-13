"""Read-only score witness for the actual PR9 literal/factored transposition.
No Vulkan work. Keep the full source model and tensor witnesses local.
"""
import numpy as np

LAYER=2
ROW=21
SITE=54
CORPUS_ROW=2288

def score_row(scores,ids,weights):
    s=np.asarray(scores);i=np.asarray(ids);w=np.asarray(weights)
    if s.ndim!=1 or s.dtype!=np.float32 or i.ndim!=1 or i.dtype.kind not in "iu" or w.shape!=i.shape:
        raise ValueError("actual FP32 score and selected-port vector")
    if len(i)!=2 or len(set(i.tolist()))!=2 or np.any(i<0) or np.any(i>=len(s)) or not np.isfinite(s).all() or not np.isfinite(w).all():
        raise ValueError("finite complete selected score row")
    if np.any(s[i[:-1]]<s[i[1:]]):raise ValueError("actual descending selection")
    outside=np.setdiff1d(np.arange(len(s)),i)
    return dict(scores=s.tolist(),fp32_bits=[f"{int(v):08x}" for v in s.view(np.uint32)],
        ids=i.tolist(),weights=w.tolist(),gap_0_minus_3=float(np.float64(s[0])-np.float64(s[3])),
        internal_gap=float(np.float64(s[i[0]])-np.float64(s[i[1]])),
        cutoff_gap=None if not outside.size else float(np.float64(s[i[-1]])-np.float64(s[outside].max())),
        exact_0_3_tie=bool(s[0]==s[3]))

def classify_matrix(matrix):
    if set(matrix)!={"literal_state","factored_state"} or any(set(v)!={"literal_features","prepared_features"} for v in matrix.values()):
        raise ValueError("complete 2x2 crossed score observations")
    a,b=(matrix["literal_state"][k] for k in ("literal_features","prepared_features"))
    c,d=(matrix["factored_state"][k] for k in ("literal_features","prepared_features"))
    def same(x,y):return x["ids"]==y["ids"]
    return dict(feature_switch_literal_state=not same(a,b),feature_switch_factored_state=not same(c,d),
        state_switch_literal_features=not same(a,c),state_switch_prepared_features=not same(b,d),
        literal_vs_factored_order_changes=not same(a,d),
        any_exact_tie=any(x["exact_0_3_tie"] for row in matrix.values() for x in row.values()),
        all_selected_sets_equal=len({tuple(sorted(x["ids"])) for row in matrix.values() for x in row.values()})==1)

def capture(m,problem):
    """Use the actual original selection method, not a duplicate formula.
    Instrument only the selected layer/site and only the selector call.
    The original topk/sort receives the original tensor and arguments.
    """
    import torch
    from unittest.mock import patch
    from scripts.x369_isolated_forward import source_reference,array
    from models.trialectic_wave_prior import rotate3,trialectic_router_invariants
    moe=m.blocks[LAYER].moe
    if moe._fixed_executor!="factored_bmm" or moe.route_geometry!="c2_c3_residual" or moe.hyperfabric_residual is not None or getattr(moe,"route_probe_action",None) is not None:
        raise ValueError("actual registered factored C3 owner")
    if moe.router_selection not in ("topk","sort"):raise ValueError("explicit original selector")
    selector=moe.select_source_experts
    if "select_source_experts" in moe.__dict__:raise ValueError("unexpected patched source selector")
    method="topk" if moe.router_selection=="topk" else "sort"
    native=getattr(torch,method)
    states={};tokens={};counts={}
    def observe_call(x,h):
        captured=[]
        def instrument(inp,*args,**kw):
            result=native(inp,*args,**kw)
            if inp.ndim==2 and inp.shape==(x.shape[0],moe.num_experts):
                captured.append(inp.detach().clone())
            return result
        with patch.object(torch,method,instrument):
            ids,w=selector(x,h)
        if len(captured)!=1:raise ValueError("exactly one original score selector")
        return captured[0],ids.detach().clone(),w.detach().clone()
    def begin(owner,args):
        mode=owner._fixed_executor
        if mode in tokens:raise ValueError("duplicate observed layer forward")
        tokens[mode]=args[0];counts[mode]=0
    def select(x,h):
        mode=moe._fixed_executor;t=counts[mode];counts[mode]+=1
        if t!=SITE:return selector(x,h)
        prepared=getattr(moe,"_fixed_route_site",None)
        if mode=="source" and prepared is not None:raise ValueError("literal path unexpectedly prepared")
        if mode=="factored_bmm" and (prepared is None or prepared[0] is not x):
            raise ValueError("actual prepared source feature ownership")
        # Retain original shapes/strides, not row-sized re-evaluation.
        scores,ids,w=observe_call(x,h)
        states[mode]=dict(x=x,h=h,prepared=prepared,scores=scores,ids=ids,weights=w)
        return ids,w
    hook=moe.register_forward_pre_hook(begin)
    moe.select_source_experts=select
    try:ref=source_reference(m,problem)
    finally:
        del moe.select_source_experts;hook.remove()
    if set(states)!={"source","factored_bmm"} or any(n!=problem[0].shape[1] for n in counts.values()):
        raise ValueError("complete actual recurrent site capture")
    matrix={};replayed={}
    def row(q):return score_row(*(array(v)[ROW] for v in q))
    for mode,label in (("source","literal_state"),("factored_bmm","factored_state")):
        st=states[mode];x,h=st["x"],st["h"]
        # Actual cached feature construction over the complete token chart,
        # not one-row GEMM or CPU substitute. Reuse actual fixed cache.
        if st["prepared"] is None:
            all_x=tokens[mode];phase=rotate3(all_x)
            prepared=(x,all_x.abs()[:,SITE],phase[:,SITE],trialectic_router_invariants(phase)[:,SITE])
        else:prepared=st["prepared"]
        if hasattr(moe,"_fixed_route_site"):raise ValueError("stale prepared feature")
        try:
            literal=observe_call(x,h)
            moe._fixed_route_site=prepared
            fixed=observe_call(x,h)
        finally:
            if hasattr(moe,"_fixed_route_site"):del moe._fixed_route_site
        matrix[label]=dict(literal_features=row(literal),prepared_features=row(fixed))
        actual=(st["scores"],st["ids"],st["weights"])
        repeat=literal if mode=="source" else fixed
        replayed[label]=dict(actual=row(actual),same_full_batch=all(
            array(a).tobytes()==array(b).tobytes() for a,b in zip(actual,repeat)))
    a,b=states["source"],states["factored_bmm"]
    drift={}
    for k in ("x","h"):
        u,v=array(a[k]),array(b[k])
        drift[k]=dict(max_abs=float(np.max(np.abs(u.astype(np.float64)-v.astype(np.float64)))),
            differing_words=int(np.count_nonzero(u.view(np.uint32)!=v.view(np.uint32))),
            shape=list(u.shape))
    torch.cuda.synchronize(problem[0].device)
    return ref,dict(matrix=matrix,replayed=replayed,classification=classify_matrix(matrix),
        state_drift=drift,selector=method,layer=LAYER,batch_row=ROW,time=SITE,corpus_row=CORPUS_ROW)
