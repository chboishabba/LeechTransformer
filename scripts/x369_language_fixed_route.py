"""Local fixed-route versus rerouting on actual independent-history MoE.

Reuse execute_selected; the baseline path is returned unchanged. For a
fixed activation/history, each selected update is expert-local, while
the aggregate depends on its weight. No claim of arbitrary-word closure.
"""
import torch
from models.trialectic_wave_prior import rotate3
from scripts.audit_x369_frozen_history_intervention import matched_nuisance,norm_audit

@torch.no_grad()
def selected(m,x,h,ids,w):
    idx=ids.unsqueeze(-1).expand(-1,-1,h.shape[-1])
    y,u,s=m.execute_selected(x,ids,h.gather(1,idx),w,train_sign=False)
    return y,h.scatter(1,idx,u),ids,s,w

def maxerr(a,b):
    return float((a.double()-b.double()).abs().max())

@torch.no_grad()
def compare(m,x,h,baseline,seed):
    y,H,ids,sign,w=baseline
    fixed=selected(m,x,h,ids,w)
    if not all(torch.equal(a,b) for a,b in zip(baseline,fixed)):
        raise ValueError("selected-only baseline does not reopen native step")
    geo=rotate3(h);null=matched_nuisance(h,geo,seed)
    result={"baseline_reopened":True,"matching":norm_audit(h,geo,null)}
    for key,z in (("geometry",geo),("nuisance",null)):
        a=selected(m,x,z,ids,w)
        b=m.step(x,z,train_sign=False)
        # Same edited input: history equality on common selected experts,
        # and untouched original edited histories outside each route.
        masks=[]
        for out in (a,b):
            mask=torch.zeros(h.shape[:2],dtype=torch.bool,device=h.device)
            mask.scatter_(1,out[2],True);masks.append(mask)
            if not torch.equal(out[1][~mask],z[~mask]):
                raise ValueError("inactive history changed")
        common=masks[0]&masks[1]
        # Different batch grouping of experts can introduce FP differences.
        common_error=maxerr(a[1][common],b[1][common]) if bool(common.any()) else 0.
        change=masks[0]^masks[1]
        patch=torch.zeros_like(z)
        patch[masks[1]&~masks[0]]=b[1][masks[1]&~masks[0]]-z[masks[1]&~masks[0]]
        patch[masks[0]&~masks[1]]=z[masks[0]&~masks[1]]-a[1][masks[0]&~masks[1]]
        result[key]=dict(rows=len(x),route_changes=int((ids!=b[2]).any(-1).sum()),
            changed_memberships=int(change.sum()),fixed_output_change=maxerr(a[0],y),
            rerouting_output_change=maxerr(b[0],a[0]),total_output_change=maxerr(b[0],y),
            fixed_history_change=maxerr(a[1],H),rerouting_history_change=maxerr(b[1],a[1]),
            common_selected_update_error=common_error,
            symmetric_difference_patch_error=maxerr(b[1]-a[1],patch),
            output_decomposition_rounding=maxerr((b[0]-a[0])+(a[0]-y),b[0]-y),
            inactive_histories_retained=True)
    return result

@torch.no_grad()
def observe(model,rows,layer,seed,device):
    m=model.blocks[layer].moe
    original=m.step;results=[]
    def capture(x,h,train_sign=False):
        if train_sign:raise ValueError("frozen audit only")
        base=original(x,h,train_sign=False)
        # compare invokes step for the counterfactual; restore the owner
        # temporarily to avoid recursion or adding fictitious observations.
        m.step=original
        try:results.append(compare(m,x,h,base,seed+len(results)))
        finally:m.step=capture
        return base
    try:
        m.step=capture
        for row in rows:
            ids=torch.as_tensor(row.copy(),device=device,dtype=torch.long)[None]
            model(ids,student_only=True)
    finally:m.step=original
    if not results:raise ValueError("no actual history steps")
    return results
