"""Finite paired closed-loop replay of initialized compact learners.
Same pinned LILA backbone and bridges, two reduced operators. No training,
original graph, exact GPU claim or global transformer Lipschitz claim.
Stop at the first unproved action rather than silently compare different
environment branches. Observe both actual reciprocal drives independently.
"""
import math
import torch
from models.x369_connectome_directional_cut import geometry,full_at,box_step
from scripts.x369_egocentric_maze import Arena,ACTIONS

@torch.no_grad()
def paired_replay(net,full,chart,maze,*,max_steps,readback_limit,carry=True):
    if (not net.compact or net.training or type(max_steps)is not int or max_steps<1
            or not math.isfinite(readback_limit) or readback_limit<0):
        raise ValueError("fixed initialized compact evaluation")
    hot=net.core
    if full.n!=hot.n or full.alpha!=hot.alpha:
        raise ValueError("same recurrent chart")
    g=geometry(chart)
    z=hot.reset();x=full.reset();e=z.double().abs()
    arena=Arena(maze);records=[]
    try:
        for t in range(max_steps):
            obs=arena.observe()
            if not carry:z=hot.reset();x=full.reset();e.zero_()
            net.core=hot;zn,hy,_,u=net.observe_with_drive(obs,z)
            net.core=full;xn,fy,_,v=net.observe_with_drive(obs,x)
            net.core=hot
            # A posteriori input difference includes actual routing and
            # nonlinear LILA feedback on BOTH evaluated states. It is
            # not a bound for unvisited states or a cheap online oracle.
            du=(u.double()-v.double()).abs()
            e=box_step(g,z.double(),u.double(),e,zn.double(),hot.alpha,du)
            # Charge the native full comparator's actual per-step defect
            # against the stored real chart independently of hot defect.
            ideal,_,_=full_at(g,x.double(),v.double(),full.alpha)
            e=e+(ideal-xn.double()).abs()
            w=int(hy.argmax());j=int(fy.argmax());contrast=g["R"][w]-g["R"]
            full_read_defect=(fy.double()-(g["R"]@xn.double()).flatten()).abs()
            gap=(contrast@zn.double()).flatten()
            radius=(contrast.abs()@e).flatten()+full_read_defect[w]+full_read_defect
            mask=torch.arange(hy.numel(),device=hy.device)!=w
            hot_h=hot.read_state(zn).T.double();full_h=full.read_state(xn).T.double()
            read=(g["H"].abs()@e+(g["H"]@zn.double()-hot_h).abs()
                  +(g["H"]@xn.double()-full_h).abs()).max()
            observed=(xn.double()-zn.double()).abs()
            finite=all(bool(torch.isfinite(a).all()) for a in (e,gap,radius,read,observed,du))
            # FP64 evaluation is diagnostic; explicitly refuse if the
            # observed comparison contradicts even the estimated box.
            within=finite and bool((observed<=e+1e-12).all())
            paid=within and w==j and bool((gap[mask]>radius[mask]).all()) and float(read)<=readback_limit
            records.append(dict(step=t+1,observation=list(obs),hot_drive=u[:,0].cpu().tolist(),
                full_drive=v[:,0].cpu().tolist(),input_difference=float(du.max()),
                hot_winner=w,full_winner=j,state_error=float(observed.max()),
                box_radius=float(e.max()),minimum_slack=float((gap-radius)[mask].min()),
                readback_bound=float(read),within_estimate=within,paid=paid))
            if not paid:break
            z,x=zn,xn
            _,done=arena.step(ACTIONS[w])
            if done:break
    finally:net.core=hot
    return dict(records=records,paid_prefix=sum(r["paid"] for r in records),
        stopped_unpaid=bool(records and not records[-1]["paid"]),
        success=arena.done,score=arena.score(),source_reduction_certified=False,
        numerical_certified=False,universal_closed_loop_certified=False,
        reference_scope="same initialized LILA and full reduced chart")
