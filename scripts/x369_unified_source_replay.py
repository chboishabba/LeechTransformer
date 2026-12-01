"""Same-checkpoint, all-expert retained chart and predictive codec replay.
Original Leech-LILA: Anatolii Kornienko. DASHI extension. Reuse original
JQ1 byte codec, actual Leech matrix action diagnostic, and completed E8
chart. No assumed lattice membership or nonlinear learned equivariance.
"""
from contextlib import contextmanager
from types import MethodType
import hashlib,json,struct,time
import torch
from scripts.federated_joint_state_quotient import JointState,pack_joint_selected,unpack_joint_selected
from scripts.native_federated_selected_worker import encode_float,decode_float
from scripts.x369_process_geometric_federation import source_revision,canonical,sha
from scripts.audit_x369_actual_leech_neural_action import matrix,transform,rawbytes,difference
from models.x369_binary_hyperfabric import (e8_spatial_reflection,e8_features,
    NativeFace,restrict_native_stalks,glue_native_face_cover)

def same(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(rawbytes(a),rawbytes(b))

def same_step(a,b):
    return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))

def state_bytes(x,h):
    return JointState(encode_float(x),{e:encode_float(h[:,e]) for e in range(h.shape[1])})

def reopen_state(q,x,h):
    n,d=x.shape
    if set(q.histories)!=set(range(h.shape[1])):raise ValueError("complete histories required")
    a=decode_float(q.activation,n*d,x.device).reshape(x.shape)
    b=torch.stack([decode_float(q.histories[e],n*d,h.device).reshape(n,d) for e in range(h.shape[1])],1)
    if not same(a,x) or not same(b,h):raise ValueError("raw history reopening changed")
    return a,b

def codec_name(packet):
    size=struct.unpack("<I",packet[4:8])[0]
    return json.loads(packet[8:8+size])["codec"]

def replay_codec(x,h,model_revision,index,previous=None):
    """Full source-owned archive packet, not selected-only semantics.
    All E histories are supplied. Baseline is the previously decoded
    local archive at the same layer and shape, not a remote ACK.
    """
    if x.dtype!=torch.float32 or h.dtype!=torch.float32 or x.ndim!=2 or h.ndim!=3 or h.shape[0]!=x.shape[0] or h.shape[-1]!=x.shape[-1]:
        raise ValueError("full source FP32 history layout")
    start=time.perf_counter();current=state_bytes(x,h)
    selected=tuple(range(h.shape[1]))
    revision=sha(canonical(dict(model=model_revision,index=index,x_shape=list(x.shape),h_shape=list(h.shape)))+
                 current.activation+b"".join(current.histories[e] for e in selected))
    kw=dict(selected=selected,expert_count=len(selected),itemsize=4,block_width=x.shape[-1],
        model_revision=model_revision,history_revision=revision,use_site_actions=False,use_e8_actions=False)
    raw=pack_joint_selected(current,permit_compression=False,**kw)
    packed=pack_joint_selected(current,permit_compression=True,**kw)
    baseline=None;ack=None
    if previous is not None:
        prior_revision,prior=previous
        if (len(prior.activation)==len(current.activation) and set(prior.histories)==set(selected)
            and all(len(prior.histories[e])==len(current.histories[e]) for e in selected)):
            candidate=pack_joint_selected(current,permit_compression=True,acknowledged_baseline=prior,
                acknowledged_revision=prior_revision,**kw)
            if len(candidate)<len(packed):packed=candidate;baseline=prior;ack=prior_revision
    decoded=unpack_joint_selected(packed,expected_model=model_revision,expected_history=revision,
        expected_selected=selected,acknowledged_baseline=baseline,expected_ack_revision=ack)
    a,b=reopen_state(decoded,x,h)
    return a,b,(revision,decoded),dict(index=index,history_revision=revision,local_baseline_revision=ack,
        codec=codec_name(packed),raw_packet_bytes=len(raw),packed_packet_bytes=len(packed),
        native_payload_bytes=len(current.activation)*(len(selected)+1),all_experts=len(selected),
        codec_seconds=time.perf_counter()-start,all_native_bytes_equal=True)

def retained_action(x,act,inverse):
    """Existing rechart/XOR pattern; native source retained exactly."""
    y=act(x);back=inverse(y)
    if not all(bool(torch.isfinite(v).all()) for v in (x,y,back)):raise ValueError("nonfinite action")
    correction=torch.bitwise_xor(rawbytes(x),rawbytes(back))
    z=torch.bitwise_xor(rawbytes(back),correction).view(x.dtype).reshape(x.shape)
    if not same(z,x):raise ValueError("retained action failed")
    return z,y,dict(correction_nonzero_bytes=int(torch.count_nonzero(correction)),native_bytes=correction.numel())

def action_replay(original,x,h,base,act,inverse):
    xr,xt,rx=retained_action(x,act,inverse);hr,ht,rh=retained_action(h,act,inverse)
    if not same_step(base,original(xr,hr,False)):raise ValueError("retained action source mismatch")
    moved=original(xt,ht,False);one=original(x,ht,False)
    return dict(retained_input=rx,retained_history=rh,exact_reopened_source_step=True,
        diagonal_output=difference(moved[0],act(base[0])),
        diagonal_successor=difference(moved[1],act(base[1])),
        diagonal_ids_equal=same(moved[2],base[2]),diagonal_signs_equal=same(moved[3],base[3]),
        diagonal_weights=difference(moved[4],base[4]),
        fixed_input_output=difference(one[0],base[0]),fixed_input_successor=difference(one[1],base[1]),
        fixed_input_ids_equal=same(one[2],base[2]),fixed_input_signs_equal=same(one[3],base[3]),
        fixed_input_weights=difference(one[4],base[4]),learned_group_equivariance_claimed=False)

def pinned_leech_action(path,expected_sha,device):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError("pinned Leech lift digest")
    lift=json.loads(raw)
    if lift.get("status")!="actual_Gx0_real_Leech_lift" or lift["forward"]["quotient_basis_checks"]!=24:
        raise ValueError("original Conway lift receipt required")
    R=matrix(lift["forward"]["real_matrix"],device)
    return (lambda x:transform(x,R)),(lambda x:transform(x,R.T)),lift["word"]

@torch.no_grad()
def antipodal_future_probe(original,x,h):
    """Actual fitted source, fixed single-row input word [zero, observed x].
    Candidate chart: NUMERIC E8 feature values at zero activation, not
    IEEE-bit equality (signed zeros remain in the retained source).
    Only exact equal chart plus repeatable differing declared consumer
    is a negative witness. A nonseparating word is not a positive proof.
    """
    if x.shape[0]!=1 or h.shape[0]!=1 or not bool(torch.count_nonzero(h)):
        raise ValueError("single developed history")
    zero=torch.zeros_like(x)
    def chart(history):
        f=e8_features(zero[:,None,:].expand_as(history),history)
        if not bool(torch.isfinite(f).all()):raise ValueError("nonfinite coarse chart")
        return f
    initial_equal=torch.equal(chart(h),chart(-h))
    def execute(initial):
        history=initial.clone();result=[]
        for activation in (zero,x):
            q=original(activation,history,False)
            q2=original(activation,history,False)
            if not same_step(q,q2):raise ValueError("nonrepeatable actual future edge")
            result.append(q);history=q[1]
        return result
    left,right=execute(h),execute(-h)
    names=("output","successor_history","ids","signs","weights")
    observations=[]
    first=None;first_chart=None
    for k,(a,b) in enumerate(zip(left,right)):
        differing=[name for i,name in enumerate(names) if i!=1 and not same(a[i],b[i])]
        chart_changed=not torch.equal(chart(a[1]),chart(b[1]))
        if differing and first is None:first=k
        if chart_changed and first_chart is None:first_chart=k
        observations.append(dict(input="zero" if k==0 else "observed_activation",
            differing_consumer_fields=differing,successor_chart_differs=chart_changed,
            left_sha256={name:sha(rawbytes(v).cpu().numpy().tobytes()) for name,v in zip(names,a)},
            right_sha256={name:sha(rawbytes(v).cpu().numpy().tobytes()) for name,v in zip(names,b)}))
    return dict(chart="numeric E8 zero-activation features",initial_chart_equal=initial_equal,
        word=["zero","observed_activation"],first_consumer_separator=first if initial_equal else None,
        first_successor_chart_separator=first_chart if initial_equal else None,
        consumer_non_descent_witness=initial_equal and first is not None,
        transition_non_descent_witness=initial_equal and first_chart is not None,
        observations=observations,source_single_row_diagnostic=True,
        input_shape=list(x.shape),history_shape=list(h.shape),
        activation_fp32_hex=encode_float(x).hex(),left_history_fp32_hex=encode_float(h).hex(),
        right_history_fp32_hex=encode_float(-h).hex(),
        universal_sufficiency_claimed=False)

@torch.no_grad()
def audit_unified(model,problem,*,leech_lift=None,leech_sha=None,refinement=None):
    """Read-only visited source squares for one actual AR/block problem.
    The exact codec does not identify unequal source states. Every
    decoded input goes through the actual original learned transition.
    Optional raw Conway action remains a separate intervention.
    """
    if model.training or next(model.parameters()).dtype!=torch.float32:
        raise ValueError("frozen FP32 source")
    if (leech_lift is None)!=(leech_sha is None):raise ValueError("pinned lift pair")
    from scripts.x369_geometric_learning import kwargs,refine
    device=next(model.parameters()).device
    revision=source_revision(model);actions={}
    if model.cfg.d_model==384:actions["E8_A2_conjugation"]=(e8_spatial_reflection,e8_spatial_reflection)
    word=None
    if leech_lift is not None:
        a,b,word=pinned_leech_action(leech_lift,leech_sha,device);actions["Leech_Conway_lift"]=(a,b)
    previous={};sites=[];counts=[0]*len(model.blocks);installed=[];phase="fit";separators={};covers={}
    x,_,attn,mask,prefix=problem
    def observe(j,original):
        def step(_self,activation,history,train_sign=False):
            if train_sign:raise ValueError("no STE in source audit")
            base=original(activation,history,False)
            index=dict(layer=j,site=counts[j],phase=phase,refinement_prefix=prefix)
            counts[j]+=1
            a,b,previous[j],q=replay_codec(activation,history,revision,index,previous.get(j))
            if not same_step(base,original(a,b,False)):raise ValueError("codec learned step mismatch")
            q["exact_learned_step"]=True
            q["actions"]={name:action_replay(original,activation,history,base,*pair) for name,pair in actions.items()}
            if j not in covers and model.cfg.d_model==384:
                faces=[NativeFace(f) for f in ((-1,0,0,0),(1,0,0,0),(0,-1,0,0))]
                cover_index=(revision,j,index["site"],phase)
                receipts={}
                for name,field in (("activation",activation),("history",history)):
                    rs=[restrict_native_stalks(field,f,cover_index) for f in faces]
                    reopened,receipt=glue_native_face_cover(rs,cover_index)
                    if not same(reopened,field):raise ValueError("native face cover changed source")
                    receipts[name]=receipt
                covers[j]=dict(index=index,fields=receipts)
            if j not in separators and model.cfg.d_model==384:
                developed=(history!=0).reshape(history.shape[0],-1).any(-1).nonzero(as_tuple=False).flatten()
                if developed.numel():
                    row=int(developed[0])
                    separators[j]=dict(index=index,row=row,probe=antipodal_future_probe(original,
                        activation[row:row+1],history[row:row+1]))
            sites.append(q)
            return base
        return step
    def run():
        return model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=prefix,
                     return_expert_histories=True,**kwargs(model))
    base=run()
    try:
        for j,block in enumerate(model.blocks):
            core=block.moe
            if "step" in core.__dict__ or getattr(core,"route_probe_action",None) is not None or getattr(core,"_selected_credit_observer",None) is not None:
                raise ValueError("unmodified actual source required")
            core.step=MethodType(observe(j,core.step),core);installed.append(core)
        actual=run()
        if not same_step([base[0],base[1]]+list(base[4]),[actual[0],actual[1]]+list(actual[4])):
            raise ValueError("audited full rollout mismatch")
        refinement_result=None
        if refinement is not None:
            phase="refinement";a,trace=refine(model,*refinement,cached=True)
            refinement_result=dict(tokens=a.tolist(),trace=trace)
    finally:
        for core in installed:delattr(core,"step")
    if source_revision(model)!=revision or not sites:raise ValueError("source revision changed or empty audit")
    if refinement is not None:
        a,trace=refine(model,*refinement,cached=True)
        if a.tolist()!=refinement_result["tokens"] or trace!=refinement_result["trace"]:
            raise ValueError("block revision replay mismatch")
    return dict(source_revision=revision,all_visited_source_steps_exact=True,full_rollout_exact=True,
        steps_by_layer=counts,sites=sites,raw_packet_bytes=sum(s["raw_packet_bytes"] for s in sites),
        packed_packet_bytes=sum(s["packed_packet_bytes"] for s in sites),
        codec_seconds=sum(s["codec_seconds"] for s in sites),refinement=refinement_result,
        original_conway_word=word,leech_lift_sha256=leech_sha,
        native_face_covers=[covers[j] for j in sorted(covers)],
        developed_history_probes=[separators[j] for j in sorted(separators)],
        developed_history_probe_missing_layers=[j for j in range(len(model.blocks)) if j not in separators],
        learned_lattice_membership_claimed=False,noninjective_future_quotient_claimed=False,
        source_owned_local_archive=True,release_admitted=False)
