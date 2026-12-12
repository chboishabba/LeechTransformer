"""Synthetic source regressions, not actual external-teacher/GPU acceptance."""
import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from tests.test_x369_p0_active import source,spec
from tests.test_train_lila_dense_gpu_smoke import args_for
from scripts.x369_p0_active import initialise,gradient_policy
from scripts.train_lila_dense_gpu_smoke import train,same_tree,_optimizer_state_compatible,_restore_rng
from scripts.x369_plato_persistent import KeyObjective,train_targets
from scripts.x369_plato_intervention import Fact
from scripts.x369_plato_score import correct,score_rows,select


def test_train_export_excludes_heldout_and_counterfactual():
    facts=[Fact("A","r","A is",1,"x","train"),Fact("B","r","B is",1,"y","dev"),Fact("C","r","C is",1,"z","heldout")]
    keys=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    m=dict(keys=keys,recipient_mean=torch.zeros(2),donor_mean=torch.zeros(2),
           scale=torch.tensor(1.),rotation=torch.eye(2))
    packet=dict(fit_ids=[0],recipient_source={},recipient_layer=0,facts_sha256="facts",
                fit_manifest_sha256="fit",maps=[m],weights=[1.],swap_indices=[2,0,1])
    result=train_targets(packet,facts,lambda s:list(s.encode()))
    assert len(result["records"])==1 and result["records"][0]["prefix"]==[65]
    torch.testing.assert_close(result["records"][0]["key"],keys[0])


def test_persistent_original_trainer_resume(tmp_path):
    model,mode=initialise(source(),spec(scope="moe_only"))
    rows=np.array([[1,2,3,4],[4,3,2,1]],dtype=np.int64)
    packet=dict(schema="x369.plato-train-targets.v1",records=[
        dict(index=0,prefix=[1,2],key=torch.ones(24)),
        dict(index=1,prefix=[4,3],key=-torch.ones(24))])
    def opt(m):
        return torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4)
    def kwargs(m):
        return dict(device="cpu",forward_kwargs=mode["forward_kwargs"],gradient_policy=gradient_policy,
                    objective=KeyObjective(packet,rows,m.blocks[0],.2))
    full=copy.deepcopy(model);part=copy.deepcopy(model)
    fo,po=opt(full),opt(part)
    torch.manual_seed(901)
    whole=train(full,rows,args_for(tmp_path/"full"),optimizer=fo,**kwargs(full))
    torch.manual_seed(901)
    train(part,rows,args_for(tmp_path/"part",stop=2),optimizer=po,**kwargs(part))
    q=torch.load(tmp_path/"part"/"dense_step_000002.pt",weights_only=True,map_location="cpu")
    resumed=copy.deepcopy(model);resumed.load_state_dict(q["model_state_dict"],strict=True)
    ro=opt(resumed);_optimizer_state_compatible(ro,q["optimizer_state_dict"]);_restore_rng(q["rng_state"])
    result=train(resumed,rows,args_for(tmp_path/"resume"),optimizer=ro,previous=q,**kwargs(resumed))
    assert same_tree(full.state_dict(),resumed.state_dict())
    assert same_tree(fo.state_dict(),ro.state_dict())
    assert [v["teacher_geometry"] for v in whole["trace"]]==[v["teacher_geometry"] for v in result["trace"]]
    assert all(v["teacher_geometry"]["key_anchors"]>0 for v in result["trace"])
    assert not resumed.blocks[0]._forward_hooks
    with pytest.raises(ValueError,match="omit causal"):
        KeyObjective(packet,np.array([[0,1,2,3],[4,3,2,1]]),model.blocks[0],.2)


def test_functional_scoring_and_dev_only_selection():
    assert correct(" Paris. More","paris") and not correct("Parisian","Paris")
    rows=[dict(target="Paris",baseline="Rome",patched="Paris.",selfswap="Paris",
               shuffled="Rome",individual=["Paris","Rome"],donor_baselines=["Paris","Paris"],
               recipient_donor_baseline="Rome")]
    q=score_rows(rows)
    assert q["all"]["correct"]["oracle_individual"]==1
    assert q["all_known"]["denominator"]==0
    assert q["recipient_single_prompt_missed"]["denominator"]==1
    a=dict(schema="x369.plato-score.v1",split="dev",facts_sha256="f",fit_sha256="a",cohort=[(0,1)],**q)
    b=copy.deepcopy(a);b["fit_sha256"]="b";b["all"]["correct"]["patched"]=0
    assert select([a,b])["selected_fit_sha256"]=="a"
    with pytest.raises(ValueError):select([a,dict(b,split="heldout")])
