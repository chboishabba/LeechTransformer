import pytest
import torch
from scripts.x369_student_erasure import erase_student_state


def test_only_inactive_guarded_tensors_removed():
    cfg=dict(moe_guarded_ffn=True,moe_experts=4,n_layers=2)
    state={'head.weight':torch.randn(3,4)}
    for i in range(2):
        for k in ('quality_gate','ffn.0.weight','ffn.0.bias','ffn.2.weight','ffn.2.bias','moe.weight','even_student.0.weight'):
            state[f'blocks.{i}.{k}']=torch.randn(3)
    new,c,report=erase_student_state(state,cfg)
    assert not c['moe_guarded_ffn'] and cfg['moe_guarded_ffn']
    assert len(new)==5 and len(state)==15 and report['removed_elements']==30
    assert all(v is state[k] for k,v in new.items())
    with pytest.raises(ValueError):erase_student_state(new,cfg)
    with pytest.raises(ValueError):erase_student_state(state,c)
