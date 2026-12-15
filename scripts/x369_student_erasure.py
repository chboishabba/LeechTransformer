"""Exact inactive guarded-FFN erasure for the original active student.
Original Leech-LILA: Anatolii Kornienko; DASHI standalone export.
Not a claim of equality to the guarded dense/blended inference branch.
"""
import torch


def erase_student_state(state, config):
    if config.get('moe_guarded_ffn') is not True or config.get('moe_experts',0)<2:
        raise ValueError('guarded student checkpoint required')
    layers=config['n_layers']
    if type(layers) is not int or layers<1:raise ValueError('layer count')
    remove=set()
    for i in range(layers):
        base=f'blocks.{i}.'
        keys={base+'quality_gate',*(base+'ffn.'+k for k in ('0.weight','0.bias','2.weight','2.bias'))}
        if not keys<=set(state):raise ValueError('incomplete guarded layer')
        remove.update(keys)
    observed={k for k in state if '.ffn.' in k or k.endswith('.quality_gate')}
    if observed!=remove:raise ValueError('unexpected guarded layout')
    if any(not isinstance(v,torch.Tensor) for v in state.values()):raise ValueError('tensor state required')
    # Every retained tensor, including history transitions and buffers, is unchanged.
    new={k:v for k,v in state.items() if k not in remove}
    cfg=dict(config,moe_guarded_ffn=False)
    removed=sum(state[k].numel() for k in remove)
    return new,cfg,dict(removed_tensors=sorted(remove),removed_elements=removed,
                        removed_tensor_bytes=sum(state[k].numel()*state[k].element_size() for k in remove))
