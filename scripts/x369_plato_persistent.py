"""Persistent geometric key targets for the existing active P0 learner.

Stanford Plato's Key (Cheng/Liu/Yau/Ré, 2026-11-25) is the frozen
intervention donor; persistent student learning is a DASHI extension.
Original Leech-LILA: Anatolii Kornienko (10.5281/zenodo.18784424).
Only train-split SAME-subject keys are exported. No teacher runtime in
training and no intervention during ordinary dev/generation.
"""
import math
from collections import defaultdict
import torch
from scripts.x369_plato_intervention import matched_position, aligned_key_barycentre, _hidden


def train_targets(packet, facts, encode):
    """Convert frozen aligned teacher keys to train-only causal targets."""
    ids=[i for i,f in enumerate(facts) if f.split=="train"]
    if packet["fit_ids"]!=ids or not ids:
        raise ValueError("train-only fit identity")
    records=[]
    for i in ids:
        f=facts[i]
        tokens,pos=matched_position(encode,f.text,f.end)
        # Causal source at the subject end; never a counterfactual swap.
        prefix=list(tokens[:pos+1])
        keys=torch.stack([m["recipient_mean"]+m["scale"]*((m["keys"][i]-m["donor_mean"])@m["rotation"]) for m in packet["maps"]])
        common,residual=aligned_key_barycentre(keys,keys.new_tensor(packet["weights"]))
        records.append(dict(index=i,prefix=prefix,key=common.cpu(),
                            residuals=residual.cpu()))
    return dict(schema="x369.plato-train-targets.v1",
                recipient_source=packet["recipient_source"],
                recipient_layer=packet["recipient_layer"],
                facts_sha256=packet["facts_sha256"],
                fit_manifest_sha256=packet["fit_manifest_sha256"],
                records=records)


class KeyObjective:
    """Preindex exact training-window prefixes; never match token substrings.

    A match includes the complete causal prefix, including its position
    origin. The existing deterministic sampler supplies absolute row IDs.
    Unmatched rows continue ordinary CE. Coverage is explicitly reported.
    """
    def __init__(self, packet, rows, layer, weight):
        if packet["schema"]!="x369.plato-train-targets.v1":
            raise ValueError("target schema")
        if not math.isfinite(weight) or weight<=0:
            raise ValueError("positive key weight")
        self.layer=layer;self.weight=weight
        self.by_row=defaultdict(list)
        records=packet["records"]
        if not records:raise ValueError("no key targets")
        seen=set();by_prefix={}
        for r in records:
            prefix=tuple(r["prefix"]);key=r["key"]
            if (r["index"] in seen or not prefix or
                any(type(x)is not int or x<0 for x in prefix) or
                key.ndim!=1 or not key.is_floating_point() or
                not bool(torch.isfinite(key).all())):
                raise ValueError("invalid train target")
            if prefix in by_prefix:
                if not torch.equal(by_prefix[prefix],key):
                    raise ValueError("conflicting same-prefix key targets")
            else:by_prefix[prefix]=key
            seen.add(r["index"])
        lengths=sorted({len(p) for p in by_prefix})
        covered=set()
        for i,row in enumerate(rows):
            for n in lengths:
                if n>=len(row):break # one final target token required
                p=tuple(int(x) for x in row[:n])
                if p in by_prefix:
                    self.by_row[i].append((n-1,by_prefix[p]))
                    covered.add(p)
        if covered!=set(by_prefix):raise ValueError("training windows omit causal target prefixes")
        self.coverage=dict(target_prefixes=len(by_prefix),matched_rows=len(self.by_row),
                           train_rows=len(rows))

    def __call__(self, model, inputs, targets, indices, kwargs):
        anchors=[(b,p,k) for b,i in enumerate(indices) for p,k in self.by_row.get(int(i),())]
        if not anchors:
            logits,_,base,_=model(inputs,targets=targets,**kwargs)
            return logits,base,dict(key_anchors=0,key_loss=0.)
        observed=[]
        def hook(_m,_a,out):
            h=_hidden(out)
            observed.append(torch.stack([h[b,p] for b,p,_ in anchors]))
        handle=self.layer.register_forward_hook(hook)
        try:
            logits,_,base,_=model(inputs,targets=targets,**kwargs)
        finally:handle.remove()
        if len(observed)!=1 or base is None:raise ValueError("actual single recipient block")
        h=observed[0]
        expected=torch.stack([k for _,_,k in anchors]).detach().to(h)
        if h.shape!=expected.shape:raise ValueError("recipient key width")
        key_loss=(h-expected).square().mean()
        return logits,base+self.weight*key_loss,dict(key_anchors=len(anchors),
                         key_loss=float(key_loss.detach().cpu()))
