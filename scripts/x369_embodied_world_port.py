"""Actual native LILA source port for dashiBRAIN shared-world fixture.

Original Leech-LILA: Anatolii Kornienko (10.5281/zenodo.18784424).
Johl Brown: reciprocal embodied learning and proof sidestream proposal.
DASHI: explicit prompt/action adapter using existing original model loader and
Plato hook. No model substitution, no action oracle, no hidden-state access.
"""
import hashlib,json
import torch
from scripts.x369_plato_local import open_source
from scripts.x369_plato_intervention import capture_key,completion

ACTIONS=("left","right","up","down","look","wait")

def parse_action(text):
    parts=text.strip().lower().split()
    if len(parts)!=1 or parts[0] not in ACTIONS:
        raise ValueError("unrecognised native output; no action executed")
    return parts[0]

class LilaWorldPort:
    def __init__(self,spec,base,*,layer,max_tokens=6):
        if spec["kind"]!="lila":raise ValueError("actual LILA source required")
        self.model,self.layers,self.forward,self.encode,self.decode,self.eos,self.limit=open_source(spec,base)
        self.model.eval()
        if type(layer)!=int or not 0<=layer<len(self.layers) or type(max_tokens)!=int or max_tokens<1:
            raise ValueError("layer and bounded output")
        self.layer=layer;self.max_tokens=max_tokens
        self.identity=hashlib.sha256(json.dumps(dict(source=spec,layer=layer,max_tokens=max_tokens),sort_keys=True).encode()).hexdigest()
        self.last=None

    def prompt(self,view):
        if view.get("modality")!="grounded_tokens" or not isinstance(view.get("tokens"),list) or any(not isinstance(t,str) for t in view["tokens"]):
            raise ValueError("declared view only")
        # Neither hidden target nor evaluator result is passed. The explicit
        # action vocabulary and instruction are separately attributed assistance.
        feedback=view.get("previous_check")
        return ("You are in a grid world. Reach the named target. Observation: "+
                " ".join(view["tokens"])+
                (" Previous check: "+json.dumps(feedback,sort_keys=True) if feedback else "")+
                ". Choose one action: left right up down look wait. Action:")

    @torch.no_grad()
    def propose(self,view):
        text=self.prompt(view);tokens=self.encode(text)
        if not tokens or len(tokens)+self.max_tokens>self.limit:raise ValueError("context budget")
        x=torch.tensor([tokens],device=next(self.model.parameters()).device,dtype=torch.long)
        pos=len(tokens)-1
        key=capture_key(self.layers[self.layer],lambda:self.forward(x),pos).float().cpu()
        raw=self.decode(completion(self.layers[self.layer],self.forward,x,pos,None,max_tokens=self.max_tokens,eos=self.eos))
        action=parse_action(raw)
        self.last=(text,key)
        return action,raw

    def key(self,view):
        if self.last is None or self.last[0]!=self.prompt(view):raise ValueError("key must match actual proposal prefix")
        return self.last[1].clone()
