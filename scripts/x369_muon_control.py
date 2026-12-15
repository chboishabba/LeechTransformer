"""Explicit external Muon + AdamW control. No custom polar claim or CPU fallback.
Muon prior art: Keller Jordan et al.; installed PyTorch implementation.
Original Leech-LILA: Anatolii Kornienko. DASHI experiment registration.
"""
import torch

class MuonControl:
    def __init__(self,model,lr,muon_lr):
        if not hasattr(torch.optim,"Muon"):raise ValueError("installed native Muon unavailable")
        m=[];a=[];names_m=[];names_a=[]
        for n,p in model.named_parameters():
            if not p.requires_grad:continue
            if n.startswith("blocks.") and p.ndim==2:
                m.append(p);names_m.append(n)
            else:a.append(p);names_a.append(n)
        if not m or not a:raise ValueError("explicit nonempty Muon and auxiliary partition")
        self.names=(names_m,names_a)
        self.muon=torch.optim.Muon(m,lr=muon_lr,weight_decay=.01,momentum=.95,
            nesterov=True,ns_steps=5,adjust_lr_fn="match_rms_adamw")
        self.aux=torch.optim.AdamW(a,lr=lr)
    @property
    def state(self):
        return {**self.muon.state,**self.aux.state}
    def zero_grad(self,set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none);self.aux.zero_grad(set_to_none=set_to_none)
    def step(self):
        self.muon.step();self.aux.step()
    def state_dict(self):
        return dict(schema="x369.muon-control.v1",names=self.names,
            muon=self.muon.state_dict(),aux=self.aux.state_dict())
    def load_state_dict(self,state):
        if state["schema"]!="x369.muon-control.v1" or state["names"]!=self.names:
            raise ValueError("optimizer partition changed")
        for opt,bank in ((self.muon,state["muon"]),(self.aux,state["aux"])):
            old=opt.state_dict()["param_groups"]
            # Explicit hyperparameters cannot change on resume.
            if old!=bank["param_groups"]:raise ValueError("optimizer settings changed")
            opt.load_state_dict(bank)
