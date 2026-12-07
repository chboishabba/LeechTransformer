"""Checkpoint-bound initial bank ownership. No CPU learner or derived
CPU numerical substitute. Literal packing is a bit permutation only.
"""
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.x369_spv_recurrence import packed_layout
from scripts.x369_source_acceptance import model_digest
from scripts.x369_startup import buffer_digest
from scripts.x369_stage_trace import span

def require(ok,msg):
    if not ok:raise ValueError(msg)

def digest(b):return hashlib.sha256(b).hexdigest()

def names_and_aliases(m,device):
    rows=list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers(remove_duplicate=False))
    aliases={};names={};out={}
    for name,t in rows:
        require(t.device.type==device,"snapshot single source device")
        storage=(t.untyped_storage().data_ptr(),t.untyped_storage().nbytes()) if t.numel() else ("empty",id(t))
        group=aliases.setdefault(storage,name)
        names.setdefault(id(t),name)
        out[name]=dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                       offset=t.storage_offset(),alias=group,object_alias=names[id(t)])
    return names,out

@dataclass(frozen=True)
class Recipe:
    tensors: tuple
    layout: tuple
    kind: str

def recipes(m,device):
    out={}
    def put(name,layout,kind="literal",tensors=None):
        require(name not in out,"unique bank recipe")
        layout=tuple(layout)
        out[name]=Recipe(tuple(t for t,_ in layout) if tensors is None else tuple(tensors),layout,kind)
    def linear(n,p):
        require(isinstance(p,nn.Linear),"source linear")
        put(n,[(p.weight,True)]+([] if p.bias is None else [(p.bias,False)]))
    def norm(n,p):
        require(isinstance(p,nn.LayerNorm) and tuple(p.normalized_shape)==(m.cfg.d_model,)
                and p.weight is not None and p.bias is not None,"source affine norm")
        put(n,[(p.weight,False),(p.bias,False)])
    put("embedding",[(m.tok_emb.weight,False),(m.pos_emb,False)])
    for j,b in enumerate(m.blocks):
        pre="l"+str(j)+"_"
        norm(pre+"ln1",b.ln1);linear(pre+"qkv",b.attn.qkv)
        put(pre+"chart",(),kind="chart24",tensors=[b.attn.W_leech])
        linear(pre+"attn_out",b.attn.out);norm(pre+"ln2",b.ln2)
        put(pre+"ports",packed_layout(b.moe,device_type=device),tensors=list(b.moe.parameters()))
        if b.even_student is not None:
            require(len(b.even_student)==3 and isinstance(b.even_student[1],nn.GELU)
                    and b.even_student[1].approximate=="none","source even channel")
            linear(pre+"even0",b.even_student[0]);linear(pre+"even1",b.even_student[2])
    norm("final_norm_bank",m.final_norm);linear("head_bank",m.head)
    put("basis",(),kind="native_normalized_basis",tensors=[m.resonance_loss_fn.basis])
    return out

def recipe_identity(recipe,names):
    return dict(kind=recipe.kind,tensors=[names[id(t)] for t in recipe.tensors],
        layout=[[names[id(t)],tr] for t,tr in recipe.layout])

def literal_bytes(recipe):
    require(recipe.kind in ("literal","chart24"),"no CPU substitute for derived bank")
    layout=recipe.layout if recipe.kind=="literal" else ((recipe.tensors[0][:24,:24],False),)
    parts=[]
    for t,tr in layout:
        require(t.device.type=="cpu" and t.dtype==torch.float32,"literal CPU FP32 snapshot")
        a=(t.detach().T if tr else t.detach()).contiguous().numpy().reshape(-1)
        require(np.isfinite(a).all(),"finite literal snapshot")
        parts.append(a.tobytes())
    return b"".join(parts)

def signature(t):
    return (id(t),t.data_ptr(),t._version,tuple(t.shape),tuple(t.stride()),str(t.dtype),str(t.device))

class InitialBanks:
    def __init__(self,m,expected_model_sha):
        require(not m.training,"eval source snapshot")
        names,topology=names_and_aliases(m,"cpu")
        require(model_digest(m)==expected_model_sha,"exact CPU checkpoint model")
        self._raw={};self._signatures=None;self._consumed=set()
        self._model=m
        rows={}
        for n,r in recipes(m,"cpu").items():
            row=recipe_identity(r,names)
            if r.kind!="native_normalized_basis":
                with span("snapshot.cpu.literal",bank=n):
                    raw=literal_bytes(r)
                self._raw[n]=raw
                row.update(bytes=len(raw),sha256=digest(raw))
            rows[n]=row
        self.manifest=dict(schema="x369.initial-bank-snapshot.v1",model_sha256=expected_model_sha,
            buffer_sha256=buffer_digest(m),topology=topology,banks=rows,
            literal_bytes=sum(map(len,self._raw.values())),derived_basis="pending_original_HIP_normalization")
    def seal_native(self,m,expected_manifest):
        require(m is self._model and self._signatures is None and self.manifest==expected_manifest,
                "exact prepared CPU snapshot authority")
        names,topology=names_and_aliases(m,"cuda")
        require(topology==self.manifest["topology"],"upload changed source aliases/layout")
        with span("snapshot.hip.verify_uploaded_source"):
            require(model_digest(m)==self.manifest["model_sha256"]
                    and buffer_digest(m)==self.manifest["buffer_sha256"],"native upload bytes differ")
        live=recipes(m,"cuda")
        require(set(live)==set(self.manifest["banks"]),"complete native bank inventory")
        for n,r in live.items():
            expected=self.manifest["banks"][n]
            require(recipe_identity(r,names)=={k:expected[k] for k in ("kind","tensors","layout")},
                    "native bank recipe changed: "+n)
        # Execute the exact original numerical operation on HIP, BEFORE
        # opening Vulkan. No CPU normalization, tolerance or cast.
        with span("snapshot.hip.native_basis"):
            t=F.normalize(m.resonance_loss_fn.basis,dim=-1)
            require(t.dtype==torch.float32 and t.device.type=="cuda","native FP32 basis")
            a=t.detach().contiguous().cpu().numpy().reshape(-1)
            require(np.isfinite(a).all(),"finite original normalized basis")
            self._raw["basis"]=a.tobytes()
        with span("snapshot.hip.synchronize_before_vulkan"):
            torch.cuda.synchronize(m.head.weight.device)
        self._signatures={n:tuple(signature(t) for t in r.tensors) for n,r in live.items()}
        self._layouts={n:tuple((id(t),tr) for t,tr in r.layout) for n,r in live.items()}
        self.receipt=dict(schema="x369.initial-bank-native-seal.v1",
            model_sha256=self.manifest["model_sha256"],bank_hashes={n:digest(raw) for n,raw in self._raw.items()},
            bank_bytes={n:len(raw) for n,raw in self._raw.items()},
            native_basis_original=True,upload_exact=True,hip_synchronized_before_vulkan=True)
        # Capture every named source tensor, including those outside the
        # packed ABI. The private receipt bytes bind the original seal.
        self._native_seal_bytes=json.dumps(self.receipt,sort_keys=True,separators=(",",":"))
        self._native_source_versions={n:signature(t) for n,t in
            list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers(remove_duplicate=False))}
        return self.receipt

    def verify_live_join(self,m,seal):
        """No second device readback after the synchronized source seal.

        Only for the same exclusive HIP owner, with no intervening
        mutation outside the admitted versioned copy_/add_ protocol.
        The independent native structural mirror still verifies the
        actual initial model and bank hashes.
        """
        require(m is self._model and m.head.weight.device.type=="cuda"
                and self._signatures is not None and getattr(self,"_native_seal_bytes",None) is not None
                and json.dumps(seal,sort_keys=True,separators=(",",":"))==self._native_seal_bytes
                and json.dumps(self.receipt,sort_keys=True,separators=(",",":"))==self._native_seal_bytes,
                "actual synchronized HIP source seal")
        _,topology=names_and_aliases(m,"cuda")
        require(topology==self.manifest["topology"],"unchanged source alias topology at join")
        current={n:signature(t) for n,t in
            list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers(remove_duplicate=False))}
        require(current==self._native_source_versions,"unchanged complete HIP source revisions at join")
        return seal["model_sha256"]

    def export_native_basis(self):
        require(self._signatures is not None and "basis" in self._raw,
                "native seal required")
        return self._raw["basis"]

    def adopt_retired_hip_seal(self,m,seal,basis):
        """Serial diagnostic: caller validates actual predecessor exit."""
        self._adopt_sealed_hip_bytes(m,seal,basis)

    def adopt_live_hip_seal(self,m,seal,basis):
        """Live isolated peer: caller validates the active supervised group,
        exact source and synchronized HIP seal; no retirement claim."""
        self._adopt_sealed_hip_bytes(m,seal,basis)
        self._live_peer_imported=True

    def _adopt_sealed_hip_bytes(self,m,seal,basis):
        """Literal source ABI and original HIP normalization bytes only."""
        require(m is self._model and self._signatures is None,"one CPU phase seal")
        require(seal.get("schema")=="x369.initial-bank-native-seal.v1"
                and seal.get("model_sha256")==self.manifest["model_sha256"]
                and all(seal.get(k) is True for k in
                    ("native_basis_original","upload_exact","hip_synchronized_before_vulkan")),
                "original native basis seal")
        require(type(basis) is bytes and len(basis)==m.resonance_loss_fn.basis.numel()*4
                and np.isfinite(np.frombuffer(basis,dtype=np.float32)).all(),
                "exact finite native basis bytes")
        raw=dict(self._raw,basis=basis)
        require(seal.get("bank_hashes")=={n:digest(v) for n,v in raw.items()}
                and seal.get("bank_bytes")=={n:len(v) for n,v in raw.items()},
                "all native-sealed bank identities")
        names,topology=names_and_aliases(m,"cpu")
        require(topology==self.manifest["topology"]
                and model_digest(m)==self.manifest["model_sha256"]
                and buffer_digest(m)==self.manifest["buffer_sha256"],
                "unchanged CPU phase source")
        live=recipes(m,"cpu")
        for n,r in live.items():
            expected=self.manifest["banks"][n]
            require(recipe_identity(r,names)=={k:expected[k] for k in ("kind","tensors","layout")},
                    "CPU phase bank ABI")
        self._raw=MappingProxyType(raw)
        # All raw values are immutable bytes, already verified against the
        # actual native seal above. Keep a private copy of the hash map.
        self._sealed_hashes=MappingProxyType(dict(seal["bank_hashes"]))
        self._signatures={n:tuple(signature(t) for t in r.tensors) for n,r in live.items()}
        self._layouts={n:tuple((id(t),tr) for t,tr in r.layout) for n,r in live.items()}
        self.receipt=seal
        self._phase_imported=True

    def array(self,n,tensors,packed):
        require(self._signatures is not None and n in self._raw,"sealed bank snapshot")
        require(tuple(signature(t) for t in tensors)==self._signatures[n],"stale bank revision: "+n)
        if packed is not None:
            require(tuple((id(t),tr) for t,tr in packed)==self._layouts[n],"bank ABI layout changed: "+n)
        else:
            require(not self._layouts[n],"missing literal layout: "+n)
        self._consumed.add(n)
        return np.frombuffer(self._raw[n],dtype=np.float32)
    def complete(self):
        require(self._consumed==set(self._raw),"incomplete bank snapshot consumption")
    def initial_values(self,banks,layouts):
        require(set(banks)==set(self._raw),"complete initial bind")
        return {n:self.array(n,ts,layouts.get(n)) for n,(ts,_) in banks.items()}

    def initial_values_and_hashes(self,banks,layouts):
        require(getattr(self,"_live_peer_imported",False) is True
                and isinstance(self._raw,MappingProxyType)
                and isinstance(self._sealed_hashes,MappingProxyType),
                "verified immutable live bank seal")
        values=self.initial_values(banks,layouts)
        require(set(values)==set(self._sealed_hashes)
                and self.receipt["bank_hashes"]==self._sealed_hashes
                and all(type(self._raw[n]) is bytes and a.base is self._raw[n]
                        and not a.flags.writeable and a.nbytes==len(self._raw[n])
                        for n,a in values.items()),"exact sealed byte owner")
        return values,dict(self._sealed_hashes)

def writable_bank(a):
    """Copy only on the first actual word mutation of a sealed view."""
    return a if a.flags.writeable else a.copy()

