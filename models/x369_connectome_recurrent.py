"""Full-state directed C3/C3xC3 connectome recipient for native LILA.
Johl Brown: embodied transport proposal; DASHI implementation; original
Leech-LILA and MaleCNS retain their respective authorship. No biological
equivalence implied. Input rows are destination, cols source, in pinned
chart order. Full state retained; no causal-cone truncation.
"""
import math
import torch
from torch import nn


class ConnectomeRecurrent(nn.Module):
    """Trainable exact-support generator/replacement coordinate carrier.

    Complete translation orbits with repeated bitwise words may share a
    generator. Exceptional edges retain independent replacement parameters.
    Incomplete orbits are entirely private. No dense neuron-square matrix.
    Explicit recurrent state is caller owned (including reset and detach).
    """
    def __init__(self, rows, cols, weights, ports, *, source_identity,
                 alpha, group="c3xc3"):
        super().__init__()
        if group not in ("c3", "c3xc3") or not source_identity:
            raise ValueError("group/source identity")
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha")
        if (weights.dtype not in (torch.float32, torch.float64)
                or rows.dtype != torch.long or cols.dtype != torch.long
                or rows.ndim != 1 or rows.shape != cols.shape
                or rows.shape != weights.shape or ports.ndim != 2
                or ports.shape[1] < 1 or ports.dtype != weights.dtype
                or any(t.device != weights.device for t in (rows, cols, ports))):
            raise ValueError("source carrier")
        n = ports.shape[1]
        if (not torch.isfinite(weights).all() or not torch.isfinite(ports).all()
                or not ((rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)).all()
                or torch.unique(rows * n + cols).numel() != rows.numel()):
            raise ValueError("finite simple directed support")
        self.n, self.q, self.group = n, 3 if group == "c3" else 9, group
        self.alpha, self.source_identity = float(alpha), source_identity
        q = self.q
        nb = (n + q - 1) // q
        self.nb = nb
        r, c = rows % q, cols % q
        shift = (r-c)%q if q == 3 else ((r//3-c//3)%3)*3+(r%3-c%3)%3
        keys = ((rows//q)*nb+cols//q)*q+shift
        # Same majority-word admission as CNS GeneratorMemory, but on full support.
        words = weights.contiguous().view(torch.int32 if weights.dtype == torch.float32 else torch.int64)
        order = torch.argsort(words, stable=True)
        order = order[torch.argsort(keys[order], stable=True)]
        sk, sw = keys[order], words[order]
        first_mask = torch.ones_like(sk, dtype=torch.bool)
        first_mask[1:] = (sk[1:] != sk[:-1]) | (sw[1:] != sw[:-1])
        first = first_mask.nonzero().flatten()
        lengths = torch.diff(torch.cat((first, first.new_tensor([sk.numel()]))))
        uk, counts = torch.unique_consecutive(sk, return_counts=True)
        rk = sk[first]
        if uk.numel():
            pos = torch.searchsorted(uk, rk)
            maximum = torch.zeros_like(uk).scatter_reduce_(0,pos,lengths,reduce="amax",include_self=True)
            candidate = ((counts[pos] == q) & (lengths >= 2) & (lengths == maximum[pos])).nonzero().flatten()
            ck = rk[candidate]
            keep = torch.ones_like(ck, dtype=torch.bool)
            keep[1:] = ck[1:] != ck[:-1]
            chosen = candidate[keep]
        else:
            chosen = first
        gkeys = rk[chosen]
        gen = weights[order[first[chosen]]]
        gi = torch.searchsorted(gkeys, keys)
        if gkeys.numel():
            safe = gi.clamp_max(gkeys.numel()-1)
            has = (gi < gkeys.numel()) & (gkeys[safe] == keys)
            gw = gen.contiguous().view(words.dtype)
            tied = has & (words == gw[safe])
        else:
            has = tied = torch.zeros_like(keys,dtype=torch.bool)
        ti, ri = tied.nonzero().flatten(), (~tied).nonzero().flatten()
        rg = torch.where(has[ri], gi[ri], -1)
        for name,tensor in dict(rows=rows,cols=cols,ports=ports,gkeys=gkeys,
                tied_ids=ti,tied_gen=gi[ti],res_ids=ri,res_gen=rg).items():
            self.register_buffer(name,tensor.detach().clone())
        self.gen = nn.Parameter(gen.detach().clone())
        self.res = nn.Parameter(weights[ri].detach().clone())
        # Source site s - shift for every destination site s.
        k = torch.arange(q,device=rows.device)
        perm = (k[None,:]-k[:,None])%q if q==3 else (
            ((k[None,:]//3-k[:,None]//3)%3)*3+(k[None,:]%3-k[:,None]%3)%3)
        self.register_buffer("perm",perm)

    def get_extra_state(self):
        return dict(source_identity=self.source_identity,n=self.n,group=self.group,alpha=self.alpha)

    def set_extra_state(self,state):
        if state != self.get_extra_state():
            raise ValueError("checkpoint source or dynamics mismatch")

    def weights(self):
        """Reopen current source-order edge words; historical source is separate."""
        w = self.gen.new_empty(self.rows.shape)
        w[self.tied_ids] = self.gen[self.tied_gen]
        w[self.res_ids] = self.res
        return w

    def reset(self,batch=1):
        if type(batch) is not int or batch < 1:
            raise ValueError("batch")
        return self.gen.new_zeros((self.n,batch))

    def action(self,state,*,chunk=16384):
        if (state.ndim != 2 or state.shape[0] != self.n or state.shape[1] < 1
                or state.dtype != self.gen.dtype or state.device != self.gen.device
                or type(chunk) is not int or chunk < 1):
            raise ValueError("state carrier")
        q,nb=self.q,self.nb
        x=torch.cat((state,state.new_zeros((nb*q-self.n,state.shape[1])))).reshape(nb,q,-1)
        y=torch.zeros_like(x)
        for i in range(0,self.gkeys.numel(),chunk):
            k=self.gkeys[i:i+chunk]
            # Directed small-group action; direct site permutation avoids FFT
            # roundoff and preserves distinction of C3xC3 from cyclic C9.
            z=x[(k//q)%nb]
            p=self.perm[k%q]
            z=z.gather(1,p[:,:,None].expand(-1,-1,state.shape[1]))
            y=y.index_add(0,k//q//nb,self.gen[i:i+chunk,None,None]*z)
        out=y.reshape(nb*q,-1)[:self.n]
        for i in range(0,self.res_ids.numel(),chunk):
            ids=self.res_ids[i:i+chunk]
            rg=self.res_gen[i:i+chunk]
            v=self.res[i:i+chunk]
            if self.gen.numel():
                v=v-torch.where(rg>=0,self.gen[rg.clamp_min(0)],torch.zeros_like(v))
            out=out.index_add(0,self.rows[ids],v[:,None]*state[self.cols[ids]])
        return out

    def step(self,state,drive):
        if drive.shape != state.shape or drive.dtype != state.dtype or drive.device != state.device:
            raise ValueError("aligned drive")
        z=(1-self.alpha)*state+self.alpha*torch.tanh(self.action(state)+drive)
        return z,self.ports@z

    def forward(self,drives,state=None):
        """[time,node,batch] drive -> final state and per-step motor logits."""
        if drives.ndim != 3 or drives.shape[0]<1:
            raise ValueError("nonempty drive trajectory")
        if state is None:
            state=self.reset(drives.shape[2])
        outputs=[]
        for drive in drives.unbind(0):
            state,logits=self.step(state,drive)
            outputs.append(logits)
        return state,torch.stack(outputs)
