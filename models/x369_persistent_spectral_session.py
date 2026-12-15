"""Opt-in host control for the persistent SLR native spectral session.

Johl Brown / DASHI, ChatGPT-assisted; original LILA Anatolii Kornienko.
No Python acquisition policy or bound calculation, no GPU fallback.
The caller owns source identity/current generations and immutable openings.
"""
import os
import select
import subprocess
import time
import math
from pathlib import Path
import torch
from models.x369_native_spectral_consumer import _hex, _float
from scripts.x369_route_geometry384 import metric_chart

def _generation(g):
    source,chart,state,covector=g
    for v in (source,chart):
        if type(v) is not str or len(v)!=64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("canonical source/chart digest")
    for v in (state,covector):
        if type(v) is not int or not 0<=v<2**64:raise ValueError("generation")
    return f"{source} {chart} {state} {covector}"

def _row(tag,t,n):
    if not isinstance(t,torch.Tensor) or t.ndim!=1 or t.numel()!=n or t.dtype not in (torch.float32,torch.float64):
        raise ValueError("represented spectral row")
    # Serialization of represented bits only. No Python bound/decision.
    return (tag+" "+" ".join(map(_hex,t.detach().cpu().double().tolist()))+"\n").encode("ascii")

class NativeSpectralSession:
    """Owns only a native certificate process, not source tensors.

    The issuer reads the full represented chart once. Future queries
    supply requested sector packets through a caller-owned provider.
    Generation authority is external; a false current generation is
    not repaired by this interface. Invalid messages kill the session.
    """
    def __init__(self,x,w,*,generation,executable,owned=False):
        if x.ndim!=1 or w.shape!=x.shape or x.numel()==0 or x.numel()%8 or x.numel()>400000:
            raise ValueError("spectral carrier")
        self.width=x.numel();self._buf=b""
        if type(owned) is not bool:raise ValueError("owned mode")
        self._owned=owned
        identity=_generation(generation)
        path=Path(executable).expanduser().resolve(strict=True)
        self._proc=subprocess.Popen([str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL,bufsize=0)
        self._in=self._proc.stdin.fileno();self._out=self._proc.stdout.fileno()
        os.set_blocking(self._in,False);os.set_blocking(self._out,False)
        try:
            end=time.monotonic()+90.
            op="ISSUE_OWNED" if owned else "ISSUE"
            self._write(f"{op} {identity} {self.width}\n".encode("ascii"),end)
            self._write(_row("X",x,self.width),end);self._write(_row("W",w,self.width),end)
            schema="READY SL-SPECTRAL-OWNED-V1" if owned else "READY SL-SPECTRAL-SESSION-V1"
            if self._read(end)!=schema:raise ValueError("native session schema")
        except BaseException:
            self.close();raise
    def _wait(self,end,read):
        remaining=end-time.monotonic()
        if remaining<=0:raise TimeoutError("native spectral session deadline")
        r,w,_=select.select([self._out] if read else [],[] if read else [self._in],[],remaining)
        if not (r if read else w):raise TimeoutError("native spectral session deadline")
    def _write(self,data,end):
        a=memoryview(data)
        while a:
            self._wait(end,False)
            try:n=os.write(self._in,a)
            except BlockingIOError:continue
            if n<=0:raise BrokenPipeError("native session write")
            a=a[n:]
    def _read(self,end,max_line=8192):
        while b"\n" not in self._buf:
            self._wait(end,True)
            try:chunk=os.read(self._out,4096)
            except BlockingIOError:continue
            if not chunk:raise EOFError("native session refused or exited")
            self._buf+=chunk
            if len(self._buf)>max_line+4096:raise ValueError("native session response budget")
        line,self._buf=self._buf.split(b"\n",1)
        if len(line)>max_line:raise ValueError("native session line budget")
        return line.decode("ascii")
    def query(self,*,current_generation,tolerance,provider):
        if self._owned:raise ValueError("use query_owned for native owned source")
        if self._proc is None:raise ValueError("closed native session")
        if not math.isfinite(tolerance) or tolerance<0:raise ValueError("tolerance")
        identity=_generation(current_generation);end=time.monotonic()+90.
        seen=[]
        try:
            self._write(f"QUERY {identity} {_hex(tolerance)}\n".encode("ascii"),end)
            for _ in range(5):
                row=self._read(end).split()
                if row==["REFUSE"]:return None
                if len(row)==2 and row[0]=="OPEN":
                    p=int(row[1])
                    if not 0<=p<4 or p in seen:raise ValueError("native opening schedule")
                    seen.append(p)
                    x,w=provider(p)
                    self._write(_row("X",x,self.width//4),end)
                    self._write(_row("W",w,self.width//4),end)
                    continue
                if len(row)==6 and row[0]=="PASS":
                    score,error,tail=map(_float,row[1:4]);pairs,count=map(int,row[4:])
                    if not 0<=tail<=error<=tolerance or count!=len(seen) or pairs!=len(seen)*(self.width//8):
                        raise ValueError("native receipt range")
                    return dict(score=score,error_upper=error,tail_upper=tail,
                                opened=tuple(seen),coefficient_pairs_read=pairs,
                                chart_rounding_certified=False)
                raise ValueError("native session response")
            raise ValueError("native opening budget")
        except BaseException:
            self.close();raise
    def advance(self,*,previous_generation,next_generation,changed_mask,provider):
        """Atomic native replacement for a trusted source owner's exact mask.
        
        Each zero bit asserts BOTH represented arrays are byte-identical.
        The interface never derives this assertion from gradients, sampling,
        or approximate equality. A failed transaction closes the session.
        The caller must serialize updates/queries and publish its immutable
        next source snapshot with the same generation.
        """
        if self._owned:raise ValueError("use advance_owned for native owned source")
        if self._proc is None:raise ValueError("closed native session")
        if type(changed_mask) is not int or not 0<=changed_mask<=15:
            raise ValueError("invalid changed mask")
        previous=_generation(previous_generation);next_id=_generation(next_generation)
        end=time.monotonic()+90.
        seen=[]
        try:
            self._write(f"ADVANCE {previous} {next_id} {changed_mask}\n".encode("ascii"),end)
            for _ in range(5):
                row=self._read(end).split()
                if row==["ADVANCED"]:
                    if sum(1<<p for p in seen)!=changed_mask:
                        raise ValueError("native replacement incomplete")
                    return tuple(seen)
                if len(row)==2 and row[0]=="REPLACE":
                    p=int(row[1])
                    if not 0<=p<4 or p in seen or not (changed_mask&(1<<p)):
                        raise ValueError("native replacement schedule")
                    seen.append(p)
                    x,w=provider(p)
                    self._write(_row("X",x,self.width//4),end)
                    self._write(_row("W",w,self.width//4),end)
                    continue
                raise ValueError("native replacement response")
            raise ValueError("native replacement budget")
        except BaseException:
            self.close();raise
    def advance_owned(self,x,w,*,previous_generation,next_generation):
        """Full actual represented snapshot, no caller-supplied dirty mask."""
        if not self._owned or self._proc is None:raise ValueError("owned native session required")
        previous=_generation(previous_generation);next_id=_generation(next_generation)
        end=time.monotonic()+90.
        try:
            self._write(f"ADVANCE_OWNED {previous} {next_id}\n".encode("ascii"),end)
            self._write(_row("X",x,self.width),end)
            self._write(_row("W",w,self.width),end)
            row=self._read(end).split()
            if len(row)!=2 or row[0]!="ADVANCED_OWNED":raise ValueError("native owned advance")
            mask=int(row[1])
            if not 0<=mask<=15:raise ValueError("native dirty mask")
            return mask
        except BaseException:
            self.close();raise

    def transport_owned(self,lanes,*,previous_generation,next_generation):
        """Command the native owned source itself; no external tensor claim."""
        if not self._owned or self._proc is None:raise ValueError("owned native session required")
        lanes=tuple(lanes)
        if len(lanes)!=8 or any(type(i) is not int or not 0<=i<16 for i in lanes):
            raise ValueError("signed lane encoding")
        previous=_generation(previous_generation);next_id=_generation(next_generation)
        end=time.monotonic()+90.
        try:
            codes=" ".join(map(str,lanes))
            self._write(f"TRANSPORT_OWNED {previous} {next_id} {codes}\n".encode("ascii"),end)
            if self._read(end)!="TRANSPORTED_OWNED":raise ValueError("native transport response")
        except BaseException:
            self.close();raise

    def replace_owned(self,packets,*,previous_generation,next_generation):
        """Actual native owned writes, NOT a mask on an external snapshot."""
        if not self._owned or self._proc is None:raise ValueError("owned native session required")
        packets=tuple(packets)
        sectors=tuple(p for p,_,_ in packets)
        if (len(sectors)>4 or len(set(sectors))!=len(sectors) or
                any(type(p) is not int or not 0<=p<4 for p in sectors)):
            raise ValueError("owned write inventory")
        previous=_generation(previous_generation);next_id=_generation(next_generation)
        end=time.monotonic()+90.
        try:
            labels=" ".join(map(str,sectors))
            self._write(f"REPLACE_OWNED {previous} {next_id} {len(sectors)} {labels}\n".encode("ascii"),end)
            for _,x,w in packets:
                self._write(_row("X",x,self.width//4),end)
                self._write(_row("W",w,self.width//4),end)
            row=self._read(end).split()
            if len(row)!=2 or row[0]!="REPLACED_OWNED":raise ValueError("native owned write response")
            mask=int(row[1])
            if not 0<=mask<=15 or mask & ~sum(1<<p for p in sectors):
                raise ValueError("native dirty mask")
            return mask
        except BaseException:
            self.close();raise

    def future_owned(self,*,current_generation,actors,pair_budget,word=None):
        """Marshal admitted signed actors; native owner decides support.
        With word, return fixed-consumer forward state and adjoint packets.
        Actor authority must come from the actual source, not this bridge.
        No Python selection or learning arithmetic.
        """
        if not self._owned or self._proc is None:raise ValueError("owned native session required")
        actors=tuple(tuple(a) for a in actors)
        if (type(pair_budget) is not int or not 0<=pair_budget<=4 or len(actors)>256
                or any(len(a)!=8 or any(type(i) is not int or not 0<=i<16 for i in a) for a in actors)):
            raise ValueError("future actor/budget packet")
        if word is not None:
            word=tuple(word)
            if len(word)>65536 or any(type(i) is not int or not 0<=i<len(actors) for i in word):
                raise ValueError("future word packet")
        identity=_generation(current_generation);end=time.monotonic()+90.
        codes=" ".join(str(i) for a in actors for i in a)
        op="FUTURE_OWNED" if word is None else "FUTURE_WORD_OWNED"
        expected="FUTURE" if word is None else "FUTURE_WORD"
        suffix="" if word is None else f" {len(word)} "+" ".join(map(str,word))
        try:
            self._write(f"{op} {identity} {pair_budget} {len(actors)} {codes}{suffix}\n".encode("ascii"),end)
            row=self._read(end).split()
            if row==["REFUSE_FUTURE"]:return None
            if len(row)!=5 or row[0]!=expected:raise ValueError("native future response")
            mandatory,retained,rounds,count=map(int,row[1:])
            if (not 0<=mandatory<=15 or not 0<=retained<=15 or mandatory&~retained
                    or not 0<=rounds<=4 or count!=retained.bit_count() or count>pair_budget):
                raise ValueError("native future receipt range")
            n=self.width//4
            def receive(tag):
                packets={}
                for _ in range(count):
                    row=self._read(end,max_line=32+17*n).split()
                    if len(row)!=n+2 or row[0]!=tag:raise ValueError("native future pair shape")
                    p=int(row[1])
                    if not 0<=p<4 or p in packets or not retained&(1<<p):
                        raise ValueError("native future pair identity")
                    packets[p]=tuple(map(_float,row[2:]))
                return packets
            packets=receive("PAIR")
            result=dict(generation=tuple(current_generation),mandatory_mask=mandatory,
                        retained_mask=retained,backward_rounds=rounds,packets=packets,
                        represented_pair_scope=True,native_resident_gpu=False)
            if word is not None:
                result.update(word=word,adjoint_packets=receive("ADJOINT"))
            return result
        except BaseException:
            self.close();raise

    def query_owned(self,*,current_generation,tolerance):
        """Native owner chooses and opens sectors; Python only reads receipt."""
        if not self._owned or self._proc is None:raise ValueError("owned native session required")
        if not math.isfinite(tolerance) or tolerance<0:raise ValueError("tolerance")
        identity=_generation(current_generation);end=time.monotonic()+90.
        try:
            self._write(f"QUERY_OWNED {identity} {_hex(tolerance)}\n".encode("ascii"),end)
            row=self._read(end).split()
            if row==["REFUSE"]:return None
            if len(row)<6 or row[0]!="PASS_OWNED":raise ValueError("native owned response")
            score,error,tail=map(_float,row[1:4]);pairs,count=map(int,row[4:6])
            opened=tuple(map(int,row[6:]))
            if (not 0<=tail<=error<=tolerance or count!=len(opened) or
                    count>4 or len(set(opened))!=count or any(not 0<=i<4 for i in opened) or
                    pairs!=count*(self.width//8)):
                raise ValueError("native owned receipt range")
            return dict(score=score,error_upper=error,tail_upper=tail,opened=opened,
                        coefficient_pairs_read=pairs,chart_rounding_certified=False,
                        full_snapshot_paid=True)
        except BaseException:
            self.close();raise

    def close(self):
        p=self._proc
        if p is None:return
        self._proc=None
        if p.poll() is None:p.kill()
        p.wait(timeout=5.)
        p.stdin.close();p.stdout.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()

class FrozenChartSource:
    """Actual original metric chart owner, separate from certificate.
    Frozen snapshot only, no claim of learned-state currentness.
    """
    @torch.no_grad()
    def __init__(self,features,weight):
        if (features.ndim!=1 or weight.shape!=features.shape or features.numel()==0 or
                features.numel()%24 or features.dtype!=weight.dtype or features.device!=weight.device
                or features.dtype not in (torch.float32,torch.float64)):
            raise ValueError("actual metric chart source")
        self._x=metric_chart(features[None,:]).reshape(-1).detach().clone()
        self._w=metric_chart(weight[None,:]).reshape(-1).detach().clone()
    def issue(self,*,generation,executable):
        return NativeSpectralSession(self._x,self._w,generation=generation,executable=executable)
    def open(self,p):
        return tuple(t.reshape(-1,8)[:,2*p:2*p+2].reshape(-1) for t in (self._x,self._w))


class LearnedRouteResidualSession:
    """Opt-in observation of the actual final selected-top2 route design.

    The source owner is one route-row ordinal and the actual learned
    c3_residual_weight suffix, in the existing metric_chart. Caller binds
    source/chart digests to that semantic scope. Every observation reads
    both full represented arrays; Rust derives exact bit-change masks and
    governs selective subsequent score reads. No Python acquisition policy,
    no replacement of routing, learning objective or gradient, no GPU
    residency or original FP chart-rounding certificate.
    """
    def __init__(self,*,generation,executable,tolerance,row_index=0):
        _generation(generation)
        if type(row_index) is not int or row_index<0 or not math.isfinite(tolerance) or tolerance<0:
            raise ValueError("learned residual observation")
        self.generation=tuple(generation);self.executable=executable
        self.tolerance=tolerance;self.row_index=row_index
        self._session=None;self._closed=False

    @torch.no_grad()
    def observe(self,design,weight):
        if self._closed:raise ValueError("closed learned residual source")
        if (design.ndim!=2 or weight.ndim!=1 or design.shape[1]!=weight.numel() or
                not 0<=self.row_index<design.shape[0] or weight.numel()==0 or weight.numel()%24 or
                design.dtype!=weight.dtype or design.device!=weight.device or
                weight.dtype not in (torch.float32,torch.float64)):
            raise ValueError("actual learned route row and covector")
        try:
            x=metric_chart(design[self.row_index:self.row_index+1]).reshape(-1).detach()
            w=metric_chart(weight[None,:]).reshape(-1).detach()
            mask=None
            if self._session is None:
                self._session=NativeSpectralSession(x,w,generation=self.generation,
                                                    executable=self.executable,owned=True)
            else:
                source,chart,state,covector=self.generation
                nxt=(source,chart,state+1,covector+1)
                mask=self._session.advance_owned(x,w,previous_generation=self.generation,
                                                  next_generation=nxt)
                self.generation=nxt
            decision=self._session.query_owned(current_generation=self.generation,
                                               tolerance=self.tolerance)
            return dict(generation=self.generation,row_index=self.row_index,
                        dirty_mask=mask,decision=decision,full_snapshot_paid=True,
                        represented_width=x.numel(),route_authority=False,
                        native_resident_gpu=False)
        except BaseException:
            self.close();raise

    def close(self):
        self._closed=True
        if self._session is not None:
            self._session.close();self._session=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
