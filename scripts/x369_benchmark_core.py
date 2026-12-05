"""Closed-book endpoint primitives for the original LeechGPT forward.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI adapter for EleutherAI LM Evaluation Harness request conventions.
No external tools, teacher patches, availability signals or answer scoring.
"""
import math
import torch


class ClosedBook:
    def __init__(self, forward, encode, decode, eos, context, device):
        if type(eos) is not int or eos<0 or type(context) is not int or context<1:
            raise ValueError('explicit EOS and context capacity')
        self.forward=forward;self.encode=encode;self.decode=decode
        self.eos=eos;self.context=context;self.device=device
        self.left_truncated=0;self.boundary_crossings=0

    def pair(self, context, continuation):
        # EleutherAI causal pair convention: move trailing spaces before
        # tokenizing the combined string; split at encoded context length.
        tail=len(context)-len(context.rstrip())
        if tail:context,continuation=context[:-tail],context[-tail:]+continuation
        prefix=list(self.encode(context)) if context else []
        whole=list(self.encode(context+continuation))
        if whole[:len(prefix)]!=prefix:
            # Refuse instead of silently scoring a different token history.
            self.boundary_crossings+=1
            raise ValueError('tokenizer crosses conditional scoring boundary')
        return prefix or [self.eos],whole[len(prefix):]

    def logits(self, ids):
        x=torch.tensor([ids],dtype=torch.long,device=self.device)
        y=self.forward(x)
        if y.ndim!=3 or y.shape[:2]!=x.shape or not bool(torch.isfinite(y).all()):
            raise ValueError('finite full causal logits required')
        return y[0].float()

    @torch.no_grad()
    def score(self, prefix, continuation):
        prefix=list(prefix) or [self.eos];continuation=list(continuation)
        if not continuation:return 0.,True
        seq=prefix+continuation;start=len(prefix);scores=[];greedy=True
        # Rolling blocks predict each target exactly once, using all the
        # context that fits the block. Absolute positions reset per window,
        # as in existing P0 full-prefix generation, not an exact KV claim.
        while start<len(seq):
            end=min(start+self.context,len(seq));lo=max(0,end-1-self.context)
            if lo:self.left_truncated+=1
            y=self.logits(seq[lo:end-1])[start-1-lo:]
            target=torch.tensor(seq[start:end],device=y.device,dtype=torch.long)
            if y.shape[0]!=len(target):raise ValueError('score alignment')
            scores.append(float(y.log_softmax(-1).gather(1,target[:,None]).double().sum()))
            greedy=greedy and bool((y.argmax(-1)==target).all())
            start=end
        return math.fsum(scores),greedy

    def conditional(self, context, continuation):
        return self.score(*self.pair(context,continuation))

    def rolling(self, text):
        return self.score([self.eos],self.encode(text))[0]

    @torch.no_grad()
    def generate(self, prompt, options):
        options=dict(options)
        stops=options.pop('until',[])
        if isinstance(stops,str):stops=[stops]
        if stops is None:stops=[]
        budget=options.pop('max_gen_toks',256)
        if (type(budget) is not int or budget<0 or not isinstance(stops,(list,tuple))
            or any(not isinstance(s,str) or not s for s in stops)):
            raise ValueError('explicit generation budget and stop strings')
        if options.pop('do_sample',False) is not False or options.pop('temperature',0) not in (0,1):
            raise ValueError('only deterministic greedy evaluation supported')
        if options:raise ValueError('unsupported generation options: '+str(sorted(options)))
        history=list(self.encode(prompt)) or [self.eos];generated=[];text=''
        for _ in range(budget):
            if len(history)>self.context:self.left_truncated+=1
            token=int(self.logits(history[-self.context:])[-1].argmax())
            if token==self.eos:break
            history.append(token);generated.append(token);text=self.decode(generated)
            matches=[text.find(s) for s in stops if s in text]
            if matches:return text[:min(matches)]
        return text
