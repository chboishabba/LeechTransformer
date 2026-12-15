"""Finite exact compositional task bank; no learned oracle.
Whole route lengths separated across splits. Displacement and inverse
answers independently computed by coordinate arithmetic and word reversal.
This is a symbolic prerequisite, not proof of grounded physical transfer.
"""
import argparse,itertools,json
from pathlib import Path
from scripts.x369_flybody_b0 import publish

SYMBOLS=["route","inverse","displace","count","end","north","south","east","west"]+[str(i) for i in range(-6,7)]
ID={s:i for i,s in enumerate(SYMBOLS)}
MOVES={"north":(0,1),"south":(0,-1),"east":(1,0),"west":(-1,0)}
INV={"north":"south","south":"north","east":"west","west":"east"}

def make():
    bank=[]
    for n in range(1,6):
        split="train" if n<=3 else "dev" if n==4 else "heldout"
        for route in itertools.product(MOVES,repeat=n):
            x=sum(MOVES[m][0] for m in route);y=sum(MOVES[m][1] for m in route)
            inv=[INV[m] for m in reversed(route)]
            # Independent sequential oracle: inverse returns origin and
            # restores each prefix position in reverse order.
            pts=[(0,0)]
            for m in route:
                a,b=pts[-1];u,v=MOVES[m];pts.append((a+u,b+v))
            assert pts[-1]==(x,y)
            a,b=pts[-1]
            for j,m in enumerate(inv):
                u,v=MOVES[m];a+=u;b+=v
                assert (a,b)==pts[-2-j]
            for task,answer in (("inverse",inv),("displace",[str(x),str(y)]),("count",[str(n)])):
                prefix=[task,"route",*route,"end"]
                bank.append(dict(id=task+":"+":".join(route),family=f"length-{n}",
                    domain=task,split=split,prefix=[ID[v] for v in prefix],
                    answer=[ID[v] for v in answer]))
    return bank

def main():
    p=argparse.ArgumentParser();p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--vocabulary",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True);p.add_argument("--tokenizer-sha",required=True)
    a=p.parse_args()
    from scripts.x369_plato_local import digest
    if digest(a.tokenizer)!=a.tokenizer_sha:raise ValueError("actual tokenizer bytes")
    import sentencepiece as spm
    tok=spm.SentencePieceProcessor(model_file=str(a.tokenizer))
    mapping=[tok.encode(" "+v) for v in SYMBOLS]
    if any(not x for x in mapping) or len({tuple(v) for v in mapping})!=len(mapping):
        raise ValueError("symbol mapping collision")
    bank=make();seen=set()
    for row in bank:
        key=tuple(i for sym in row["prefix"] for i in mapping[sym])
        if key in seen:raise ValueError("causal tokenizer prompt collision")
        seen.add(key)
    publish(a.bank,bank);publish(a.vocabulary,dict(symbols=SYMBOLS,lila_token_ids=mapping,
        tokenizer_sha=a.tokenizer_sha,semantics="explicit concatenated token words; integer displacement and inverse route"))
    print(json.dumps(dict(rows=len(bank),train=sum(r["split"]=="train" for r in bank),
        dev=sum(r["split"]=="dev" for r in bank),heldout=sum(r["split"]=="heldout" for r in bank))),flush=True)
if __name__=="__main__":main()
