"""Independent exact byte/first-success checks; no model/GPU execution."""
from itertools import product
import numpy as np

def first(xs):
    for i,x in enumerate(xs):
        if x:return i,i+1
    return None,len(xs)

def main():
    checks=cases=0
    for n in range(9):
        for xs in product((False,True),repeat=n):
            k,c=first(xs)
            assert c<=n;checks+=1
            assert k==next((i for i,v in enumerate(xs) if v),None);checks+=1
            if k is not None:
                for tail in product((False,True),repeat=3):
                    assert first(xs+tail)==(k,c);checks+=1
            cases+=1
    rng=np.random.default_rng(369)
    patches=0
    for rows,cols in product((1,3,7,24),(1,5,16,33)):
        for _ in range(8):
            w=rng.normal(size=(rows,cols)).astype(np.float32)
            w.ravel()[0]=np.float32(-0.0)
            tail=rng.normal(size=11).astype(np.float32)
            direct=np.concatenate((w.ravel(),tail));trans=w.T.copy().ravel()
            for idx in (0,w.size//2,w.size-1):
                val=np.float32(rng.normal()) if idx else np.float32(0.)
                word=np.asarray(val).view(np.uint32)
                a=direct.copy();b=trans.copy();src=w.copy()
                a.view(np.uint32)[idx]=word
                j=(idx%cols)*rows+idx//cols
                b.view(np.uint32)[j]=word
                src.ravel()[idx]=val
                assert a.tobytes()==np.concatenate((src.ravel(),tail)).tobytes();checks+=1
                assert b.tobytes()==src.T.copy().ravel().tobytes();checks+=1
                assert a[-tail.size:].tobytes()==tail.tobytes();checks+=1
                patches+=1
    head=0
    for d,v in product((3,24,48),(5,33,65)):
        for _ in range(16):
            w=rng.normal(size=(v,d)).astype(np.float32);g=rng.normal(size=(d,v)).astype(np.float32);lr=np.float32(.001)
            packed=w.T.copy();packed-=lr*g
            expected=w-lr*g.T
            assert packed.T.copy().tobytes()==expected.tobytes();checks+=1
            assert np.concatenate((packed.T.copy().ravel(),tail))[-tail.size:].tobytes()==tail.tobytes();checks+=1
            head+=1
    print(dict(assertions=checks,first_success_cases=cases,coordinate_cases=patches,head_cases=head,scope='independent host reference, not compiled shader execution'))
if __name__=='__main__':main()
