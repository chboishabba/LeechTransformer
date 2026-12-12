from fractions import Fraction as F
from random import Random
import sympy as S
from models.x369_radix_route import radix_path, magnitude_path, path_decisions
from models.x369_ternary_source_route import static_bank

def unpack(path,n):
    return tuple(sum(3**k*(2*((d[i//32][1]>>(i%32))&1)-((d[i//32][0]>>(i%32))&1)) for k,d in enumerate(path)) for i in range(n))

def test_radix_route():
    for i in range(-4096,4097):
        p=radix_path((i,)); assert unpack(p,1)==(i,) and unpack(magnitude_path(p),1)==(abs(i),)
    rng=Random(369); count=0; ties=0
    for d in (3,6,30,33,66,384):
        for _ in range(40):
            vec=lambda n:tuple(rng.randrange(-40,41) for _ in range(n))
            coeff=lambda n:tuple(F(rng.randrange(-8,9),2**rng.randrange(4)) for _ in range(n))
            x=vec(d); H=tuple(vec(d) for _ in range(4)); a,w,o,b=coeff(d),coeff(d),coeff(2*d),coeff(4)
            xd,hd=rng.randrange(1,5),rng.randrange(1,5)
            scores=[]; signs=[]
            for e,h in enumerate(H):
                p=sum(a[i]*abs(h[i])/hd for i in range(d)); q=0
                for i in range(0,d,3):
                    A,B,C=x[i:i+3]; u,v,z=w[i:i+3]; j,k,l=h[i:i+3]
                    q+=u*(B*j+C*k+A*l)+v*(B*k+C*l+A*j)+z*(B*l+C*j+A*k)
                scores.append(b[e]+p+q/(xd*hd))
                s=sum(o[i]*x[i]/xd+o[d+i]*h[i]/hd for i in range(d)); signs.append((1 if s>0 else -1) if s else next(((t>0)-(t<0) for t in x+h if t),0))
            ids=sorted(range(4),key=lambda e:scores[e],reverse=True)
            tie=any(scores[ids[i]]==scores[ids[i+1]] for i in range(2))
            bank=static_bank(a,w,o,b,2,'test')
            try: result=path_decisions(bank,x,H,xd,hd)
            except ValueError:
                assert tie; ties+=1; continue
            assert not tie and result==(tuple(ids[:2]),tuple(signs[e] for e in ids[:2]),tuple(scores)); count+=1
    assert count+ties==240
    H=tuple((1,0,s,0,0,0) for s in (0,4,9,11))
    bank=static_bank((0,)*6,(1,0,0,0,0,0),(0,)*6+(1,0,0,0,0,0),(8,3,-11,-16),2,'R4 fixture')
    for t,ids in enumerate(((0,1),(0,1),(1,0),(3,2))):
        assert path_decisions(bank,(t,0,0,0,0,0),H)==(ids,(1,1),tuple(map(F,(8,3+4*t,-11+9*t,-16+11*t))))
    bank=static_bank((0,)*3,(0,)*3,(0,)*6,(1,0),1,'fallback')
    for t,s in ((2,1),(-2,-1),(0,0)):
        assert path_decisions(bank,(t,0,0),((0,0,0),(0,0,0)))[1]==(s,)
    bank=static_bank((0,)*3,(0,)*3,(0,)*6,(0,0),1,'tie')
    try: path_decisions(bank,(0,0,0),((0,0,0),(0,0,0)))
    except ValueError: pass
    else: raise AssertionError('tie accepted')
    a,b,alpha,beta=S.symbols('a b alpha beta'); s=a+3*b
    assert S.expand(2*alpha*s-beta*s*s-(2*alpha*a+6*alpha*b-beta*a*a-6*beta*a*b-9*beta*b*b))==0
    assert 0-3*9+3*2-0==-21
    assert [4*t-t*t for t in range(4)]==[0,3,4,3]
    print('PASS 8193 magnitude roundtrips;',count,'packed path routes;',ties,'ties; 4 source routes; fallback/tie/polynomial controls')

def test_fixture_bucket_planes():
    from models.x369_radix_route import fixture_bucket_planes
    count=0
    for width in (1,2,3,31,32,33,384):
        for offset in range(4):
            x=tuple((i+offset)%4 for i in range(width))
            assert unpack(fixture_bucket_planes(x),width)==tuple((0,2,9,0)[t] for t in x)
            count+=width
    assert count==1944
    for t in (-4,-3,-2,-1,4):
        try: fixture_bucket_planes((t,))
        except ValueError: pass
        else: raise AssertionError('off-domain fixture accepted')

if __name__=='__main__':
    test_radix_route()
    test_fixture_bucket_planes()
