"""Exact reference checks for the source-bound packed route. No GPU/CI."""
from fractions import Fraction as F
from itertools import product
from random import Random
from models.x369_ternary_source_route import pack, planes, reduce, pull

def test_exhaustive_pull():
    for x in product((-1,0,1),repeat=3):
        for h in product((-1,0,1),repeat=3):
            for w in product((-1,0,1),repeat=3):
                a,b,c=x; A,B,C=h; u,v,z=w
                assert sum(q*r for q,r in zip(pull(x,w),h)) == (
                    u*(b*A+c*B+a*C)+v*(b*B+c*C+a*A)+z*(b*C+c*A+a*B))

def test_weighted_planes():
    rng=Random(369)
    for n in (3,30,33,63,96,384):
        for _ in range(200):
            x=[rng.randrange(-1,2) for _ in range(n)]
            h=[rng.randrange(-1,2) for _ in range(n)]
            coeff=[[F(rng.randint(-1000,1000),2**rng.randrange(25)) for _ in range(n)] for _ in range(3)]
            rows=[coeff[0],pull(x,coeff[1]),coeff[2]]
            scale,p=planes(rows); H=pack(h)
            for i in range(3):
                assert F(reduce(H,p[i],i==0),scale)==sum(
                    v*(abs(t) if i==0 else t) for v,t in zip(rows[i],h))

def test_actual_source_adapter():
    import torch
    from models.history_orbit_moe import HistoryOrbitMoE
    model=HistoryOrbitMoE(d_model=6,num_experts=4,top_k=2,route_geometry="c2_c3_residual").double()
    with torch.no_grad():
        model.router.weight.zero_(); model.router.bias.fill_(7)
        model.c3_residual_weight.fill_(0.5)
        model.orientation.weight.fill_(0.25)
        model.expert_bias.copy_(torch.tensor([0.,20.,40.,60.]))
        x=(1,0,-1,1,1,0)
        h=((-1,0,1,0,0,0),(1,1,1,1,1,1),(-1,-1,-1,-1,-1,-1),(0,0,0,0,0,0))
        ids,signs,scores=model.compile_ternary_route(x).decisions(h)
        X=torch.tensor([x],dtype=torch.double)
        H=torch.tensor([h],dtype=torch.double)
        source_ids,_=model.select_source_experts(X,H)
        assert tuple(source_ids[0].tolist())==ids
        for e,s in zip(ids,signs):
            _,_,sign=model.local_transport(e,X,H[:,e])
            assert sign.item()==s

def test_carry_exact():
    from models.x369_ternary_source_route import carry_sign
    for n in range(1,7):
        for xs in product(range(-3,4),repeat=n):
            v=sum(x<<i for i,x in enumerate(xs))
            assert carry_sign(xs)==(v>0)-(v<0)
    rng=Random(369)
    for n in (1,32,128,277,512):
        for _ in range(1000):
            xs=[rng.randint(-1538,1538) for _ in range(n)]
            v=sum(x<<i for i,x in enumerate(xs))
            assert carry_sign(xs)==(v>0)-(v<0)

def test_two_stage_device_packet():
    from models.x369_ternary_source_route import Route, packet_partials, packet_decisions
    rng=Random(369)
    for n in (3,33,96,384):
        for _ in range(40):
            x=tuple(rng.randrange(-1,2) for _ in range(n))
            h=tuple(tuple(rng.randrange(-1,2) for _ in range(n)) for _ in range(4))
            rows=tuple(tuple(F(rng.randint(-100,100),2**rng.randrange(25)) for _ in range(n)) for _ in range(3))
            bias=tuple(F(j*100000)+F(j,2**30) for j in range(4))
            ox=F(1,2**35)
            scale,packed=planes((rows[0],pull(x,rows[1]),rows[2]),bias+(ox,))
            r=Route(x,scale,packed,bias,ox,2)
            packet=r.device_packet(h)
            assert packet_decisions(packet,packet_partials(packet))==r.decisions(h)[:2]
    # Equal scores and zero orientation must fail/return correctly.
    x=(0,0,0); h=((0,0,0),(1,0,0),(-1,0,0))
    zero=(F(0),)*3
    scale,packed=planes((zero,zero,zero))
    r=Route(x,scale,packed,(F(3),F(2),F(1)),F(0),3)
    # Offsets are wider than this intentionally malformed packet.
    import pytest
    with pytest.raises(ValueError):
        r.device_packet(h)
    bias=(F(3),F(2),F(1))
    scale,packed=planes((zero,zero,zero),bias)
    r=Route(x,scale,packed,bias,F(0),3)
    p=r.device_packet(h)
    assert packet_decisions(p,packet_partials(p))==((0,1,2),(0,1,-1))
    r=Route(x,scale,packed,(F(1),F(1),F(0)),F(0),2)
    p=r.device_packet(h)
    with pytest.raises(ValueError):
        packet_decisions(p,packet_partials(p))


def test_static_route_no_token_bank_repack():
    from models.x369_ternary_source_route import static_bank, static_packet_partials, packet_decisions, rotate_words
    rng=Random(369)
    for n in (3,30,33,63,66,96,99,384):
        alpha=tuple(F(rng.randint(-127,127),2**rng.randrange(20)) for _ in range(n))
        w=tuple(F(rng.randint(-127,127),2**rng.randrange(20)) for _ in range(n))
        orient=tuple(F(rng.randint(-127,127),2**rng.randrange(20)) for _ in range(2*n))
        bias=tuple(F(j*100000)+F(j,2**30) for j in range(4))
        bank=static_bank(alpha,w,orient,bias,2,"source-revision")
        for _ in range(16):
            x=tuple(rng.randrange(-1,2) for _ in range(n))
            h=tuple(tuple(rng.randrange(-1,2) for _ in range(n)) for _ in range(4))
            rx=tuple(x[j+i] for j in range(0,n,3) for i in (1,2,0))
            ix=tuple(x[j+i] for j in range(0,n,3) for i in (2,0,1))
            assert rotate_words(pack(x),n)==pack(rx)
            assert rotate_words(pack(x),n,True)==pack(ix)
            p=bank.device_packet(x,h,"source-revision")
            assert p["coefficient"] is bank.coefficient
            parts=static_packet_partials(p)
            ox=sum(a*b for a,b in zip(orient[:n],x))
            scale,packed=planes((alpha,pull(x,w),orient[n:]),bias+(ox,))
            from models.x369_ternary_source_route import Route
            r=Route(x,scale,packed,bias,ox,2)
            assert packet_decisions(p,parts)==r.decisions(h)[:2]
            for e in range(4):
                for c in (0,1):
                    v=F(sum((parts[e*bank.bits+b][c]+p["offsets"][e*bank.bits+b][c])<<b
                            for b in range(bank.bits)),bank.scale)
                    want=(r.decisions(h)[2][e] if c==0 else ox+sum(a*b for a,b in zip(orient[n:],h[e])))
                    assert v==want
        import pytest
        with pytest.raises(ValueError):
            bank.device_packet(x,h,"wrong-revision")


def test_actual_source_port_nonclosure():
    import torch
    import pytest
    from models.history_orbit_moe import HistoryOrbitMoE
    from models.x369_ternary_source_route import capture_source_port
    model=HistoryOrbitMoE(d_model=6,num_experts=4,top_k=2,
                          route_geometry="c2_c3_residual").double().eval()
    with torch.no_grad():
        model.orientation.weight.zero_()
        for layer in (model.experts[0][0],model.experts[0][2],model.transitions[0]):
            layer.weight.zero_()
            layer.bias.zero_()
        model.experts[0][0].weight[0,0]=1
        model.experts[0][2].weight[0,0]=1
        model.transitions[0].weight[0,12]=1
    x=(1,0,0,0,0,0); h=(0,)*6
    with pytest.raises(ValueError,match="nontrit source output"):
        capture_source_port(model,0,x,h)
    with torch.no_grad():
        model.experts[0][2].weight.zero_()
    p=capture_source_port(model,0,x,h)
    assert p["orientation"]==1 and p["output"]==h and p["history"]==h
