import math
import pytest
import torch
from scripts.x369_benchmark_core import ClosedBook


def fixture(context=3):
    calls=[]
    def forward(x):
        calls.append(x.tolist()[0])
        y=torch.zeros(*x.shape,6)
        y.scatter_(-1,((x+1)%6).unsqueeze(-1),3.)
        return y
    return ClosedBook(forward,lambda s:[int(c) for c in s if c!=' '],lambda xs:''.join(map(str,xs)),0,context,'cpu'),calls


def test_conditional_and_rolling():
    c,calls=fixture();p,g=c.conditional('1 ','234')
    expected=3-math.log(math.exp(3)+5)
    assert g and p==pytest.approx(3*expected,abs=1e-6)
    assert calls==[[1,2,3]]
    assert c.rolling('12345')==pytest.approx(5*expected,abs=1e-6)
    assert calls[-2:]==[[0,1,2],[2,3,4]]
    assert c.score([1],[5])[1] is False
    assert c.score([1],[])==(0.,True)


def test_generation_stop_and_context():
    c,calls=fixture(2)
    assert c.generate('1',{'until':['34'],'max_gen_toks':5})=='2'
    assert calls==[[1],[1,2],[2,3]]
    assert c.generate('5',{'max_gen_toks':5})==''
    with pytest.raises(ValueError):c.generate('1',{'do_sample':True})
    with pytest.raises(ValueError):c.generate('1',{'unknown':1})


def test_boundary_refusal():
    c,_=fixture();c.encode=lambda x:[1] if x=='a' else [2]
    with pytest.raises(ValueError,match='crosses'):c.conditional('a','b')
    assert c.boundary_crossings==1
