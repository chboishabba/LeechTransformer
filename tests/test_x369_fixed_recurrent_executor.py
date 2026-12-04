"""CPU source tests only; actual native parity is a separate Gate F child."""
import copy,unittest
import torch
from torch import nn
from models.history_orbit_moe import HistoryOrbitMoE
from models.x369_fixed_recurrent_executor import (set_mode,begin_activity,finish_activity,
    mix_selected)
from scripts.x369_geometric_learning import task,forward,prefix_state,route_boundary,route_reweight
from tests.test_x369_geometric_p0 import fixture

class FixedExecutor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)
    def make(self,rank=None):
        torch.manual_seed(41)
        m=HistoryOrbitMoE(12,4,2,expert_width=16,route_geometry="c2_c3_residual",
            transition_rank=rank).double()
        with torch.no_grad():
            m.expert_bias.copy_(torch.tensor([100.,90.,-90.,-100.]))
            m.c3_residual_weight.normal_(0,.02)
        m.history_cap=.8
        return m

    def test_selected_ports_recurrence_and_gradients(self):
        for mode in ("packed_bmm","masked_linear","factored_bmm"):
            for rank in (None,4):
                for sign_ste in (False,True):
                    a=self.make(rank);b=copy.deepcopy(a);b._fixed_executor=mode
                    x=torch.randn(3,5,12,dtype=torch.float64);x[0,0]=0.
                    h=torch.randn(3,4,12,dtype=torch.float64);h[0]=0.
                    u=x.clone().requires_grad_();v=x.clone().requires_grad_()
                    h0=h.clone().requires_grad_();h1=h.clone().requires_grad_()
                    q=a(u,h0,sign_ste);r=b(v,h1,sign_ste)
                    for i in (2,3):self.assertTrue(torch.equal(q[i],r[i]))
                    for i in (0,1,4):torch.testing.assert_close(q[i],r[i],atol=2e-10,rtol=2e-9)
                    self.assertTrue(torch.equal(r[1][:,2:],h[:,2:]))
                    (q[0].square().sum()+q[1].square().sum()).backward()
                    (r[0].square().sum()+r[1].square().sum()).backward()
                    torch.testing.assert_close(u.grad,v.grad,atol=2e-10,rtol=2e-9)
                    torch.testing.assert_close(h0.grad,h1.grad,atol=2e-10,rtol=2e-9)
                    for (name,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
                        if p.grad is None:
                            if z.grad is not None:self.assertEqual(int(torch.count_nonzero(z.grad)),0,name)
                        else:torch.testing.assert_close(p.grad,z.grad,atol=2e-10,rtol=2e-9,msg=name)

    def test_ordinary_ar_absent_gradient_and_adamw(self):
        class Block(nn.Module):
            def __init__(self,m):super().__init__();self.moe=m
        class Owner(nn.Module):
            def __init__(self,m):super().__init__();self.blocks=nn.ModuleList([Block(m)])
            def forward(self,x):return self.blocks[0].moe(x)[0]
        for mode in ("packed_bmm","masked_linear","factored_bmm"):
            for tokens in (1,4):
                a=Owner(self.make());b=copy.deepcopy(a);set_mode(b,mode)
                oa=torch.optim.AdamW(a.parameters(),lr=.001,weight_decay=.1)
                ob=torch.optim.AdamW(b.parameters(),lr=.001,weight_decay=.1)
                for _ in range(2):
                    x=torch.randn(2,tokens,12,dtype=torch.float64)
                    oa.zero_grad(set_to_none=True);ob.zero_grad(set_to_none=True)
                    a(x).square().sum().backward();begin_activity(b)
                    b(x).square().sum().backward();finish_activity(b)
                    for (name,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
                        self.assertEqual(p.grad is None,z.grad is None,name)
                        if p.grad is not None:torch.testing.assert_close(p.grad,z.grad,atol=2e-10,rtol=2e-9,msg=name)
                    oa.step();ob.step()
                    for (name,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
                        torch.testing.assert_close(p,z,atol=2e-10,rtol=2e-9,msg=name)
                        self.assertEqual(p in oa.state,z in ob.state,name)

    def test_actual_model_and_retained_route_replay(self):
        for mode in ("packed_bmm","masked_linear","factored_bmm"):
            a=fixture().double();b=copy.deepcopy(a);set_mode(b,mode)
            pr=task(torch.tensor([[1,2,3,4],[4,3,2,1]]),"ar",2,41,3)
            v,ce,n=forward(a,pr);begin_activity(b);w,cf,m=forward(b,pr)
            self.assertEqual(n,m);torch.testing.assert_close(ce,cf,atol=2e-10,rtol=2e-9)
            v.backward();w.backward();finish_activity(b)
            for (name,p),(_,z) in zip(a.named_parameters(),b.named_parameters()):
                self.assertEqual(p.grad is None,z.grad is None,name)
                if p.grad is not None:torch.testing.assert_close(p.grad,z.grad,atol=2e-10,rtol=2e-9,msg=name)
            with torch.no_grad():
                j=len(b.blocks)-1;context=route_boundary(b,pr,prefix_state(b,pr,j))
                q=route_reweight(b,pr,context)
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(context[0][:4],q[:4])))
                self.assertFalse(hasattr(b.blocks[j].moe,"_active_fixed_ports"))

    def test_source_mixture_order(self):
        m=self.make();m._fixed_executor="packed_bmm"
        x=torch.zeros(2,12,dtype=torch.float64);ids=torch.tensor([[3,0],[1,2]])
        w=torch.tensor([[.4,.6],[.2,.8]],dtype=x.dtype);v=torch.randn(2,2,12,dtype=x.dtype)
        q=mix_selected(m,x,ids,w,v);m._fixed_executor="source"
        r=mix_selected(m,x,ids,w,v);torch.testing.assert_close(q,r,atol=0,rtol=0)

if __name__=="__main__":unittest.main()
