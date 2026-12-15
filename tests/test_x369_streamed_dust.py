"""Source regression only; native Vulkan admission is a separate actual GPU child."""
import unittest
import torch
from tests.test_x369_geometric_p0 import fixture
from scripts.compare_c2_forward_only_optimizer import target_readout,batch_loss,probe_source_future
from scripts.x369_streamed_dust import streamed_credit
from models.x369_spv_recurrence import layout

class StreamedDust(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_complete_population_matches_original(self):
        m=fixture().double().eval();linear=target_readout(m,0)
        ids=torch.tensor([[1,2,3,4,5],[5,4,3,2,1]])
        K,B,T,D=4,ids.shape[0],ids.shape[1]-1,linear.out_features
        torch.manual_seed(42)
        z=torch.randn(K//2,B,T,D,dtype=linear.weight.dtype);z=torch.cat((z,-z),0)
        captured=[];noise=[None]
        def pre(_m,args):
            if not captured:captured.append(args[0].detach().clone())
        def post(_m,args,out):
            return out if noise[0] is None else out+noise[0]*.03
        h=linear.register_forward_pre_hook(pre);g=linear.register_forward_hook(post)
        try:
            base=batch_loss(m,ids);losses=[]
            for k in range(K):
                noise[0]=torch.cat((z[k],torch.zeros_like(z[k,:,:1])),1)
                losses.append(batch_loss(m,ids))
        finally:h.remove();g.remove()
        l=torch.stack(losses);x=captured[0][:,:-1]
        for gamma in (0.,.75,1.):
            f=probe_source_future(l-l.mean(0,keepdim=True),gamma)
            grad=(f[...,None]*z).mean(0)/.03
            dw=torch.einsum("btd,bth->dh",grad,x)/(B*T);db=grad.mean((0,1))
            for tile in (1,2,3,T):
                obs=[]
                w,b,q=streamed_credit(m,linear,ids,k=K,gamma=gamma,sigma=.03,
                    tile=tile,generator=None,antithetic=True,max_state_bytes=64*1024**2,
                    max_cache_bytes=64*1024**2,probes=z,
                    observe=lambda a,n,loss:obs.append(loss.clone()))
                actual=torch.cat(obs,2)
                torch.testing.assert_close(actual,torch.cat((base[None],l),0),rtol=2e-8,atol=2e-9)
                torch.testing.assert_close(w,dw,rtol=2e-8,atol=2e-9)
                torch.testing.assert_close(b,db,rtol=2e-8,atol=2e-9)
                self.assertEqual(q["probe_target_token_evaluations"],(K+1)*B*T)
                self.assertEqual(q["backward_calls"],0)
                self.assertFalse(q["attention_reset"])
        with self.assertRaises(ValueError):
            streamed_credit(m,linear,ids,k=K,gamma=.75,sigma=.03,tile=2,generator=None,
                antithetic=True,max_state_bytes=1,max_cache_bytes=64*1024**2,probes=z)

    def test_shader_domain_actual_source(self):
        m=fixture().eval()
        for b in m.blocks:
            D,E,K,W,R,cap=layout(b.moe)
            self.assertEqual(D,24);self.assertEqual(E,2);self.assertEqual(K,2)
            self.assertEqual(W,12)
            b.moe.route_probe_action="c3_relative_shift"
            with self.assertRaises(ValueError):layout(b.moe)

if __name__=="__main__":unittest.main()
