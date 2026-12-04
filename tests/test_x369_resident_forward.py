"""CPU algebra and ownership regressions; actual HIP replay is in native admission."""
import unittest
import torch
from models.history_orbit_moe import HistoryOrbitMoE
from models.x369_resident_forward import policy,ResidentRecurrence
from scripts.x369_temporal_credit import contract,TemporalCredit

class ResidentForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_collective_route_guard(self):
        from scripts.x369_geometric_learning import route_cell_equal
        rows=[(torch.tensor([[0,1]]),torch.zeros(1,4,12),torch.ones(1,4,12)) for _ in range(7)]
        self.assertTrue(route_cell_equal(rows,rows))
        altered=list(rows);altered[-1]=(torch.tensor([[1,0]]),*rows[-1][1:])
        self.assertFalse(route_cell_equal(rows,altered))
        altered[-1]=(rows[-1][0],rows[-1][1],torch.zeros_like(rows[-1][2]))
        self.assertFalse(route_cell_equal(rows,altered))
        self.assertFalse(route_cell_equal(rows,rows[:-1]))

    def test_policy_and_storage_identity(self):
        self.assertIsNone(policy({}))
        p=dict(kind="hip_graph_v1",reserved_cap_bytes=1024,tile_tokens=3)
        self.assertEqual(policy({"resident_forward":p}),p)
        for q in (dict(p,tile_tokens=0),dict(p,reserved_cap_bytes=-1),dict(p,kind="auto")):
            with self.assertRaises(ValueError):policy({"resident_forward":q})
        m=HistoryOrbitMoE(12,4,2,route_geometry="c2_c3_residual").eval()
        o=ResidentRecurrence(m,2,7,1024,3)
        x=torch.randn(2,3,12);h=torch.zeros(2,4,12)
        a=o.signature_for(x,h,"factored_bmm")
        with torch.no_grad():m.expert_bias.add_(1.)
        self.assertEqual(a,o.signature_for(x,h,"factored_bmm"))
        m.expert_bias=torch.nn.Parameter(m.expert_bias.clone())
        self.assertNotEqual(a,o.signature_for(x,h,"factored_bmm"))
        self.assertFalse(o.observed())
        m._selected_credit_observer=lambda *args:None
        self.assertTrue(o.observed());del m._selected_credit_observer
        with self.assertRaises(ValueError):ResidentRecurrence(m,2,7,1024,8)
        with self.assertRaises(ValueError):o.run(torch.zeros(2,7,12),h,False,"factored_bmm")

    def test_causal_credit_against_original_reverse_pass(self):
        torch.manual_seed(41)
        for K in (2,4):
            for B in (1,3):
                for T in (1,5,17):
                    for gamma in (0.,.25,.9,1.):
                        x=torch.randn(B,T,5,dtype=torch.float64)
                        z=torch.randn(K,B,T,7,dtype=x.dtype)
                        l=torch.randn(K,B,T,dtype=x.dtype)
                        for noise in (z,torch.cat((z[:K//2],-z[:K//2]))):
                            c=l-l.mean(0,keepdim=True);f=torch.zeros_like(c)
                            running=torch.zeros_like(c[...,0])
                            for t in range(T-1,-1,-1):
                                running=c[...,t]+gamma*running;f[...,t]=running
                            g=(f[...,None]*noise).mean(0)/.03
                            dw=torch.einsum("btd,bth->dh",g,x)/(B*T);db=g.mean((0,1))
                            for chunk in (1,3,8,T+1):
                                w,b,q=contract(x,noise,l,gamma,.03,chunk)
                                torch.testing.assert_close(w,dw,atol=2e-11,rtol=2e-11)
                                torch.testing.assert_close(b,db,atol=2e-11,rtol=2e-11)
                                self.assertEqual(q["credit_token_positions"],T)
                                self.assertFalse(q["credit_reverse_time_pass"])

    def test_credit_budget(self):
        with self.assertRaises(ValueError):
            TemporalCredit(4,2,7,5,gamma=.5,sigma=.1,device="cpu",dtype=torch.float64,max_state_bytes=1)

if __name__=="__main__":unittest.main()
