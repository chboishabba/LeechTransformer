import itertools
import unittest
import torch
from models.x369_path_cut import energy,minimize_path,path_candidate

class PathCutTest(unittest.TestCase):
    def test_exact_small_path_minimum(self):
        rng=torch.Generator().manual_seed(369)
        for n in range(1,7):
            d=torch.rand(3,n,generator=rng,dtype=torch.float64)
            c=torch.rand(3,n,generator=rng,dtype=d.dtype)
            e=torch.rand(3,n,generator=rng,dtype=d.dtype)
            for cap in range(n+1):
                lo=torch.tensor([0,cap//2,cap])
                x=minimize_path(d,c,e,cap,lo)
                self.assertTrue(bool(((x.sum(-1)>=lo)&(x.sum(-1)<=cap)).all()))
                for h in range(3):
                    bank=torch.tensor([b for b in itertools.product((False,True),repeat=n) if lo[h]<=sum(b)<=cap])
                    m=energy(d[h:h+1].expand(len(bank),-1),c[h:h+1].expand(len(bank),-1),e[h:h+1].expand(len(bank),-1),bank).min()
                    torch.testing.assert_close(energy(d[h:h+1],c[h:h+1],e[h:h+1],x[h:h+1])[0],m)
    def test_graph_can_choose_connected_paid_support(self):
        d=torch.tensor([[0.,4.,0.,4.]],dtype=torch.float64)
        order=torch.tensor([[1,3,0,2]])
        count=torch.tensor([1]);z=torch.zeros(5,3);s=torch.zeros(1,5)
        # Baseline opens site 1; the current-adjacent site 3 pays the same debt.
        idx,k,q=path_candidate(d,torch.tensor([4.]),s,z,order,count,1,2.,0.)
        self.assertEqual(k.item(),1)
        self.assertLessEqual(d[0,idx[0,1:]].sum().item(),4.)
        self.assertEqual(q["chosen"],1)
        self.assertLess(q["chosen_edges"],q["baseline_edges"])
    def test_no_unpaid_graph_promotion(self):
        d=torch.tensor([[9.,0.,0.,8.]])
        idx,k,q=path_candidate(d,torch.tensor([0.]),torch.zeros(1,5),torch.zeros(5,2),
            torch.tensor([[0,3,1,2]]),torch.tensor([2]),2,100.,0.)
        self.assertEqual(k.item(),2)
        self.assertEqual(set(idx[0,:2].tolist()),{0,3})
        self.assertEqual(q["chosen"],0)
