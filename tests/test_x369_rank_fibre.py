import unittest
import torch
from models.model import LeechConfig,LeechAttention
from models.x369_rank_fibre import fit_basis,RankFibre

class RankFibreTest(unittest.TestCase):
    def test_known_joint_rowspace(self):
        W=torch.zeros(48,24,dtype=torch.float64);W[:,0]=torch.arange(48);W[:,2]=1
        U=fit_basis(W,2)
        torch.testing.assert_close(W@U.T@U,W,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(U@U.T,torch.eye(2,dtype=W.dtype),rtol=1e-12,atol=1e-12)
    def test_full_rank_original_fibre(self):
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        x=torch.randn(1,5,24,dtype=torch.float64)
        with torch.no_grad():
            ref,_=a(x,use_cache=True);o=RankFibre(a,24)
            y,p=o.forward(a,x[:,:2],None,True,None)
            z,q=o.forward(a,x[:,2:],p,True,None)
            torch.testing.assert_close(torch.cat((y,z),1),ref,atol=1e-12,rtol=1e-12)
            self.assertEqual(q.x.shape,(1,5,24))
