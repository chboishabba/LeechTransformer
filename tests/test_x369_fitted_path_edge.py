"""Regression for source edge sidecar; not fitted-model acceptance."""
import copy
import json
import unittest
import torch
from models.x369_fitted_path_edge import tensor_path,reopen_tensor,acquire_edge,observed_port
from scripts.x369_r4_execution_device import bitwise_equal

class FittedPathEdge(unittest.TestCase):
    def test_dyadic_bytes_and_refusals(self):
        for dtype in (torch.float32,torch.float64):
            f=torch.finfo(dtype)
            t=torch.tensor([0.,-0.,f.max,-f.max,f.tiny,.125,-1.5]+[0.]*26,dtype=dtype)
            t[0]=torch.nextafter(torch.tensor(0.,dtype=dtype),torch.tensor(1.,dtype=dtype))
            p=json.loads(json.dumps(tensor_path(t)))
            self.assertTrue(bitwise_equal(t,reopen_tensor(p)))
        p=tensor_path(torch.tensor([1.,-0.,-2.]))
        for key,v in (("denominator",3),("negative_zero",[0]),("planes",[[[8,8]]]),
                      ("shape",[4]),("planes",list(p["planes"])+[((0,0),)])):
            b=copy.deepcopy(p);b[key]=v
            with self.assertRaises(ValueError):reopen_tensor(b)

    def test_actual_selected_ports(self):
        from models.history_orbit_moe import HistoryOrbitMoE
        m=HistoryOrbitMoE(d_model=6,num_experts=4,top_k=2,route_geometry="c2_c3_residual").double().eval()
        with torch.no_grad():
            for p in m.parameters():p.zero_()
            m.expert_bias.copy_(torch.tensor([3.,2.,1.,0.],dtype=torch.float64))
            m.orientation.weight[0,0]=1
            for e in range(4):
                m.experts[e][2].bias.fill_(.125*(e+1))
                m.transitions[e].bias.fill_(.5*(e+1))
        m.history_cap=.25
        x=torch.tensor([[1.,-.25,0.,0.,0.,0.]],dtype=torch.float64)
        h=torch.arange(24,dtype=torch.float64).reshape(1,4,6)/8
        edge=json.loads(json.dumps(acquire_edge(m,x,h)))
        self.assertEqual(edge["ids"],[0,1])
        self.assertEqual(edge["inactive"],[2,3])
        for slot,p in enumerate(edge["ports"]):
            out,nxt=observed_port(edge,slot,p["expert"],edge["paths"]["x"],p["history"],p["orientation"])
            self.assertTrue(bitwise_equal(reopen_tensor(out),reopen_tensor(edge["paths"]["selected_output"])[:,slot]))
            self.assertTrue(bitwise_equal(reopen_tensor(nxt),reopen_tensor(edge["paths"]["next_history"])[:,p["expert"]]))
            with self.assertRaises(ValueError):
                observed_port(edge,slot,p["expert"],edge["paths"]["x"],p["history"],-p["orientation"])
        self.assertTrue(bitwise_equal(reopen_tensor(edge["paths"]["next_history"])[:,2:],h[:,2:]))
        with torch.no_grad():m.expert_bias.zero_()
        with self.assertRaises(RuntimeError):acquire_edge(m,x,h)

if __name__=="__main__":unittest.main()
