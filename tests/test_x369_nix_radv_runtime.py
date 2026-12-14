"""CPU-only closure policy controls; no GPU or native library loads."""
import unittest
from scripts.x369_nix_radv_runtime import mapping_policy,store_member

class NixRadvRuntime(unittest.TestCase):
    def setUp(self):
        self.root="/nix/store/"+"a"*32+"-mesa"
        self.llvm="/nix/store/"+"b"*32+"-llvm"
        self.loader="/nix/store/"+"c"*32+"-loader"
        self.d=self.root+"/lib/libvulkan_radeon.so"
        self.l=self.loader+"/lib/libvulkan.so.1.4"
        self.x=self.llvm+"/lib/libLLVM.so.21"
        self.doc=dict(store_paths=[self.root,self.llvm,self.loader],driver=self.d,
                      loader=self.l,linked_dependencies=[self.x])
    def test_exact_mappings(self):
        self.assertTrue(mapping_policy([self.d,self.l,self.x],self.doc,driver_required=True)["driver_loaded"])
        self.assertFalse(mapping_policy([self.l],self.doc,driver_required=False)["driver_loaded"])
    def test_mixed_host_llvm_rejected(self):
        for paths in ([self.d,self.l,"/usr/lib/libLLVM.so.23.1"],
                      [self.d,self.l], [self.d,self.x],
                      [self.d,self.l,self.x,self.llvm+"/lib/libLLVM.so.23.1"],
                      [self.d,self.l,self.x,"/usr/lib/libdrm.so.2"]):
            with self.assertRaises(ValueError):mapping_policy(paths,self.doc,driver_required=True)
    def test_prefix_is_not_membership(self):
        self.assertFalse(store_member(self.root+"-other/lib/x.so",[self.root]))
        self.assertTrue(store_member(self.d,[self.root]))
