import unittest
from types import SimpleNamespace
from scripts.run_x369_ordinary_r4 import registration
class RouteRegistration(unittest.TestCase):
    def test_fixed(self):
        a=SimpleNamespace(source_head="h",teacher_sha256="t",config_sha256=None,
            train_ids_sha256="x",dev_ids_sha256="y",lr=.001,clip=1.,steps=25,chunk_steps=10)
        r=registration(a)
        self.assertEqual(r["schedule"],[10,20,25])
        self.assertEqual(len(r["arms"])*len(r["seeds"]),9)
        self.assertFalse(r["release_admitted"])
