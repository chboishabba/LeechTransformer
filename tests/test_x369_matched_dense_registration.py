import unittest
from types import SimpleNamespace
from scripts.run_x369_matched_dense_corpus import registration
class DenseRegistration(unittest.TestCase):
    def test_scope(self):
        a=SimpleNamespace(source_head="h",teacher_sha256="t",config_sha256=None,
            train_ids_sha256="i",steps=30,chunk_steps=20,batch=2,
            learning_rate=.001,grad_clip=1.,geometry_weight=.01)
        r=registration(a)
        self.assertEqual(r["schedule"],[20,30])
        self.assertEqual(len(r["arms"])*len(r["seeds"]),12)
        self.assertFalse(r["heldout_selection"])
