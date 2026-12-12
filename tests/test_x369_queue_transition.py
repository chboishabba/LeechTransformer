"""CPU-only exact transition policy rejection controls."""
import copy,unittest
from pathlib import Path
from scripts.x369_queue_transition import *
class Transition(unittest.TestCase):
    def setUp(self):
        self.old=dict(source_head=ORIGINAL,batch=64,recurrent_executor="factored_bmm",min_training_tok_s=900,
            seed=42,steps=256,chunk_steps=8,initialization="warm",learning_rate=.01,
            tokenizer={"path":"/tok","sha256":"a"},train_ids={"path":"/train","sha256":"b"},
            dev_ids={"path":"/dev","sha256":"c"},teacher={"path":"/old","sha256":"d"},
            spv_forward=dict(kind="resident_ar_consumer_cut_v2",core_head=OLD_CORE,core_root="/oldcore",
                tile_tokens=16,port_mode="parallel2",device_index=0,allocation_bytes=100,combined_budget_bytes=200))
        self.new=construct_spec(self.old,"new",{},Path("/parent"),
            dict(run="/parent",step=8,registration_sha256="r",receipt_sha256="q"),
            Path("/oldspec"),"s","/core","uninterrupted")
    def test_both_arms(self):
        validate_spec(self.old,self.new)
        s=copy.deepcopy(self.new);s["queue_transition"]["variant"]="split";s["chunk_steps"]=4
        validate_spec(self.old,s)
    def test_cache_core_only_in_persistent_authority(self):
        s=copy.deepcopy(self.new);s["spv_forward"]["core_head"]=PERSISTENT_CACHE_CORE
        validate_spec(self.old,s,persistent=True)
        with self.assertRaises(ValueError):validate_spec(self.old,s)
        with self.assertRaises(ValueError):validate_spec(self.old,self.new,persistent=True)
    def test_rejects_changed_settings(self):
        for key,value in (("batch",32),("steps",64),("seed",43),("learning_rate",.02),
                          ("min_training_tok_s",0),("unreviewed",True),("chunk_steps",16)):
            s=copy.deepcopy(self.new);s[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,s)
    def test_rejects_backend_and_parent_tamper(self):
        for key,value in (("tile_tokens",8),("port_mode","serial"),("core_head",OLD_CORE),("allocation_bytes",101)):
            s=copy.deepcopy(self.new);s["spv_forward"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,s)
        for key,value in (("step",0),("run","/other")):
            s=copy.deepcopy(self.new);s["continuation"][key]=value
            with self.assertRaises(ValueError):validate_spec(self.old,s)
        s=copy.deepcopy(self.new);s["train_ids"]["sha256"]="other"
        with self.assertRaises(ValueError):validate_spec(self.old,s)
    def test_source_delta(self):
        old=dict(head=ORIGINAL,files={k:"old" for k in CHANGED}|{"models/model.py":"stable"})
        src=dict(head="new",files={k:"new" for k in CHANGED|ADDED}|{"models/model.py":"stable"})
        check_source_delta(old,src)
        src["files"]["models/model.py"]="bad"
        with self.assertRaises(ValueError):check_source_delta(old,src)

    def test_stability_only_exact_twelve(self):
        s=construct_spec(self.old,"new",{},Path("/parent"),self.new["continuation"],Path("/oldspec"),"s","/core","uninterrupted",persistent=True,stability=True)
        validate_spec(self.old,s,persistent=True)
        with self.assertRaises(ValueError):validate_spec(self.old,s)
        for key,val in (("steps",64),("chunk_steps",8),("min_training_tok_s",0),("batch",32)):
            bad=copy.deepcopy(s);bad[key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,bad,persistent=True)

    def test_stability_only_exact_sixteen(self):
        s=construct_spec(self.old,"new",{},Path("/parent"),self.new["continuation"],Path("/oldspec"),"s","/core","uninterrupted",persistent=True,stability=16)
        self.assertEqual((s["steps"],s["chunk_steps"]),(24,16))
        validate_spec(self.old,s,persistent=True)
        with self.assertRaises(ValueError):validate_spec(self.old,s)
        for key,val in (("steps",20),("steps",64),("chunk_steps",12),("min_training_tok_s",0),("batch",32)):
            bad=copy.deepcopy(s);bad[key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,bad,persistent=True)
        bad=copy.deepcopy(s);bad["queue_transition"]["schema"]="x369.step8-stability-transition.v1"
        with self.assertRaises(ValueError):validate_spec(self.old,bad,persistent=True)

    def test_stability_only_exact_five_minute_scope(self):
        s=construct_spec(self.old,"new",{},Path("/parent"),self.new["continuation"],Path("/oldspec"),"s","/core","uninterrupted",persistent=True,stability=88)
        self.assertEqual((s["steps"],s["chunk_steps"]),(96,88))
        validate_spec(self.old,s,persistent=True)
        with self.assertRaises(ValueError):validate_spec(self.old,s)
        for key,val in (("steps",64),("steps",97),("chunk_steps",8),("min_training_tok_s",0),("batch",32)):
            bad=copy.deepcopy(s);bad[key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,bad,persistent=True)

    def test_both_incident_boots_refused(self):
        self.assertTrue(failed_boot(FAILED_BOOT))
        self.assertTrue(failed_boot("2708a364-abcd"))
        self.assertFalse(failed_boot("another-boot"))
