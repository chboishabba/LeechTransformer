import copy,hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from scripts.x369_checkpoint_retention import retire,planned_payload_budget
from scripts.x369_geometric_p0 import chain
from scripts.x369_resume_parity import exact_tree,match_payloads
from scripts.x369_geometric_campaign import generation_jobs
from scripts.x369_gate_f_run import arm_specs
from scripts.x369_gate_f_compare import compare_reports,milestone_clock
from scripts.x369_process_owner_learning import durable_receipt
from scripts.x369_corpus_admission import strict_json,canonical_trace,trace_equal
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha

class GateFReadiness(unittest.TestCase):
    def test_trace_checkpoint_json_roundtrip(self):
        trace=[dict(step=1,shader_identities=({"sha256":"abc","local_size":(16,1,1)},))]
        receipt=json.loads(json.dumps(trace))
        self.assertNotEqual(trace,receipt)
        self.assertTrue(trace_equal(trace,receipt))
        self.assertEqual(canonical_trace(trace),receipt)
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/"state.pt"
            payload=dict(trace=canonical_trace(trace),model_state_dict={"w":torch.tensor([1.0])})
            torch.save(payload,cp)
            restored=torch.load(cp,map_location="cpu",weights_only=True)
            self.assertTrue(exact_tree(payload,restored))
            self.assertTrue(trace_equal(restored["trace"],receipt))
        for changed in ([dict(step=True,shader_identities=receipt[0]["shader_identities"])],
                        [dict(step=1,shader_identities=[{"sha256":"bad","local_size":[16,1,1]}])]):
            self.assertFalse(trace_equal(trace,changed))
        for invalid in ([{"x":float("nan")}],[{1:"bad"}],[{"x":{1,2}}]):
            with self.assertRaises(ValueError):canonical_trace(invalid)

    def fixture(self,root,rolling=True):
        reg=dict(spec={},schedule=[1,2,3,4],initial_model_sha256="initial",method="adamw")
        if rolling:reg["spec"]["checkpoint_retention"]=dict(kind="milestone_latest_v1",
            anchors=[2,4],reserve_bytes=0,max_checkpoint_bytes=10000)
        durable_receipt(root/"registration.json",reg)
        regsha=sha(root/"registration.json");prev="initial";trace=[]
        for step in reg["schedule"]:
            cp=root/f"step_{step:06d}.pt";cp.write_bytes(bytes([step])*100)
            trace=trace+[dict(step=step)]
            q=dict(registration_sha256=regsha,step=step,start_step=step-1,
                checkpoint_sha256=sha(cp),before_model_sha256=prev,model_sha256=str(step),trace=trace)
            durable_receipt(root/f"receipt_{step:06d}.json",q);prev=str(step)
        return reg

    def test_retention_chain_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reg=self.fixture(root)
            self.assertEqual(retire(root,reg,4,sha,strict_json,durable_receipt),[1,3])
            self.assertEqual(retire(root,reg,4,sha,strict_json,durable_receipt),[])
            metrics={};self.assertEqual(chain(root,reg,metrics)[0],4)
            self.assertEqual(metrics["checkpoint_hash_visits"],2)
            self.assertEqual(metrics["retired_payloads"],2)
            self.assertFalse(metrics["full_history_byte_audit"])
            self.assertEqual(len(list(root.glob("receipt_*.json"))),4)
            p=root/"retired_000001.json";original=p.read_bytes();q=strict_json(original)
            q["successor_step"]=2;p.write_text(json.dumps(q))
            with self.assertRaises(ValueError):chain(root,reg)
            p.write_bytes(original)
            cp=root/"step_000002.pt";cp.write_bytes(b"changed")
            with self.assertRaises(ValueError):chain(root,reg)

    def test_unmarked_and_latest_missing_fail(self):
        for rolling in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);reg=self.fixture(root,rolling)
                (root/"step_000001.pt").unlink()
                with self.assertRaises(ValueError):chain(root,reg)
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);reg=self.fixture(root,rolling)
                if rolling:retire(root,reg,4,sha,strict_json,durable_receipt)
                (root/"step_000004.pt").unlink()
                with self.assertRaises(ValueError):chain(root,reg)

    def test_marker_before_unlink_is_valid_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reg=self.fixture(root)
            from scripts.x369_checkpoint_retention import marker
            durable_receipt(root/"retired_000001.json",
                marker(root,1,4,sha(root/"registration.json"),sha,strict_json))
            self.assertEqual(chain(root,reg)[0],4)
            self.assertEqual(retire(root,reg,4,sha,strict_json,durable_receipt),[1,3])
            self.assertEqual(chain(root,reg)[0],4)

    def test_100_publications_bounded_live_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);anchors=[16,32,64,100]
            reg=dict(spec={"checkpoint_retention":dict(kind="milestone_latest_v1",
                anchors=anchors,reserve_bytes=0,max_checkpoint_bytes=10000)},
                schedule=list(range(1,101)),initial_model_sha256="initial",method="adamw")
            durable_receipt(root/"registration.json",reg);rh=sha(root/"registration.json")
            peak=0
            for t in reg["schedule"]:
                cp=root/f"step_{t:06d}.pt";cp.write_bytes(bytes([t])*100)
                durable_receipt(root/f"receipt_{t:06d}.json",dict(registration_sha256=rh,
                    step=t,start_step=t-1,checkpoint_sha256=sha(cp),
                    before_model_sha256="initial" if t==1 else str(t-1),model_sha256=str(t),
                    trace=[dict(step=j) for j in range(1,t+1)]))
                peak=max(peak,len(list(root.glob("step_*.pt"))))
                retire(root,reg,t,sha,strict_json,durable_receipt)
                m={};self.assertEqual(chain(root,reg,m)[0],t)
                self.assertEqual(m["checkpoint_hash_visits"],
                    sum(j<=t for j in anchors)+int(t not in anchors))
            self.assertEqual(len(list(root.glob("receipt_*.json"))),100)
            self.assertEqual(m["retired_payloads"],96)
            self.assertEqual(peak,5)

    def test_failed_attempts_paid_and_unclosed_clock_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"runtime").mkdir();arm="ar_adamw"
            reg=dict(schedule=[2,4],milestones=[0,4])
            arms={arm:dict(development=[dict(identity=dict(step=t,objective="ar")) for t in (0,4)],
                missing_generation=[],missing_assays=[])}
            events=[(0,"quality_eval_v2","complete",1),(2,"train","timeout",5),
                    (2,"train","complete",3),(4,"train","complete",4),(4,"quality_eval_v2","complete",2)]
            for i,(step,action,status,sec) in enumerate(events):
                q=dict(campaign_sha256="x",arm=arm,target_step=step,action=action)
                stem=root/"runtime"/f"attempt_{i:08d}"
                durable_receipt(Path(str(stem)+"_start.json"),q)
                durable_receipt(Path(str(stem)+"_finish.json"),dict(q,status=status,elapsed_seconds=sec))
            c=milestone_clock(root,"x",reg,arms)["arms"][arm]
            self.assertTrue(c[1]["complete"]);self.assertEqual(c[1]["observed_child_seconds"],15)
            self.assertEqual(c[1]["by_action"]["train"],12)
            (root/"runtime"/"attempt_00000003_finish.json").unlink()
            c=milestone_clock(root,"x",reg,arms)["arms"][arm]
            self.assertFalse(c[1]["complete"]);self.assertEqual(c[1]["unclosed_attempts"],1)

    def test_payload_bits_and_sampling(self):
        x=dict(model_state_dict={"x":torch.tensor([0.,-0.])},
            optimizer_state_dict={"step":torch.tensor(1.)},rng_state={"s":torch.arange(4)},
            config={"width":2},step=1,trace=[dict(step=1,row_indices=[0],target_tokens=2,seconds=1.)])
        y=copy.deepcopy(x);y["trace"][0]["seconds"]=10.
        self.assertTrue(all(match_payloads(x,y).values()))
        y["model_state_dict"]["x"][1]=0.
        self.assertFalse(match_payloads(x,y)["model_state_dict"])
        y=copy.deepcopy(x);y["trace"][0]["row_indices"]=[1]
        self.assertFalse(match_payloads(x,y)["sampler"])
        self.assertFalse(exact_tree(0.,-0.))

    def test_anchor_budget_and_coordinator(self):
        self.assertEqual(planned_payload_budget(3,2,100,40)["total_allowance_bytes"],940)
        v=arm_specs(dict(initialization="warm"),8,1000,256,100,40,euclidean=True)
        self.assertEqual(v["adamw"]["spec"]["campaign_milestones"],[64,128,256,512,1000])
        self.assertEqual(v["fisher_joint"]["spec"]["campaign_milestones"],[64,128,256])
        self.assertTrue(v["fisher_joint"]["spec"]["joint_secant"])
        self.assertEqual(v["adamw"]["spec"]["route_metric"],"source_euclidean")
        self.assertEqual(v["fisher_joint"]["spec"]["route_metric"],"fisher384")

    def test_long_generation_separate(self):
        p=dict(prompts=["story"],max_tokens=8,ordinary="cached",fibre=["stream","stream_fibre_radix"],
            long_steps=[0,64],long_decode="stream",long_max_tokens=64)
        self.assertEqual(len(list(generation_jobs(p,"ar_adamw",32))),1)
        rows=list(generation_jobs(p,"ar_adamw",64))
        self.assertEqual([r[3] for r in rows],[8,64])
        self.assertEqual(len({r[4] for r in rows}),2)

    def test_matched_report_and_clock_scope(self):
        def report_fixture(end):
            arm="ar_adamw"
            return dict(heldout_opened=False,match_identity={arm:dict(start=0,initial_attention="kv",
                initial_model_sha256="same",comparison_policy={"method":"adamw"})},
                campaign=dict(milestones=[0,64]+([end] if end!=64 else []),quality_version=2),
                language_quality={"curves":{arm:[
                    dict(step=0,dev_target_tokens=10,dev_ce_nats=3.,segment_target_tokens=0,ce_reduction_from_baseline=0.),
                    dict(step=64,dev_target_tokens=10,dev_ce_nats=2.8,segment_target_tokens=100,ce_reduction_from_baseline=.2)]}},
                milestone_clock={"arms":{arm:[dict(step=0,complete=True,observed_child_seconds=1.),
                    dict(step=64,complete=True,observed_child_seconds=10.)]}})
        a,b=report_fixture(64),report_fixture(128)
        q=compare_reports([("a",a,"ar_adamw"),("b",b,"ar_adamw")])
        self.assertFalse(q["same_assay_clock_policy"])
        self.assertTrue(q["matched_exposure"][-1]["same_assay_policy_through_step"])
        self.assertEqual(q["first_observed_threshold"]["a"]["step"],64)
        b["match_identity"]["ar_adamw"]["initial_model_sha256"]="different"
        with self.assertRaises(ValueError):compare_reports([("a",a,"ar_adamw"),("b",b,"ar_adamw")])

    def test_gate_f_round_print_has_no_flush_in_json_dumps(self):
        import ast
        src=Path(__file__).resolve().parents[1]/"scripts"/"x369_gate_f_run.py"
        tree=ast.parse(src.read_text(),filename=str(src))
        for node in ast.walk(tree):
            if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                    and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=="json" and node.func.attr=="dumps"):
                kw={k.arg for k in node.keywords}
                self.assertNotIn("flush",kw,f"flush passed to json.dumps at line {node.lineno}")

if __name__=="__main__":unittest.main()
