"""Real CPU subprocess group controls; no GPU, no real device lease."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from scripts.x369_group_supervision import (group_alive,group_identity,
    supervised_group_run)

class Token:
    def __init__(self,root):
        self.lease=SimpleNamespace(root=root,device="fixture",boot_id="fixture")
        self.guard=(root/"guard").open("a");self.group_observation=None
    def __getitem__(self,i):return ("previous","cursor")[i]
    def __enter__(self):return self
    def __exit__(self,*exc):self.guard.close()

class GroupSupervision(unittest.TestCase):
    def test_joined_real_descendant(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);t=Token(root);seen=[]
            script="""import os,subprocess,sys
fd=int(os.environ['X369_GROUP_SUPERVISOR_FD'])
assert os.getpid()==os.getsid(0)==os.getpgrp()
subprocess.run([sys.executable,'-c','import os,sys; assert os.getpgrp()==os.getsid(0)==int(sys.argv[1]); os.fstat(int(sys.argv[2]))',str(os.getpid()),str(fd)],pass_fds=(fd,),check=True)
"""
            with patch("scripts.x369_group_supervision.begin_supervision",return_value=t),patch(
                "scripts.x369_group_supervision.end_supervision",side_effect=lambda pid,rc,token:seen.append((pid,rc,token.group_observation))):
                supervised_group_run([sys.executable,"-c",script],cwd=root,timeout=5)
            self.assertEqual(len(seen),1);self.assertEqual(seen[0][1],0)
            self.assertTrue(seen[0][2]["group_absent"]);self.assertFalse(seen[0][2]["abnormal"])
            self.assertFalse(list(root.glob("supervisor-fault-*.json")))
    def test_timeout_latches_before_group_signal(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);t=Token(root);seen=[]
            real=os.killpg
            def checked(pgid,sig):
                if sig:
                    self.assertTrue(list(root.glob("supervisor-fault-*.json")));seen.append(sig)
                return real(pgid,sig)
            with patch("scripts.x369_group_supervision.begin_supervision",return_value=t),patch(
                "scripts.x369_group_supervision.end_supervision"),patch("scripts.x369_group_supervision.os.killpg",side_effect=checked):
                with self.assertRaises(subprocess.TimeoutExpired):
                    supervised_group_run([sys.executable,"-c","import time;time.sleep(20)"],cwd=root,timeout=.15)
            self.assertTrue(seen);self.assertTrue(list(root.glob("supervisor-fault-*.json")))
            self.assertTrue(t.group_observation["group_absent"])
            self.assertTrue(t.group_observation["abnormal"])
    def test_long_wait_requires_exact_profile(self):
        import json
        from scripts.x369_group_supervision import group_wait_limit
        from scripts.x369_queue_transition import sha
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            spec=root/"uninterrupted.json"
            spec.write_text(json.dumps(dict(steps=96,chunk_steps=88,queue_transition=dict(schema="x369.step8-stability5m-transition.v1"))))
            plan=root/"plan.json"
            plan.write_text(json.dumps(dict(schema="x369.step8-stability5m-plan.v1",steps=[8,96],specs={"uninterrupted":sha(spec)})))
            cmd=[sys.executable,"-m","scripts.x369_persistent_owner","--root",str(root),"--phase","uninterrupted"]
            with patch.dict(os.environ,{"X369_TRANSITION_PLAN_SHA":sha(plan)}):
                self.assertEqual(group_wait_limit(cmd,cwd=root,timeout=420),420)
                for seconds in (91,419,421,900):
                    with self.assertRaises(ValueError):group_wait_limit(cmd,cwd=root,timeout=seconds)
                with self.assertRaises(ValueError):group_wait_limit(cmd[:-1]+["spv_local"],cwd=root,timeout=420)
                spec.write_text("{}")
                with self.assertRaises((ValueError,KeyError)):group_wait_limit(cmd,cwd=root,timeout=420)
            self.assertEqual(group_wait_limit(["ordinary"],cwd=root,timeout=90),90)

    def test_no_signal_own_group(self):
        with self.assertRaises(ValueError):group_alive(os.getpgrp())
