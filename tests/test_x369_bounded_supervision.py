"""CPU-only regression sources; no GPU or physical recovery qualification."""
import subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from scripts.x369_device_lease import Lease,terminate_bounded
from scripts.x369_runtime_metrics import ChildMonitor

class BoundedSupervision(unittest.TestCase):
    def test_unreaped_child_keeps_independent_latch(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            p=Mock(pid=123)
            p.poll.return_value=None
            p.wait.side_effect=subprocess.TimeoutExpired("child",2)
            with patch("scripts.x369_device_lease.local_lease",return_value=lease):
                with self.assertRaises(subprocess.TimeoutExpired):
                    terminate_bounded(p,(None,"cursor"))
            p.wait.assert_called_once_with(timeout=2.0)
            p.kill.assert_called_once()
            self.assertEqual(len(list(lease.root.glob("supervisor-fault-*.json"))),1)
            with self.assertRaisesRegex(ValueError,"supervisor fault"):
                lease.check()
    def test_already_exited_child_is_not_signalled(self):
        p=Mock();p.poll.return_value=0
        terminate_bounded(p,(None,"cursor"))
        p.kill.assert_not_called();p.wait.assert_not_called()
    def test_monitor_join_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            monitor=ChildMonitor(123,sysroot=Path(tmp),procroot=Path(tmp))
            monitor.thread=Mock();monitor.thread.is_alive.return_value=True
            q=monitor.finish()
            monitor.thread.join.assert_called_once_with(timeout=1.0)
            self.assertFalse(q["observation_complete"])
            self.assertTrue(q["monitor_join_timeout"])

if __name__=="__main__":unittest.main()
