import math,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import torch
from scripts.x369_runtime_metrics import quality_metrics,quality_join,DecodeClock,ChildMonitor,retention_delta

class RuntimeMetrics(unittest.TestCase):
    def test_calibration_joins_token_mass_not_shard_ece(self):
        z=torch.tensor([[3.,0.,0.,0.,0.,0.],[3.,0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,3.]],dtype=torch.float64)
        y=torch.tensor([0,1,5])
        def part(z,y):
            return dict(quality_metrics(z,y),target_tokens=len(y),top1_correct=int((z.argmax(-1)==y).sum()))
        a=quality_join([part(z[:1],y[:1]),part(z[1:],y[1:])]);b=quality_join([part(z,y)])
        self.assertEqual(a["calibration_count"],b["calibration_count"])
        self.assertEqual(a["calibration_correct"],b["calibration_correct"])
        self.assertAlmostEqual(a["expected_calibration_error"],b["expected_calibration_error"])
        self.assertAlmostEqual(a["expected_calibration_error"],abs(2/3-math.exp(3)/(math.exp(3)+5)))
        self.assertEqual(a["mean_top1_confidence"],b["mean_top1_confidence"])
    def test_latency_eos_not_token(self):
        with patch("scripts.x369_runtime_metrics.time.perf_counter",side_effect=[10.,11.,11.25,12.]):
            c=DecodeClock();c.decision(True);c.decision(True);c.decision(False)
        q=c.receipt();self.assertEqual(q["time_to_first_token_seconds"],1.)
        self.assertEqual(q["emitted_intertoken_seconds"]["p95"],.25)
        self.assertEqual(q["decision_count"],3);self.assertEqual(q["emitted_tokens"],2)
    def test_missing_power_stays_missing(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);sys=root/"drm";sys.mkdir();proc=root/"proc";proc.mkdir()
            p=proc/"42";p.mkdir();(p/"status").write_text("VmRSS:  123 kB\nVmHWM:  456 kB\n")
            c=ChildMonitor(42,sysroot=sys,procroot=proc);c.sample();c.start();q=c.finish()
            self.assertEqual(q["child_rss_peak_sampled_bytes"],123*1024)
            self.assertEqual(q["child_hwm_peak_observed_bytes"],456*1024)
            self.assertIsNone(q["device_energy_sampled_estimate_joules"])
            self.assertFalse(q["process_energy_attributed"])
    def fake_card(self,sys,card="card1"):
        dev=sys/card/"device";hw=dev/"hwmon"/"hwmon3"
        hw.mkdir(parents=True);(dev/"vendor").write_text("0x1002")
        return hw

    def test_polaris_input_power_and_sampled_energy(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);hw=self.fake_card(root)
            power=hw/"power1_input";power.write_text("45199000")
            (hw/"power1_label").write_text("PPT")
            c=ChildMonitor(42,sysroot=root,procroot=root/"proc")
            self.assertEqual(c.power_path,power)
            with patch("scripts.x369_runtime_metrics.time.monotonic",side_effect=[10.,10.5,11.]):
                c.sample();power.write_text("50000000");c.sample()
                power.write_text("40000000");c.sample()
            # Finish without introducing real-time thread samples.
            c.thread=Mock();c.thread.is_alive.return_value=False
            q=c.finish()
            c.thread.join.assert_called_once_with(timeout=1.0)
            c.thread.is_alive.assert_called_once_with()
            self.assertTrue(q["observation_complete"])
            self.assertEqual(q["power_sensor_kind"],"instantaneous_input")
            self.assertEqual(q["device_power_samples"],3)
            self.assertAlmostEqual(q["device_power_sampled_span_seconds"],1.)
            self.assertAlmostEqual(q["device_energy_sampled_estimate_joules"],46.29975)
            self.assertAlmostEqual(q["device_power_mean_watts"],46.29975)
            self.assertFalse(q["process_energy_attributed"])
            self.assertFalse(q["energy_full_interval_measured"])

    def test_average_preferred_and_ambiguity_not_guessed(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);hw=self.fake_card(root)
            (hw/"power1_input").write_text("45000000")
            avg=hw/"power1_average";avg.write_text("40000000")
            self.assertEqual(ChildMonitor(42,sysroot=root).power_path,avg)
            other=hw.parent/"hwmon4";other.mkdir()
            (other/"power1_average").write_text("30000000")
            self.assertIsNone(ChildMonitor(42,sysroot=root).power_path)
            avg.unlink();(other/"power1_average").unlink()
            (other/"power1_input").write_text("30000000")
            self.assertIsNone(ChildMonitor(42,sysroot=root).power_path)
            (other/"power1_input").unlink()
            self.fake_card(root,"card2")
            self.assertIsNone(ChildMonitor(42,sysroot=root).power_path)

    def test_invalid_and_single_power_read_no_energy(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);hw=self.fake_card(root);p=hw/"power1_input"
            p.write_text("-1");c=ChildMonitor(42,sysroot=root,procroot=root/"proc")
            c.sample();p.write_text("invalid");c.sample()
            p.write_text("0");c.sample()
            c.thread=Mock();c.thread.is_alive.return_value=False
            q=c.finish();self.assertEqual(q["device_power_samples"],1)
            c.thread.join.assert_called_once_with(timeout=1.0)
            c.thread.is_alive.assert_called_once_with()
            self.assertTrue(q["observation_complete"])
            self.assertIsNone(q["device_energy_sampled_estimate_joules"])
            self.assertIsNone(q["device_power_mean_watts"])

    def test_retention_best_prior_and_baseline(self):
        p=[dict(identity=dict(step=i,ids_sha256="fixture"),target_tokens=10,ce_nats=ce,top1_accuracy=a)
            for i,(ce,a) in enumerate([(3.,.2),(2.,.5),(2.5,.3)])]
        q=retention_delta(p)
        self.assertEqual(q[-1]["ce_change_from_first"],-.5)
        self.assertEqual(q[-1]["ce_forgetting_from_best_prior"],.5)
        self.assertAlmostEqual(q[-1]["top1_forgetting_from_best_prior"],.2)

if __name__=="__main__":unittest.main()
