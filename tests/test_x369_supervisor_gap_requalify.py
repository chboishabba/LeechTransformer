"""CPU-only checks of the observation-gap recovery predicate."""
import unittest
from unittest.mock import patch
from scripts import x369_supervisor_gap_requalify as q


def sample(phase,t,c,d):
    return dict(phase=phase,monotonic_ns=t,counters={"client":c},delta_gfx_ns=d,
                session="s",pid="p",generation="g",device="gpu",counter_reader="direct")


def report(rows):
    return dict(schema="x369.display-progress.v1",device="gpu",
                physical_retirement_certified=False,samples=rows)


class SupervisorGap(unittest.TestCase):
    def test_initial_gap(self):
        rows=[sample("before",1,0,0),sample("before",2,1,1),
              sample("during",16_000_000_000,2,1),sample("after",17_000_000_000,3,1)]
        last,gap=q.display_gap(report(rows),"gpu",{"monotonic_ns":10})
        self.assertEqual(gap,(2,16_000_000_000))
        self.assertEqual(last,rows[-1])
        for i,key,value in ((2,"phase","after"),(2,"monotonic_ns",3),
                            (2,"generation","other"),(2,"delta_gfx_ns",999)):
            bad=[dict(r) for r in rows];bad[i][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                q.display_gap(report(bad),"gpu",{"monotonic_ns":10})
        with self.assertRaises(ValueError):
            q.display_gap(report(rows),"gpu",{"monotonic_ns":18_000_000_000})

    def test_journal_cursor_and_boot(self):
        rows=[{"__CURSOR":"a","_BOOT_ID":"boot"},{"__CURSOR":"b","_BOOT_ID":"boot"}]
        base=dict(complete=True,cursor="a",end_cursor="b",fault_lines=[],records=rows)
        with patch.object(q.lease,"kernel_since",return_value=dict(base)):
            j,r=q.journal_check("a","boot")
            self.assertEqual(j["end_cursor"],"b")
            self.assertEqual(r,rows)
        for changes in (dict(complete=False),dict(fault_lines=["fault"]),
                        dict(end_cursor="c"),dict(records=[dict(rows[0],_BOOT_ID="other"),rows[1]])):
            with patch.object(q.lease,"kernel_since",return_value=dict(base,**changes)):
                with self.assertRaises(ValueError):q.journal_check("a","boot")

    def test_acknowledgement_precedes_access(self):
        with self.assertRaisesRegex(ValueError,"acknowledgement"):
            q.requalify(None,None,None)


if __name__ == "__main__":
    unittest.main()
