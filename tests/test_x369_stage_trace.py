"""Host-only tests for observational stage tracing."""
import contextlib,io,json,unittest
from unittest.mock import patch
from scripts import x369_stage_trace as t

class StageTrace(unittest.TestCase):
    def test_disabled_and_return_identity(self):
        out=io.StringIO();value=object()
        @t.traced("probe")
        def f():return value
        with patch.object(t,"_ENABLED",False),contextlib.redirect_stderr(out):
            with t.step_scope(5):self.assertIs(f(),value)
        self.assertEqual(out.getvalue(),"")

    def test_nested_and_exception(self):
        out=io.StringIO()
        with patch.object(t,"_ENABLED",True),contextlib.redirect_stderr(out):
            with t.step_scope(5),t.span("outer"):
                with self.assertRaisesRegex(ValueError,"original"):
                    with t.span("inner"):raise ValueError("original")
            t.mark("after","observed")
        rows=[json.loads(v) for v in out.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in rows],["begin","begin","error","end","observed"])
        self.assertEqual([r["step"] for r in rows],[5,5,5,5,None])
        self.assertEqual(rows[0]["span_id"],rows[3]["span_id"])
        self.assertEqual(rows[1]["span_id"],rows[2]["span_id"])
        self.assertEqual(rows[2]["error_type"],"ValueError")
        self.assertEqual([r["monotonic_ns"] for r in rows],sorted(r["monotonic_ns"] for r in rows))

if __name__=="__main__":unittest.main()
