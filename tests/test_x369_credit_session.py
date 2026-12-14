"""Host transport controls; synthetic CPU child, not native/GPU acceptance."""
import sys
import unittest
from scripts.x369_credit_session import CreditSession

READY='{"schema":"x369.credit-session.v1","start":1,"cap":3}'
DONE='{"schema":"x369.credit-session-finished.v1","cursor":3}'

class CreditSessionTest(unittest.TestCase):
    def session(self,code,timeout=2):
        return CreditSession([sys.executable,"-u","-c",code],1,3,timeout=timeout)

    def test_protocol_preserves_exact_bytes(self):
        # Build the fixture with repr to avoid escaping JSON in the child.
        code="import sys\nprint("+repr(READY)+")\nfor line in sys.stdin:\n if line=='plan\\n': print("+repr('{ "a": 2 }')+")\n elif line=='merge\\n': print('{}')\n else: print("+repr(DONE)+"); break"
        with self.session(code) as s:
            self.assertEqual(s.request("plan"),b'{ "a": 2 }\n')
            self.assertEqual(s.request("merge"),b'{}\n')
            s.finish(3)

    def test_bad_ready_and_cursor(self):
        with self.assertRaises(ValueError):
            with self.session("print('{}')"):pass
        with self.assertRaises(ValueError):
            with self.session("import sys\nprint("+repr(READY)+")\nsys.stdin.readline()\nprint('{}')") as s:s.finish(3)

    def test_timeout_eof_and_extent(self):
        for body,error in [("import time;time.sleep(10)",TimeoutError),("pass",EOFError),("print('x'*65536)",ValueError)]:
            s=self.session("import sys\nprint("+repr(READY)+")\nsys.stdin.readline()\n"+body,timeout=5)
            with s:
                s.timeout=1
                with self.assertRaises(error):s.request("plan")
            self.assertIsNotNone(s.proc.poll())

if __name__=="__main__":unittest.main()
