"""Bounded host-only transport to the native retained credit session.

No GPU ownership, arithmetic, admission or retry. A failed exchange
terminates this CPU child; original final prefix verification still runs.
"""
import json
import os
import selectors
import subprocess
import time

class CreditSession:
    def __init__(self,argv,start,cap,*,timeout=30):
        self.argv=list(map(str,argv))
        self.start=start
        self.cap=cap
        self.timeout=timeout
        self.proc=None
        self.buffer=b""

    def _line(self):
        deadline=time.monotonic()+self.timeout
        with selectors.DefaultSelector() as sel:
            sel.register(self.proc.stdout,selectors.EVENT_READ)
            while True:
                i=self.buffer.find(b"\n")
                if i>=0:
                    if i>=65536:raise ValueError("native credit reply extent")
                    line,self.buffer=self.buffer[:i+1],self.buffer[i+1:]
                    return line
                if len(self.buffer)>=65536:raise ValueError("native credit reply extent")
                left=deadline-time.monotonic()
                if left<=0 or not sel.select(left):
                    raise TimeoutError("native credit session reply deadline")
                chunk=os.read(self.proc.stdout.fileno(),4096)
                if not chunk:raise EOFError("native credit session ended")
                self.buffer+=chunk

    def __enter__(self):
        self.proc=subprocess.Popen(self.argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
        try:
            expected=dict(schema="x369.credit-session.v1",start=self.start,cap=self.cap)
            if json.loads(self._line())!=expected:raise ValueError("native credit session scope")
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def request(self,command):
        if command not in ("plan","merge","finish") or self.proc.poll() is not None:
            raise ValueError("native credit session command")
        self.proc.stdin.write(command.encode("ascii")+b"\n")
        return self._line()

    def finish(self,cursor):
        expected=dict(schema="x369.credit-session-finished.v1",cursor=cursor)
        if json.loads(self.request("finish"))!=expected:raise ValueError("native credit session final cursor")
        self.proc.stdin.close()
        if self.proc.wait(timeout=self.timeout)!=0:raise RuntimeError("native credit session failed")
        if self.buffer or self.proc.stdout.read():raise ValueError("extra native credit session response")

    def __exit__(self,*exc):
        if self.proc is None:return
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill();self.proc.wait(timeout=2)
        finally:
            self.proc.stdin.close();self.proc.stdout.close()
