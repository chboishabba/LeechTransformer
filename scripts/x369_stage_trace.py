"""Opt-in host stage evidence; no GPU queries, synchronization or RNG use.

JSONL on stderr, flushed at each boundary. Capture stderr locally.
Host return is not device completion unless the original operation waits.
Never put timing evidence into checkpoint identity or optimizer state.
"""
import contextlib
import contextvars
import functools
import itertools
import json
import os
import sys
import time

_STEP=contextvars.ContextVar("x369_stage_step",default=None)
_SERIAL=itertools.count()
_ENABLED=os.environ.get("X369_STAGE_TRACE")=="1"

def enabled():
    return _ENABLED

def mark(stage,event,**fields):
    if not _ENABLED:return
    row=dict(schema="x369.stage.v1",stage=stage,event=event,
        monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns(),
        pid=os.getpid(),step=_STEP.get(),**fields)
    print(json.dumps(row,allow_nan=False,separators=(",",":")),file=sys.stderr,flush=True)

@contextlib.contextmanager
def step_scope(step):
    token=_STEP.set(step)
    try:yield
    finally:_STEP.reset(token)

@contextlib.contextmanager
def span(stage,**fields):
    if not _ENABLED:
        yield
        return
    seq=next(_SERIAL)
    mark(stage,"begin",span_id=seq,**fields)
    try:yield
    except BaseException as exc:
        mark(stage,"error",span_id=seq,error_type=type(exc).__name__,**fields)
        raise
    else:mark(stage,"end",span_id=seq,**fields)

def traced(stage):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args,**kwargs):
            if not _ENABLED:return fn(*args,**kwargs)
            with span(stage):return fn(*args,**kwargs)
        return wrapped
    return decorate
