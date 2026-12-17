"""Bounded original TaskModel trace checks inside an admitted X369 child.

Caller owns the supervised lease, pinned shader and authenticated evidence.
No device creation, fallback, training, or independent admission here.
"""
from hashlib import sha256
from struct import unpack_from

import numpy as np


def decode(raw):
    if len(raw) < 36 or raw[:8] != b"X369GEO1":
        raise ValueError("geometry packet magic")
    width, experts, out, steps, gates, gathers, literals = unpack_from("<7I", raw, 8)
    extent = width * experts + experts + out + 1
    words = (extent + 31) // 32
    if not (1 <= width and 1 <= experts <= 16 and out and extent <= 2048 and
            1 <= steps <= 64 and 1 <= gates <= 8192 and
            gathers <= 1 << 24 and literals <= 1 << 24):
        raise ValueError("geometry packet bounds")
    size = 8 + 6*gates + gathers + 2*literals + 2*words*(1+steps)
    if len(raw) != 36 + 4*size or len(raw) > 64 << 20:
        raise ValueError("geometry packet length")
    values = np.frombuffer(raw, "<u4", offset=36)
    pos = 0

    def take(n, columns):
        nonlocal pos
        pos += n * columns
        return values[pos-n*columns:pos].reshape(n, columns).tolist()

    packet = dict(schema="x369.dispatch.v1", descriptors=take(2, 4), gates=take(gates, 6),
                  gather=take(1, gathers)[0], literals=take(literals, 2),
                  history=take(words, 2))
    packet["steps"] = [dict(input=take(words, 2), decision=[0, 0, 1],
                            push=[extent, words, 1, 1]) for _ in range(steps)]
    return packet


def check_trace(packet, expected, result):
    steps = packet["steps"]
    extent, words, _, _ = steps[0]["push"]
    if len(expected) != len(steps)*words*8 or result["diagnostic"] is not True:
        raise ValueError("missing independent diagnostic trace")
    oracle = np.frombuffer(expected, "<u4").reshape(len(steps), words, 2)
    if np.any(oracle[:, -1, 0] & (1 << ((extent-1) % 32))):
        raise ValueError("refused reference")
    for name in ("outputs", "histories"):
        rows = result[name]
        if len(rows) != len(steps):
            raise ValueError("incomplete " + name)
        for i, row in enumerate(rows):
            if row.dtype != np.uint32 or not np.array_equal(row, oracle[i]):
                raise ValueError(f"{name} divergence at step {i}")
    return sha256(expected).hexdigest()


def verify_admitted(handles, raw, expected, *, packet_sha256, reference_sha256, shader_sha256):
    if (sha256(raw).hexdigest() != packet_sha256 or
            sha256(expected).hexdigest() != reference_sha256 or not shader_sha256):
        raise ValueError("registered geometry evidence changed")
    packet = decode(raw)
    handles.validate_owner()
    from gpu_dashi_x369_resident import ResidentX369
    resident = ResidentX369(handles, packet, diagnostic=True, expected_shader_sha256=shader_sha256)
    try:
        result = resident.run()
        result["verified_trace_sha256"] = check_trace(packet, expected, result)
        return result
    finally:
        resident.close()


def trace_bytes(result):
    """Return actual device bytes for WordStream.append_verified's callback."""
    if not result.get("verified_trace_sha256"):
        raise ValueError("unverified device trace")
    streams = tuple(np.asarray(result[key], dtype="<u4").tobytes()
                    for key in ("outputs", "histories"))
    if any(sha256(data).hexdigest() != result["verified_trace_sha256"] for data in streams):
        raise ValueError("changed trace after verification")
    return streams
