import struct
import unittest

import numpy as np

from scripts.x369_geometry_trace import check_trace, decode, verify_admitted


class GeometryTrace(unittest.TestCase):
    def setUp(self):
        # 384 x 4 histories, signed router, seven readout sites and refusal.
        head = struct.pack("<7I", 384, 4, 7, 2, 2, 0, 0)
        desc = struct.pack("<8I", 0, 1, 0, 0, 1, 1, 0, 0)
        gates = struct.pack("<12I", 0,0,0,0,0,0, 0,2,0,0,0,0)
        self.raw = b"X369GEO1" + head + desc + gates + bytes(49*8*3)
        self.packet = decode(self.raw)
        self.expected = bytes(49*8*2)
        self.result = dict(diagnostic=True, outputs=np.zeros((2,49,2), np.uint32),
                           histories=np.zeros((2,49,2), np.uint32))

    def test_trace(self):
        self.assertEqual(self.packet["steps"][0]["push"], [1548,49,1,1])
        check_trace(self.packet, self.expected, self.result)
        for table in ("histories", "outputs"):
            for site in (0, 383, 384, 1535, 1536, 1540, 1547):
                data = self.result[table]
                data[1, site//32, 0] = 1 << (site%32)
                with self.assertRaises(ValueError):
                    check_trace(self.packet, self.expected, self.result)
                data.fill(0)

    def test_packet(self):
        for raw in (self.raw[:-1], self.raw+b"!", bytes(36), b"X369GEO1"+bytes(28)):
            with self.assertRaises(ValueError):
                decode(raw)
        with self.assertRaises(ValueError):
            verify_admitted(None, self.raw, self.expected, packet_sha256="wrong",
                            reference_sha256="wrong", shader_sha256="wrong")

    def test_verified_bytes(self):
        from scripts.x369_geometry_trace import trace_bytes
        with self.assertRaises(ValueError):
            trace_bytes(self.result)
        self.result["verified_trace_sha256"] = check_trace(self.packet, self.expected, self.result)
        self.assertEqual(trace_bytes(self.result), (self.expected, self.expected))
        self.result["outputs"][0, 0, 0] = 1
        with self.assertRaises(ValueError):
            trace_bytes(self.result)
