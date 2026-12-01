#!/usr/bin/env python3
"""Unit tests for the retrying download path of export_moe_q4.py (network and curl are mocked)."""
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_moe_q4 as m


def make_st(n=16):
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [n // 4], "data_offsets": [0, n]}}).encode()
    return struct.pack("<Q", len(hdr)) + hdr + b"\x01" * n


class Proc:
    def __init__(self, rc=0, out="200", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


class DownloadRetry(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.dst = os.path.join(self.d.name, "x.safetensors")
        self.blob = make_st()
        patches = [
            mock.patch.object(m.time, "sleep", lambda s: None),
            mock.patch.object(m.shutil, "which", lambda n: "curl"),
            mock.patch.object(m, "_curl_head_size", lambda *a, **k: len(self.blob)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.d.cleanup()

    def run_dl(self, fake_run, **kw):
        with mock.patch.object(m.subprocess, "run", fake_run):
            return m._download_with_retry(
                "https://h/x", self.dst, {}, resume=True, check_size=True,
                validate=m.validate_safetensors_file, max_retries=4, **kw)

    def test_retries_after_curl_failure_then_succeeds(self):
        calls = []

        def fake(cmd, **k):
            calls.append(cmd)
            if len(calls) < 3:
                return Proc(rc=56, out="000", err="reset")
            with open(cmd[cmd.index("-o") + 1], "wb") as f:
                f.write(self.blob)
            return Proc()

        self.assertTrue(self.run_dl(fake))
        self.assertEqual(len(calls), 3)
        with open(self.dst, "rb") as f:
            self.assertEqual(f.read(), self.blob)
        self.assertEqual(os.listdir(self.d.name), ["x.safetensors"])

    def test_truncated_download_is_resumed_not_accepted(self):
        calls = []

        def fake(cmd, **k):
            calls.append(cmd)
            part = cmd[cmd.index("-o") + 1]
            if "-C" in cmd:
                with open(part, "ab") as f:
                    f.write(self.blob[os.path.getsize(part):])
            else:
                with open(part, "wb") as f:
                    f.write(self.blob[:-5])
            return Proc()

        self.assertTrue(self.run_dl(fake))
        self.assertEqual(len(calls), 2)
        self.assertIn("-C", calls[1])
        with open(self.dst, "rb") as f:
            self.assertEqual(f.read(), self.blob)

    def test_final_failure_leaves_no_part_file(self):
        def fake(cmd, **k):
            with open(cmd[cmd.index("-o") + 1], "ab") as f:
                f.write(b"abc")
            return Proc(rc=18, out="000", err="partial")

        with self.assertRaises(RuntimeError):
            self.run_dl(fake)
        self.assertEqual(os.listdir(self.d.name), [])

    def test_404_not_required_returns_false(self):
        with mock.patch.object(m.subprocess, "run", lambda *a, **k: Proc(out="404")):
            self.assertFalse(m._download_with_retry("https://h/x", self.dst, {}, required=False))

    def test_backoff_is_capped(self):
        sleeps = []
        with mock.patch.object(m.time, "sleep", sleeps.append), \
             mock.patch.object(m.subprocess, "run", lambda *a, **k: Proc(rc=7, out="000")):
            with self.assertRaises(RuntimeError):
                m._download_with_retry("https://h/x", self.dst, {}, max_retries=7, backoff_base=5.0)
        self.assertEqual(sleeps[:3], [5.0, 10.0, 20.0])
        self.assertEqual(max(sleeps), 300.0)


if __name__ == "__main__":
    unittest.main()
