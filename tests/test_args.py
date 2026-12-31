"""Fail-fast argument checks for video_watcher.py (no media work, no network).
Run:  python -m unittest discover -s tests"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import video_watcher as vw  # noqa: E402


class WindowArg(unittest.TestCase):
    def test_non_positive_window_is_rejected_before_any_work(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            for bad in ("0", "-5"):
                err = io.StringIO()
                with mock.patch.object(vw, "check_binaries"), \
                        mock.patch.object(vw, "VideoWatcher") as watcher, \
                        contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        vw.main([f.name, "--dry-run", "--window", bad])
                self.assertEqual(cm.exception.code, 1)
                self.assertIn("--window", err.getvalue())
                watcher.assert_not_called()   # no transcription / frame extraction ran


if __name__ == "__main__":
    unittest.main()
