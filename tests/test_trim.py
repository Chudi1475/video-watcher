"""Trim-step tests for video_watcher.py. Needs ffmpeg/ffprobe on PATH (skipped otherwise);
makes its own tiny media files, no network, no API calls.
Run:  python -m unittest discover -s tests"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import video_watcher as vw  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not on PATH")
class TrimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _prepare(self, src, **kw):
        out = self.tmp / "out"
        out.mkdir()
        cfg = vw.Config(video=src, out_dir=out, start=5.0, end=15.0, **kw)
        return vw.VideoWatcher(cfg)._prepare_source()

    def test_mp3_with_cover_art_trims_to_audio(self):
        plain, cover, song = self.tmp / "plain.mp3", self.tmp / "cover.jpg", self.tmp / "song.mp3"
        ff("-f", "lavfi", "-i", "sine=frequency=440:duration=20", str(plain))
        ff("-f", "lavfi", "-i", "color=c=red:s=320x320", "-frames:v", "1", str(cover))
        ff("-i", str(plain), "-i", str(cover), "-map", "0", "-map", "1", "-c", "copy",
           "-disposition:v", "attached_pic", "-id3v2_version", "3", str(song))
        self.assertFalse(vw.has_video_stream(song))          # cover art is not video

        trimmed, offset, dur = self._prepare(song)            # used to raise CalledProcessError
        self.assertEqual(offset, 5.0)
        self.assertAlmostEqual(dur, 10.0, delta=0.2)
        self.assertFalse(vw.has_video_stream(trimmed))        # still audio-only after the trim

    def test_video_trim_keeps_video(self):
        clip = self.tmp / "clip.mp4"
        ff("-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=20",
           "-f", "lavfi", "-i", "sine=duration=20", "-shortest", "-pix_fmt", "yuv420p", str(clip))
        trimmed, offset, dur = self._prepare(clip)
        self.assertTrue(vw.has_video_stream(trimmed))
        self.assertAlmostEqual(dur, 10.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
