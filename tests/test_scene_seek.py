"""Regression tests for frame-aligned decoding of containers with start_time != 0."""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer  # noqa: E402


class SceneSeekAlignmentTests(unittest.TestCase):
    """TS captures often start at a non-zero timestamp (e.g. format start_time=1.4s).

    Pixel frames must still line up with the absolute packet frame indices used
    by the sampling table.  Seeking with kf_frame / fps directly lands later in
    the stream because ffmpeg offsets -ss by the container start_time.
    """

    WIDTH, HEIGHT, FPS = 128, 72, 50.0
    DUR_SEC = 1.0
    F0 = 560
    KF_FRAMES = np.array([500, 555, 603], dtype=np.int64)

    def _run(self, kf_pts, start_time):
        cw = min(640, (self.WIDTH // 2) * 2)
        ch = min(360, (self.HEIGHT // 2) * 2)
        n_frames = max(60, int(round(self.DUR_SEC * self.FPS)))
        raw = np.full((n_frames, ch, cw), 128, dtype=np.uint8).tobytes()
        packets = {f: (1000, False) for f in range(self.F0, self.F0 + n_frames)}
        captured = {}

        def fake_check_output(cmd, **kwargs):
            captured["cmd"] = list(cmd)
            return raw

        with patch.object(analyzer.subprocess, "check_output", side_effect=fake_check_output):
            scene = analyzer._analyze_scene_pixels(
                "ffmpeg",
                "synthetic.ts",
                self.F0,
                self.FPS,
                self.WIDTH,
                self.HEIGHT,
                self.KF_FRAMES,
                packets,
                4,
                kf_pts=kf_pts,
                container_start_time=start_time,
                dur_sec=self.DUR_SEC,
            )
        return captured["cmd"], scene

    def _seek_value(self, cmd):
        return float(cmd[cmd.index("-ss") + 1])

    def test_nonzero_container_start_is_subtracted_from_keyframe_pts(self):
        kf_pts = np.array([9.998, 11.096, 12.059])
        cmd, scene = self._run(kf_pts, start_time=1.4)
        # Actual keyframe packet PTS (11.096) - container start (1.4) - 1ms guard.
        self.assertAlmostEqual(self._seek_value(cmd), 11.096 - 1.4 - 0.001, places=6)
        # The 1ms guard keeps ffmpeg accurate_seek from discarding the keyframe.
        self.assertLess(self._seek_value(cmd), 11.096 - 1.4)
        # Previously kf_f / fps = 555 / 50 = 11.100 would have been used directly.
        self.assertNotAlmostEqual(self._seek_value(cmd), 11.1, places=2)
        self.assertIn("select='between(n,5,64)'", " ".join(cmd))
        self.assertEqual(scene.frame_start, self.F0)
        self.assertEqual(scene.n_frames, 60)

    def test_zero_start_time_only_applies_guard(self):
        kf_pts = np.array([9.998, 11.096, 12.059])
        cmd, _ = self._run(kf_pts, start_time=0.0)
        self.assertAlmostEqual(self._seek_value(cmd), 11.096 - 0.001, places=6)

    def test_falls_back_to_frame_over_fps_when_pts_not_supplied(self):
        cmd, _ = self._run(kf_pts=None, start_time=0.0)
        self.assertAlmostEqual(self._seek_value(cmd), 555 / 50.0 - 0.001, places=6)

    def test_negative_seek_is_clamped_to_zero(self):
        kf_pts = np.array([0.9, 1.0, 1.1])
        cmd, _ = self._run(kf_pts, start_time=5.0)
        self.assertEqual(self._seek_value(cmd), 0.0)

    def test_keeps_explicit_frame_cap_after_select(self):
        cmd, _ = self._run(np.array([9.998, 11.096, 12.059]), start_time=1.4)
        self.assertIn("-frames:v", cmd)
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], "60")
        self.assertIn("-fps_mode", cmd)
        self.assertEqual(cmd[cmd.index("-fps_mode") + 1], "passthrough")


if __name__ == "__main__":
    unittest.main()
