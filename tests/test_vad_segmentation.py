import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from wesep.dataset.vad import VoiceActivityDetection


class SegmentationTest(unittest.TestCase):

    def test_overlap_and_partial_tail(self):
        wave = np.arange(8 * 16000)
        vad = VoiceActivityDetection(wave)
        clips = vad.segmentation(overlap=1, slice_len=4)
        self.assertEqual(len(clips), 3)
        for clip, start in zip(clips, (0, 48000, 96000)):
            np.testing.assert_array_equal(clip, wave[start:start + 64000])

    def test_fractional_stride_and_exact_end(self):
        wave = np.arange(20000)
        vad = VoiceActivityDetection(wave)
        clips = vad.segmentation(overlap=0.25, slice_len=0.75)
        self.assertEqual(len(clips), 2)
        np.testing.assert_array_equal(clips[0], wave[:12000])
        np.testing.assert_array_equal(clips[1], wave[8000:])

    def test_short_recording_reaches_selection(self):
        vad = VoiceActivityDetection(np.zeros(8000))
        with contextlib.redirect_stdout(io.StringIO()), patch("soundfile.write"):
            selected = vad.select()
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0]), 64000)

    def test_empty_recording_uses_the_silence_fallback(self):
        vad = VoiceActivityDetection(np.array([]))
        selected = vad.select()
        self.assertEqual(len(selected), 1)
        np.testing.assert_array_equal(selected[0], np.zeros(64000))

    def test_invalid_stride(self):
        vad = VoiceActivityDetection(np.zeros(16000))
        for overlap in (-1, 4, 5):
            with self.subTest(overlap=overlap), self.assertRaises(ValueError):
                vad.segmentation(overlap, 4)
