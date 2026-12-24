import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile

from wesep.utils.file_utils import SoundScpReader, soundfile_read


class SoundScpTest(unittest.TestCase):

    def test_concat_mono_in_time(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b, scp = [
                Path(directory) / f for f in ('a.wav', 'b.wav', 'wav.scp')
            ]
            soundfile.write(a, [0.25, 0.5], 16000)
            soundfile.write(b, [-0.5], 16000)
            scp.write_text(f'utt {a} {b}\n', encoding='utf-8')
            for two_dims in (False, True):
                with self.subTest(always_2d=two_dims):
                    reader = SoundScpReader(scp,
                                            always_2d=two_dims,
                                            multi_columns=True,
                                            concat_axis=0)
                    rate, samples = reader['utt']
                    expected = np.array([0.25, 0.5, -0.5])
                    self.assertEqual(rate, 16000)
                    np.testing.assert_array_equal(
                        samples, expected[:, None] if two_dims else expected)

    def test_channel_concatenation_checks_frame_count(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                str(Path(directory) / name) for name in ('a.wav', 'b.wav')
            ]
            soundfile.write(paths[0], [0.25, 0.5], 16000)
            soundfile.write(paths[1], [-0.5], 16000)
            with self.assertRaisesRegex(RuntimeError, 'Shapes must match'):
                soundfile_read(paths)

            soundfile.write(paths[1], [[0.25, -0.5]], 16000)
            with self.assertRaisesRegex(RuntimeError, 'Shapes must match'):
                soundfile_read(paths, concat_axis=0)
            with self.assertRaisesRegex(RuntimeError, 'Shapes must match'):
                soundfile_read(paths, concat_axis=0, always_2d=True)
