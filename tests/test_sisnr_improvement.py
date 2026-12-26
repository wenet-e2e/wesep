import unittest

import numpy as np

from wesep.utils.score import cal_SISNR, cal_SISNRi


class SISNRImprovementTest(unittest.TestCase):

    def test_both_scores_use_the_requested_epsilon(self):
        ref = np.array([0.0, 1.0, -1.0, 0.0])
        est = ref + np.array([0.01, 0.0, 0.0, -0.01])
        mix = ref + np.array([0.2, 0.0, 0.0, -0.2])
        for options in ({}, {'eps': 1e-3}):
            with self.subTest(options=options):
                score, gain = cal_SISNRi(est, ref, mix, **options)
                expected = cal_SISNR(est, ref, **options)
                self.assertAlmostEqual(score, expected)
                self.assertAlmostEqual(
                    gain, expected - cal_SISNR(mix, ref, **options))

    def test_silent_inputs_use_the_configured_floor(self):
        silence = np.zeros(16)
        score, gain = cal_SISNRi(silence, silence, silence, eps=1e-5)
        self.assertAlmostEqual(score, -100.0)
        self.assertAlmostEqual(gain, 0.0)
