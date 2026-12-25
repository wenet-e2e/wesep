import unittest

import numpy as np
import torch

from wesep.utils.score import batch_evaluation


def difference(est, ref):
    return float(sum(est - ref))


class BatchEvaluationTest(unittest.TestCase):

    def test_relative_lengths_trim_both_numpy_and_tensor_rows(self):
        est = np.arange(8).reshape(2, 4)
        ref = np.ones_like(est)
        lengths = np.array([0.5, 0.75])
        for convert in (np.asarray, torch.as_tensor):
            with self.subTest(convert=convert):
                scores = batch_evaluation(difference, convert(est),
                                          convert(ref), convert(lengths))
                np.testing.assert_array_equal(scores, [-1, 12])

    def test_batch_mismatches_are_not_silently_truncated(self):
        rows = torch.ones((2, 4))
        with self.assertRaises(ValueError):
            batch_evaluation(difference, rows, rows[:1])
        with self.assertRaises(ValueError):
            batch_evaluation(difference, rows, rows, torch.ones(1))

    def test_untrimmed_numpy_batch(self):
        rows = np.arange(8).reshape(2, 4)
        np.testing.assert_array_equal(
            batch_evaluation(difference, rows, np.zeros_like(rows)), [6, 22])
