import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from wesep.bin.average_model import main


class FinalCheckpointsTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for epoch in (1, 3, 9, 10, 11):
            state = {"models": [{"weight": torch.tensor(float(epoch))}]}
            torch.save(state, self.root / f"checkpoint_{epoch}.pt")

    def average(self, *options):
        dest = self.root / "average.pt"
        argv = ["average_model", "--src_path", str(self.root), "--dst_model", str(dest)]
        with patch.object(sys, "argv", argv + list(options)):
            main()
        return torch.load(dest, map_location="cpu")["models"][0]["weight"].item()

    def test_range_is_inclusive_and_applied_before_num(self):
        self.assertEqual(self.average("--num", "3", "--min_epoch", "3", "--max_epoch", "9"), 6.0)

    def test_numeric_order_and_unrelated_files(self):
        (self.root / "checkpoint_notes.pt").touch()
        self.assertEqual(self.average("--num", "2"), 10.5)

    def test_empty_range_and_nonpositive_count(self):
        for args in [("--min_epoch", "12"), ("--num", "0"), ("--num", "-1")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.average(*args)

    def test_best_still_uses_explicit_epochs(self):
        value = self.average("--mode", "best", "--epochs", "1,11", "--max_epoch", "9")
        self.assertEqual(value, 6.0)
