import json
import tempfile
import unittest
from pathlib import Path

from wesep.bin.score import merge_scores


class MergeScoresTest(unittest.TestCase):

    def test_failed_rerun_preserves_the_previous_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report"
            worker = root / "worker.jsonl"
            worker.write_text('{"metrics": {"STOI": 80}}\n', encoding="utf-8")
            merge_scores([worker], output)
            expected = {p.name: p.read_bytes() for p in output.iterdir()}

            for text in ('{"metrics": {"STOI": 40}}\n{', ''):
                with self.subTest(text=text):
                    worker.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        merge_scores([worker], output)
                    self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, expected)

            worker.write_text('{"metrics": {"SDR": 2}}\n{"metrics": {"SDR": 4}}\n', encoding="utf-8")
            merge_scores([worker], output)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["num_pairs"], 2)
            self.assertEqual(summary["metrics"]["SDR"]["mean"], 3)
            self.assertFalse((output / "result_stoi.txt").exists())
            self.assertEqual((output / "result_sdr.txt").read_text().strip(), "3.00")
