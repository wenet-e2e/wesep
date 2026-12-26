import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wesep.utils.file_utils import SoundScpReader


class ScpMembershipTest(unittest.TestCase):

    def test_membership_uses_utterance_ids_without_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            scp = Path(directory) / "wav.scp"
            scp.write_text("utt-a missing.wav\nutt-b other.wav\n",
                           encoding="utf-8")
            for multi in (False, True):
                with self.subTest(multi_columns=multi), patch(
                        "wesep.utils.file_utils.soundfile_read") as read:
                    reader = SoundScpReader(scp, multi_columns=multi)
                    self.assertIn("utt-a", reader)
                    self.assertNotIn("unknown", reader)
                    self.assertNotIn("other.wav", reader)
                    with self.assertRaises(KeyError):
                        reader["unknown"]
                    read.assert_not_called()
