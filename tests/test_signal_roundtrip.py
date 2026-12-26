import unittest

import torch

from wesep.utils.signal import ConviSTFT, ConvSTFT


class SignalRoundTripTest(unittest.TestCase):

    def test_round_trip_with_and_without_overlap(self):
        waveform = torch.linspace(-1, 1, 128).reshape(2, 64)
        for hop in (16, 8):
            for feature in ("complex", "real"):
                with self.subTest(hop=hop, feature=feature):
                    analysis = ConvSTFT(16,
                                        hop,
                                        win_type=None,
                                        feature_type=feature)
                    synthesis = ConviSTFT(16,
                                          hop,
                                          win_type=None,
                                          feature_type=feature)
                    spectrum = analysis(waveform)
                    if feature == "complex":
                        restored = synthesis(spectrum)
                    else:
                        restored = synthesis(*spectrum)

                    self.assertEqual(restored.shape, (2, 1, 64))
                    torch.testing.assert_close(restored[:, 0],
                                               waveform,
                                               rtol=1e-5,
                                               atol=1e-6)
