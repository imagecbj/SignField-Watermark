import unittest

import torch

from signfield.decoding import VoteConfig, decode_message
from signfield.watermark import WatermarkConfig, WatermarkLayout


class WatermarkRoundTripTests(unittest.TestCase):
    def test_flip_is_reversed_before_weighted_replica_voting(self):
        layout = WatermarkLayout(WatermarkConfig(latent_size=32, user_id_len=16))
        message = torch.tensor([False, True, True, False] * 4)
        code = layout.user_code(246)
        sign_field = layout.embed(message, code)

        mask = layout.anchor_mask.expand_as(sign_field)
        self.assertTrue(torch.equal(sign_field[mask], layout.anchor[mask]))
        self.assertEqual(set(code.flips.tolist()), {-1, 1})
        canonical = sign_field.flatten()[code.positions] * code.flips
        tiled = (message ^ code.xor_bits).repeat(canonical.numel() // message.numel() + 1)
        self.assertTrue(torch.equal(canonical > 0, tiled[: canonical.numel()]))

        valid = torch.ones_like(sign_field)
        valid[..., :7, :] = 0
        magnitudes = torch.full_like(sign_field, 0.2)
        magnitudes[..., 10:12, :] = 0.001
        decoded = decode_message(sign_field, magnitudes, valid, code)
        self.assertEqual(decoded.score(message), (1.0, 16, 16))

        fallback = decode_message(sign_field, torch.zeros_like(magnitudes), valid, code)
        self.assertEqual(fallback.fallback_bits, 16)
        self.assertEqual(fallback.score(message), (1.0, 16, 16))

    def test_legacy_order_and_unweighted_votes(self):
        layout = WatermarkLayout(
            WatermarkConfig(
                latent_size=32, user_id_len=16, mask_mode="mask1", watermark_format="legacy"
            )
        )
        message = torch.tensor([True, False] * 8)
        code = layout.user_code(42)
        sign_field = layout.embed(message, code)
        self.assertTrue(torch.all(code.flips == 1))
        self.assertFalse(code.xor_bits.any())
        decoded = decode_message(
            sign_field, sign_field, torch.ones_like(sign_field), code, VoteConfig(mode="legacy")
        )
        self.assertEqual(decoded.score(message), (1.0, 16, 16))


if __name__ == "__main__":
    unittest.main()
