import unittest

import torch

from model import UNet2D


class UNet2DTest(unittest.TestCase):
    def test_upsampling_preserves_image_size(self):
        for bilinear in (True, False):
            model = UNet2D(n_channels=1, n_classes=2, bilinear=bilinear, base_channels=4).eval()
            for height, width in ((32, 32), (33, 35)):
                with self.subTest(bilinear=bilinear, height=height, width=width):
                    with torch.inference_mode():
                        logits = model(torch.zeros(1, 1, height, width))
                    self.assertEqual(logits.shape, (1, 2, height, width))


if __name__ == "__main__":
    unittest.main()
