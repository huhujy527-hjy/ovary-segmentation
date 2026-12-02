import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from review import _load_prediction, review_slices


class ReviewTests(unittest.TestCase):
    def test_distinguishes_annotation_disagreement_from_both_raters_empty(self):
        first = np.zeros((5, 2, 3), dtype=np.uint8)
        second = np.zeros_like(first)
        pred = np.zeros_like(first)
        first[3, 0, 0] = 1
        second[1, 0, 1] = second[2, 1, 1] = 1
        pred[:4, 0, 1] = 1

        result = review_slices(first, second, pred)

        self.assertEqual(result["both_raters_empty_z_indices_zero_based"], [0])
        self.assertEqual(result["rater_disagreement_slices"], [
            {"z_index_zero_based": 1, "prediction_overlaps_rater2": True},
            {"z_index_zero_based": 2, "prediction_overlaps_rater2": False},
        ])
        self.assertEqual(result["counts"]["both_raters_empty_slices"], 2)
        self.assertEqual(result["counts"]["rater1_empty_slices"], 4)
        self.assertEqual(result["counts"]["rater1_empty_slices_with_prediction"], 3)

    def test_requires_original_prediction_geometry(self):
        mask = np.zeros((3, 4, 5), dtype=np.uint8)
        reference = SimpleNamespace(image=mask, spacing_zyx=(3, 2, 1), origin_zyx=(0, -1, 2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vol1.npz"
            np.savez(path, mask=mask, spacing_zyx=(3, 2, 1), origin_zyx=(0, -1, 2))
            np.testing.assert_array_equal(_load_prediction(path, reference), mask)
            np.savez(path, mask=mask, spacing_zyx=(1, 2, 3), origin_zyx=(0, -1, 2))

            with self.assertRaisesRegex(ValueError, "original image shape, spacing and origin"):
                _load_prediction(path, reference)


if __name__ == "__main__":
    unittest.main()
