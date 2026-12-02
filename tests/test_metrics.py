import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data_loader import _read_vtk
from evaluate import dice_score, metrics, summarize
from predict import keep_largest_component, predict_volume, save_prediction


class VolumeMetricsTests(unittest.TestCase):
    def test_anisotropic_surface_distance_and_empty_slice_false_positives(self):
        target = np.zeros((5, 4, 3), dtype=np.uint8)
        pred = np.zeros_like(target)
        target[1, 1, 1] = 1
        pred[2, 1, 1] = 1

        scores = metrics(target, pred, (3, 2, 1))
        self.assertEqual(scores["dice"], 0)
        self.assertEqual(scores["hd95_voxels"], 1)
        self.assertEqual(scores["hd95_mm"], 3)
        self.assertAlmostEqual(scores["target_volume_ml"], 0.006)
        self.assertAlmostEqual(scores["predicted_volume_ml"], 0.006)
        self.assertEqual(scores["empty_target_slice_false_positive_rate"], 0.25)

    def test_empty_masks_and_undefined_quantities(self):
        empty = np.zeros((2, 3, 4), dtype=bool)
        pred = empty.copy()
        pred[1, 0, 0] = True

        self.assertEqual(dice_score(empty, empty), 1.0)
        scored = metrics(empty, pred)
        self.assertEqual(scored["dice"], 0)
        self.assertIsNone(scored["hd95_voxels"])
        self.assertIsNone(scored["hd95_mm"])
        self.assertIsNone(scored["volume_error_ml"])
        self.assertEqual(scored["volume_error_voxels"], 1)
        self.assertTrue(scored["empty_target_volume_false_positive"])

        summary = summarize([{"metrics": scored}, {"metrics": None}])
        self.assertEqual(summary["scored_volume_count"], 1)
        self.assertEqual(summary["unscored_volume_count"], 1)
        self.assertEqual(summary["hd95_voxels_n_defined"], 0)
        self.assertEqual(summary["empty_target_slice_false_positive_rate"], 0.5)

    def test_prediction_reconstructs_logits_before_threshold(self):
        import torch

        class FixedLogits(torch.nn.Module):
            def forward(self, x):
                values = x.new_tensor([-1, 10]).reshape(1, 1, 1, 2)
                return values.expand(len(x), 1, 2, 2)

        model = FixedLogits()
        volume = np.zeros((3, 3, 5), dtype=np.float32)
        pred = predict_volume(model, volume, image_size=2, batch_size=2)
        expected = np.broadcast_to([False, True, True, True, True], volume.shape)

        np.testing.assert_array_equal(pred, expected)
        self.assertTrue(model.training)

    def test_prediction_exports_geometry_and_voxel_order(self):
        mask = np.zeros((2, 3, 4), dtype=bool)
        mask[1, 0, 2] = True
        spacing = (3, 2, 0.000001)
        origin = (0, 0.5, 1)

        with tempfile.TemporaryDirectory() as directory:
            npz, vtk = save_prediction(Path(directory) / "vol1", mask, spacing, origin)
            with np.load(npz) as data:
                np.testing.assert_array_equal(data["mask"], mask)
                np.testing.assert_array_equal(data["spacing_zyx"], spacing)
                np.testing.assert_array_equal(data["origin_zyx"], origin)

            header, data = vtk.read_bytes().split(b"LOOKUP_TABLE default\n", 1)
            self.assertIn(b"DIMENSIONS 4 3 2\nSPACING 0.000001 2 3\nORIGIN 1 0.5 0\n", header)
            self.assertIn(b"SCALARS scalars unsigned_char\n", header)
            matlab_volume = np.frombuffer(data, dtype=np.uint8).reshape(mask.shape[::-1], order="F").transpose(2, 1, 0)
            np.testing.assert_array_equal(matlab_volume, mask)

            archive = Path(directory) / "predictions.zip"
            with ZipFile(archive, "w") as files:
                files.write(vtk, vtk.name)
            with ZipFile(archive) as files:
                decoded, decoded_spacing, decoded_origin = _read_vtk(files, vtk.name)
            np.testing.assert_array_equal(decoded, mask)
            self.assertEqual(decoded_spacing, spacing)
            self.assertEqual(decoded_origin, origin)

    def test_largest_component_connects_slices_but_excludes_diagonal_neighbours(self):
        main = np.zeros((5, 5, 5), dtype=bool)
        main[1:4, 1, 1] = True
        mask = main.copy()
        mask[0, 0, 0] = True
        mask[3:5, 4, 4] = True
        np.testing.assert_array_equal(keep_largest_component(mask), main)

    def test_largest_component_preserves_empty_mask(self):
        mask = np.zeros((2, 3, 4), dtype=bool)
        np.testing.assert_array_equal(keep_largest_component(mask), mask)


if __name__ == "__main__":
    unittest.main()
