import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data_loader import ARCHIVE_NAMES, discover_volumes, load_volume


def vtk_bytes(values, spacing=(1, 1, 1), origin=(0, 0, 0)):
    def vtk_order(triple):
        return " ".join(str(value) for value in reversed(triple))

    header = (
        "# vtk DataFile Version 1.0\n"
        "Rekonstruirani jajÿnik\n"
        "BINARY\n"
        "DATASET STRUCTURED_POINTS\n"
        f"DIMENSIONS {vtk_order(values.shape)}\n"
        f"SPACING {vtk_order(spacing)}\n"
        f"ORIGIN {vtk_order(origin)}\n"
        f"POINT_DATA {values.size}\n"
        "SCALARS scalars unsigned_char\n"
        "LOOKUP_TABLE default\n"
    )
    return header.encode("latin1") + values.tobytes(order="C")


class VolumeDataTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.image = np.arange(24, dtype=np.uint8).reshape((2, 3, 4))
        self.mask = np.zeros_like(self.image)
        self.mask[1, 1, 2] = 1

    def write_train(self, image, mask):
        with ZipFile(self.root / ARCHIVE_NAMES["train"], "w") as archive:
            archive.writestr("Training_Set_1/vol10.vtk", image)
            archive.writestr("Training_Set_1/vol10_o_r1.vtk", mask)
            archive.writestr("Training_Set_1/vol10_o_r2.vtk", vtk_bytes(self.mask * 255))
            archive.writestr("Training_Set_1/vol10_f_r1.vtk", vtk_bytes(self.mask * 7))

    def test_geometry_normalization_raters_and_unlabeled_split(self):
        image = vtk_bytes(self.image, spacing=(0.3, 0.4, 0.5))
        self.write_train(image, vtk_bytes(np.zeros_like(self.mask)))
        with ZipFile(self.root / ARCHIVE_NAMES["test"], "w") as archive:
            archive.writestr("Test_Set_1/vol2.vtk", image)

        rater1 = load_volume(discover_volumes(self.root)[0])
        rater2 = load_volume(discover_volumes(self.root, rater=2)[0])
        test = load_volume(discover_volumes(self.root, split="test")[0])

        self.assertEqual(rater1.record.volume_id, "vol10")
        self.assertEqual(rater1.image.dtype, np.float32)
        np.testing.assert_array_equal(rater1.image, self.image.astype(np.float32) / 255)
        self.assertEqual(rater1.spacing_zyx, (0.3, 0.4, 0.5))
        self.assertEqual(rater1.mask_spacing_zyx, (1.0, 1.0, 1.0))
        self.assertFalse(rater1.mask.any())
        self.assertEqual(rater2.record.rater, 2)
        np.testing.assert_array_equal(rater2.mask, self.mask)
        self.assertIsNone(test.mask)
        self.assertIsNone(test.record.rater)

    def test_cache_can_be_reused_and_rebuilt(self):
        self.write_train(vtk_bytes(self.image), vtk_bytes(self.mask))
        record = discover_volumes(self.root)[0]
        cache = self.root / "cache"
        first = load_volume(record, cache)
        second = load_volume(record, cache)
        (cache_file,) = cache.glob("*.npz")
        cache_file.write_bytes(b"corrupt archive")
        rebuilt = load_volume(record, cache)
        for result in (second, rebuilt):
            np.testing.assert_array_equal(result.image, first.image)
            np.testing.assert_array_equal(result.mask, first.mask)

    def test_rejects_incompatible_arrays_and_geometry(self):
        image = vtk_bytes(self.image, spacing=(0.3, 0.4, 0.5))
        for mask, error in [
            (vtk_bytes(self.mask[:, 1:]), "shape or origin"),
            (vtk_bytes(self.mask, origin=(1, 0, 0)), "shape or origin"),
            (vtk_bytes(self.mask, spacing=(2, 1, 1)), "incompatible.*spacings"),
            (vtk_bytes(self.mask * 2), "expected binary"),
            (vtk_bytes(self.mask)[:-1], "payload size"),
        ]:
            with self.subTest(error=error):
                self.write_train(image, mask)
                with self.assertRaisesRegex(ValueError, error):
                    load_volume(discover_volumes(self.root)[0])


if __name__ == "__main__":
    unittest.main()
