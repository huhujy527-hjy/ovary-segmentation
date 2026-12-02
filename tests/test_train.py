"""Regression tests for the volume-level training split."""

from types import SimpleNamespace
import unittest

from train import make_split


class TrainingSplitTests(unittest.TestCase):
    def test_volume_groups_are_disjoint_and_reproducible(self):
        records = [SimpleNamespace(volume_id=f"vol{index}") for index in range(16)]
        train, val = make_split(records, val_count=4, seed=42)
        reordered_train, reordered_val = make_split(list(reversed(records)), val_count=4, seed=42)
        train_ids = {record.volume_id for record in train}
        val_ids = {record.volume_id for record in val}
        self.assertEqual(len(train_ids), 12)
        self.assertEqual(len(val_ids), 4)
        self.assertFalse(train_ids & val_ids)
        self.assertEqual(train_ids | val_ids, {record.volume_id for record in records})
        self.assertEqual(train, reordered_train)
        self.assertEqual(val, reordered_val)

    def test_duplicate_ids_are_rejected(self):
        records = [SimpleNamespace(volume_id="vol1"), SimpleNamespace(volume_id="vol1")]
        with self.assertRaisesRegex(ValueError, "duplicate volume IDs"):
            make_split(records, val_count=1, seed=42)
