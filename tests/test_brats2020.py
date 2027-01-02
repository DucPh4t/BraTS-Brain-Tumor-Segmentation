"""NIfTI path and data regression tests. No patient data or weights required."""
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.data.brats2020 import load_subject, subject_file
from src.data.dataset import BraTSDataset
from src.data.processors import get_preprocessor
from src.engine.evaluator import Evaluator


class BraTS2020Tests(unittest.TestCase):
    sid = "BraTS20_Training_001"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(42)
        shape = (8, 8, 5)
        self.volumes = {
            key: rng.integers(0, 100, shape, dtype=np.int16)
            for key in ("flair", "t1", "t1ce", "t2")
        }
        mask = np.zeros(shape, dtype=np.uint8)
        mask[0, :3, 2] = [1, 2, 4]
        self.volumes["seg"] = mask

    def write_case(self, group, extensions):
        root = self.root / group
        folder = root / self.sid
        folder.mkdir(parents=True)
        for i, (key, data) in enumerate(self.volumes.items()):
            image = nib.Nifti1Image(data, np.diag([1, 2, 3, 1]))
            nib.save(image, folder / f"{self.sid}_{key}{extensions[i % len(extensions)]}")
        return root

    def test_training_compressed_matches_plain(self):
        plain = self.write_case("plain", [".nii"])
        compressed = self.write_case("compressed", [".nii.gz"])
        for cache in (False, True):
            for context in (1, 3, 5):
                with self.subTest(cache=cache, context=context):
                    options = dict(slice_range=(0, 5), normalization="zscore_clip",
                                   sampling="weighted", context_slices=context,
                                   cache_volumes=cache)
                    a, b = [BraTSDataset(root, [self.sid], **options)
                            for root in (plain, compressed)]
                    self.assertEqual(b.sample_weights, [1, 1, 3, 1, 1])
                    x, mask = b[2]
                    self.assertEqual(tuple(x.shape), (4 * context, 8, 8))
                    self.assertEqual(mask[:, 0, :3].tolist(), [[1, 1, 1], [1, 0, 1], [0, 0, 1]])
                    expected_x, expected_mask = a[2]
                    self.assertTrue(x.equal(expected_x))
                    self.assertTrue(mask.equal(expected_mask))

    def test_mixed_extensions_in_evaluation_and_figures(self):
        root = self.write_case("mixed", [".nii.gz", ".nii"])
        config = {"exp_name": str(self.root / "eval"),
                  "data": {"root_dir": str(root), "normalization": "zscore_clip"}}
        evaluator = Evaluator(None, config, "cpu", [self.sid])
        images, labels, spacing = evaluator._load_subject(self.sid)
        volumes = load_subject(root, self.sid, get_preprocessor("zscore_clip"))
        for index, key in enumerate(("flair", "t1", "t1ce", "t2")):
            np.testing.assert_array_equal(images[:, index], volumes[key].transpose(2, 0, 1))
        np.testing.assert_array_equal(volumes["seg"], self.volumes["seg"])
        np.testing.assert_array_equal(labels[2], (volumes["seg"] == 4).transpose(2, 0, 1))
        self.assertEqual(spacing, (3, 1, 2))

    def test_preference_missing_and_ambiguous_masks(self):
        root = self.write_case("duplicate", [".nii.gz"])
        case = root / self.sid
        canonical = case / f"{self.sid}_seg.nii"
        canonical.touch()
        self.assertEqual(subject_file(root, self.sid, "seg"), canonical)
        canonical.unlink()
        alt = case / "mask_seg.nii.gz"
        subject_file(root, self.sid, "seg").rename(alt)
        self.assertEqual(subject_file(root, self.sid, "seg"), alt)
        (case / "second_seg.nii").touch()
        with self.assertRaisesRegex(ValueError, "Multiple segmentation"):
            subject_file(root, self.sid, "seg")
        with self.assertRaisesRegex(FileNotFoundError, "t2.nii.gz"):
            subject_file(self.root, self.sid, "t2")
