"""Shared BraTS 2020 file lookup for training, evaluation and visualization."""
from pathlib import Path

import nibabel as nib
import numpy as np


def subject_file(root_dir, sid, modality):
    """Prefer the original .nii when both representations are available."""
    directory = Path(root_dir) / sid
    stem = f"{sid}_{modality}"
    for ext in (".nii", ".nii.gz"):
        path = directory / (stem + ext)
        if path.is_file():
            return path

    # Some releases use a nonstandard segmentation filename.
    if modality == "seg" and directory.is_dir():
        candidates = sorted(
            p for p in directory.iterdir()
            if not p.name.startswith(".") and "seg" in p.name.lower()
            and p.name.endswith((".nii", ".nii.gz")) and p.is_file()
        )
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise ValueError(f"Multiple segmentation masks for {sid} in {directory}")
    raise FileNotFoundError(f"Missing {stem}.nii or {stem}.nii.gz in {directory}")


def load_subject(data_dir, sid, preprocessor):
    """Read the four MRI volumes and integer labels for visualization."""
    volumes = {}
    for mod in ("flair", "t1", "t1ce", "t2"):
        image = nib.load(subject_file(data_dir, sid, mod))
        volumes[mod] = preprocessor(image.get_fdata())
    mask = nib.load(subject_file(data_dir, sid, "seg"))
    volumes["seg"] = mask.get_fdata().astype(np.uint8)
    return volumes
