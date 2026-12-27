"""Export Exp041 for browser inference and compare FP32 outputs on MRI slices."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import onnxruntime as ort
import torch
import yaml

from src.data.processors.normalization import zscore_clip
from src.models.resnet_unet import ResNet34RegionHeadsUNet2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--fixtures", type=Path, help="Save local browser test slices and expected outputs.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/exp041.yaml").read_text())["model"]
    model = ResNet34RegionHeadsUNet2D(
        n_channels=config["in_channels"], n_classes=config["num_classes"],
        init_features=config["init_features"], encoder_weights=None,
    )
    checkpoint = root / "outputs/exp041/best_model.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network = torch.nn.Sequential(model, torch.nn.Sigmoid()).eval()
    torch.set_num_threads(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        network, torch.zeros(1, 4, 240, 240), str(args.output), opset_version=17,
        input_names=["mri"], output_names=["probabilities"], dynamo=False,
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.output), options, providers=["CPUExecutionProvider"])
    reports = []
    for case in args.cases:
        channels = [
            zscore_clip(nib.load(next(case.glob(f"*_{channel}.nii*"))).get_fdata(dtype=np.float32))
            for channel in ("flair", "t1", "t1ce", "t2")
        ]
        depth = channels[0].shape[-1]
        indices = {0, depth // 4, depth // 2, 3 * depth // 4, depth - 1}
        labels = next(case.glob("*_seg.nii*"), None)
        if labels:
            label = np.asanyarray(nib.load(labels).dataobj)
            indices.add(int((label == 4).sum(axis=(0, 1)).argmax()))
        for index in sorted(indices):
            sample = np.stack([channel[:, :, index] for channel in channels])[None]
            with torch.inference_mode():
                expected = network(torch.from_numpy(sample)).numpy()
            actual, = session.run(["probabilities"], {"mri": sample})
            error = np.max(np.abs(actual - expected), axis=(0, 2, 3))
            flips = np.sum((actual > 0.5) != (expected > 0.5), axis=(0, 2, 3))
            report = {"case": case.name, "slice": index, "max_error_wt_tc_et": error.tolist(),
                      "mask_differences_wt_tc_et": flips.tolist()}
            reports.append(report)
            if args.fixtures:
                args.fixtures.mkdir(parents=True, exist_ok=True)
                expected.astype("<f4").tofile(args.fixtures / f"{case.name}-{index}.bin")
    print(json.dumps(reports, indent=2))
    if any(max(row["max_error_wt_tc_et"]) > 1e-4 for row in reports):
        raise SystemExit("ONNX probabilities exceeded tolerance 1e-4.")


if __name__ == "__main__":
    main()
