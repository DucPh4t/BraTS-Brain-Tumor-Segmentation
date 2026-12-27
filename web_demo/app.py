"""Run the local BraTS 2020 demo with the Exp041 checkpoint."""

import argparse
import base64
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

import nibabel as nib
import numpy as np
from PIL import Image
import torch
import yaml

from src.data.dataset import get_subject_splits
from src.data.processors import get_preprocessor
from src.models.resnet_unet import ResNet34RegionHeadsUNet2D
from src.utils.metrics import calc_dice_3d


ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).with_name("static")
RUN = ROOT / "outputs" / "exp041"
DATASET = ROOT / "MRI dataset" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
MODALITIES = ("flair", "t1", "t1ce", "t2")
REGIONS = ("WT", "TC", "ET")
THRESHOLD = 0.5
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}


def nifti_path(directory, stem):
    for suffix in (".nii", ".nii.gz"):
        file = directory / f"{stem}{suffix}"
        if file.is_file():
            return file
    raise FileNotFoundError(f"Thiếu tệp {stem}.nii hoặc {stem}.nii.gz")


def png_data(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class SliceViewer:
    def __init__(self, dataset, device):
        self.device = device
        config = yaml.safe_load((ROOT / "configs" / "exp041.yaml").read_text())
        self.normalize = get_preprocessor(config["data"]["normalization"])
        model_config = config["model"]
        self.model = ResNet34RegionHeadsUNet2D(
            n_channels=model_config["in_channels"],
            n_classes=model_config["num_classes"],
            init_features=model_config["init_features"],
            encoder_weights=None,
        )
        state = torch.load(RUN / "best_model.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()

        results = RUN / "results.json"
        if results.is_file():
            report = json.loads(results.read_text())
            case_ids = [entry["subject_id"] for entry in report["per_subject"]]
        else:
            config["data"]["root_dir"] = str(dataset)
            _, _, case_ids = get_subject_splits(config)
        self.cases = {}
        for case_id in case_ids:
            folder = dataset / case_id
            try:
                self.cases[case_id] = tuple(
                    nifti_path(folder, f"{case_id}_{suffix}")
                    for suffix in (*MODALITIES, "seg")
                )
            except FileNotFoundError:
                continue
        if not self.cases:
            raise ValueError("Không tìm thấy ca kiểm thử đủ bốn chuỗi MRI và nhãn trong thư mục dữ liệu.")
        self.lock = threading.Lock()

    @lru_cache(maxsize=1)
    def load_case(self, case_id):
        *sequences, label = self.cases[case_id]
        volumes = [self.normalize(nib.load(path).get_fdata()) for path in sequences]
        stack = np.stack(volumes).astype(np.float32, copy=False)
        labels = np.asarray(nib.load(label).dataobj, dtype=np.uint8)
        if stack.shape[1:] != labels.shape or labels.shape[:2] != (240, 240):
            raise ValueError("Ca MRI có kích thước hoặc lưới nhãn không phù hợp với Exp041.")
        counts = (labels == 4).sum(axis=(0, 1))
        if not counts.any():
            counts = (labels > 0).sum(axis=(0, 1))
        initial = int(counts.argmax()) if counts.any() else labels.shape[2] // 2
        return stack, labels, initial

    def frame(self, case_id, index):
        with self.lock:
            return self.cached_frame(case_id, index)

    @lru_cache(maxsize=36)
    def cached_frame(self, case_id, index):
        stack, labels, initial = self.load_case(case_id)
        depth = labels.shape[2]
        index = initial if index is None else index
        if not 0 <= index < depth:
            raise ValueError(f"Chỉ số lát phải nằm trong khoảng 0–{depth - 1}.")

        sample = np.ascontiguousarray(stack[:, :, :, index])
        tensor = torch.from_numpy(sample[None]).to(self.device)
        with torch.inference_mode():
            prediction = (self.model(tensor).sigmoid() > THRESHOLD)[0].cpu().numpy()
        label = labels[:, :, index]
        reference = np.stack((label > 0, np.isin(label, (1, 4)), label == 4))

        # Apply the same rotation for the display image and both mask sets.
        images = {
            name: png_data(np.rot90(np.where(plane != 0, np.clip((plane + 2) / 4.5, 0, 1) * 255, 0).astype(np.uint8)))
            for name, plane in zip(MODALITIES, sample)
        }
        masks = {
            name: png_data(np.rot90(np.moveaxis(mask, 0, -1)).astype(np.uint8) * 255)
            for name, mask in (("prediction", prediction), ("reference", reference))
        }
        scores = {
            region: round(calc_dice_3d(p, r) * 100, 2) if p.any() or r.any() else None
            for region, p, r in zip(REGIONS, prediction, reference)
        }
        return {"index": index, "depth": depth, "images": images, "masks": masks, "dice": scores}


def handler_for(viewer):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, status, data):
            self.send(status, "application/json; charset=utf-8", json.dumps(data).encode())

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path in ASSETS:
                filename, content_type = ASSETS[route.path]
                self.send(HTTPStatus.OK, content_type, (STATIC / filename).read_bytes())
                return
            if route.path == "/api/cases":
                self.send_json(HTTPStatus.OK, {"cases": sorted(viewer.cases)})
                return
            if route.path != "/api/slice":
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy trang."})
                return
            query = parse_qs(route.query)
            case_id = query.get("case", [""])[0]
            if case_id not in viewer.cases:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy ca MRI."})
                return
            try:
                index = int(query["z"][0]) if "z" in query else None
                frame = viewer.frame(case_id, index)
            except ValueError as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            except (OSError, RuntimeError) as error:
                self.log_error("%s", error)
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Không thể đọc ca MRI hoặc chạy suy luận."})
                return
            self.send_json(HTTPStatus.OK, frame)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET, help="Thư mục chứa các thư mục ca BraTS 2020.")
    parser.add_argument("--port", type=int, default=8876)
    default_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default_device)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        viewer = SliceViewer(args.dataset_root, args.device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Không thể khởi động demo: {error}\n")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(viewer))
    except OSError as error:
        parser.exit(1, f"Không thể mở cổng {args.port}: {error}\n")
    with server:
        print(f"BraTS Viewer · {len(viewer.cases)} ca · {args.device} · http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
