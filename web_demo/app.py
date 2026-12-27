"""Run the local BraTS 2020 demo with the Exp041 checkpoint."""

import argparse
import base64
from email import policy
from email.parser import BytesParser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import re
from uuid import uuid4
from urllib.parse import parse_qs, urlsplit

import nibabel as nib
import numpy as np
from PIL import Image
import torch
import yaml

from src.data.processors import get_preprocessor
from src.models.resnet_unet import ResNet34RegionHeadsUNet2D
from src.utils.metrics import calc_dice_3d


ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).with_name("static")
RUN = ROOT / "outputs" / "exp041"
MODALITIES = ("flair", "t1", "t1ce", "t2")
REGIONS = ("WT", "TC", "ET")
THRESHOLD = 0.5
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}


def png_data(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class SliceViewer:
    def __init__(self, device):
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

        self.cases = {}
        self.lock = threading.Lock()

    def import_case(self, content_type, payload):
        message = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + payload
        )
        if not message.is_multipart():
            raise ValueError("Hãy chọn thư mục chứa các tệp NIfTI của một ca.")
        files = {}
        case_names = set()
        with TemporaryDirectory(prefix="brats-import-") as directory:
            for part in message.iter_parts():
                filename = part.get_filename() or ""
                match = re.fullmatch(r"(.+)_(flair|t1ce|t1|t2|seg)(\.nii(?:\.gz)?)", filename, re.I)
                if not match:
                    raise ValueError("Tên tệp cần có hậu tố _flair, _t1, _t1ce, _t2 hoặc _seg.")
                prefix, role, suffix = match.groups()
                role = role.lower()
                if role in files:
                    raise ValueError("Mỗi chuỗi MRI chỉ được có một tệp.")
                case_names.add(prefix)
                path = Path(directory) / (role + suffix.lower())
                content = part.get_payload(decode=True)
                path.write_bytes(content)
                files[role] = nib.load(path)
            if len(case_names) != 1 or any(key not in files for key in MODALITIES):
                raise ValueError("Cần đủ FLAIR, T1, T1ce và T2 của cùng một ca.")
            first = files["flair"]
            if first.ndim != 3 or first.shape[:2] != (240, 240) or not 1 <= first.shape[2] <= 200:
                raise ValueError("Cần dữ liệu 3D đã tiền xử lý theo lưới BraTS 240 × 240.")
            if any(img.shape != first.shape or not np.allclose(img.affine, first.affine, atol=1e-4)
                   for img in files.values()):
                raise ValueError("Bốn chuỗi và nhãn cần cùng kích thước và cùng lưới không gian.")
            volumes = []
            for role in MODALITIES:
                volume = files[role].get_fdata(dtype=np.float32)
                if not np.isfinite(volume).all():
                    raise ValueError("Ảnh MRI chứa giá trị không hợp lệ.")
                volumes.append(self.normalize(volume))
            stack = np.stack(volumes).astype(np.float32, copy=False)
            labels = None
            initial = first.shape[2] // 2
            if "seg" in files:
                label = np.asarray(files["seg"].dataobj)
                if not np.isin(label, (0, 1, 2, 4)).all():
                    raise ValueError("Nhãn chuẩn BraTS 2020 chỉ dùng mã 0, 1, 2 và 4.")
                labels = label.astype(np.uint8)
                counts = (labels == 4).sum(axis=(0, 1))
                if not counts.any():
                    counts = (labels > 0).sum(axis=(0, 1))
                if counts.any():
                    initial = int(counts.argmax())
        token = uuid4().hex
        with self.lock:
            self.cached_frame.cache_clear()
            self.cases = {token: (stack, labels, initial)}
        return {"token": token, "name": case_names.pop()}

    def frame(self, case_id, index):
        with self.lock:
            if case_id not in self.cases:
                raise ValueError("Hãy import lại ca MRI.")
            return self.cached_frame(case_id, index)

    @lru_cache(maxsize=36)
    def cached_frame(self, case_id, index):
        stack, labels, initial = self.cases[case_id]
        depth = stack.shape[3]
        index = initial if index is None else index
        if not 0 <= index < depth:
            raise ValueError(f"Chỉ số lát phải nằm trong khoảng 0–{depth - 1}.")

        sample = np.ascontiguousarray(stack[:, :, :, index])
        tensor = torch.from_numpy(sample[None]).to(self.device)
        with torch.inference_mode():
            prediction = (self.model(tensor).sigmoid() > THRESHOLD)[0].cpu().numpy()
        reference = None
        if labels is not None:
            label = labels[:, :, index]
            reference = np.stack((label > 0, np.isin(label, (1, 4)), label == 4))

        # Apply the same rotation for the display image and both mask sets.
        images = {
            name: png_data(np.rot90(np.where(plane != 0, np.clip((plane + 2) / 4.5, 0, 1) * 255, 155).astype(np.uint8)))
            for name, plane in zip(MODALITIES, sample)
        }
        masks = {
            name: png_data(np.rot90(np.moveaxis(mask, 0, -1)).astype(np.uint8) * 255)
            for name, mask in (("prediction", prediction), ("reference", reference)) if mask is not None
        }
        scores = {
            region: round(calc_dice_3d(p, r) * 100, 2) if p.any() or r.any() else None
            for region, p, r in zip(REGIONS, prediction, reference)
        } if reference is not None else dict.fromkeys(REGIONS)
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

        def do_POST(self):
            if urlsplit(self.path).path != "/api/import":
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy trang."})
                return
            origin = self.headers.get("Origin")
            local_url = f"http://127.0.0.1:{self.server.server_port}"
            if origin and origin not in (local_url, local_url.replace("127.0.0.1", "localhost")):
                self.send_json(HTTPStatus.FORBIDDEN, {"error": "Chỉ chấp nhận import từ giao diện cục bộ."})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 128 * 1024 * 1024:
                    raise ValueError("Ca MRI phải có dung lượng tối đa 128 MiB.")
                payload = self.rfile.read(size)
                info = viewer.import_case(self.headers.get("Content-Type", ""), payload)
            except (ValueError, OSError, nib.filebasedimages.ImageFileError) as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": f"Không thể import ca MRI. {error}"})
                return
            self.send_json(HTTPStatus.OK, info)

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path in ASSETS:
                filename, content_type = ASSETS[route.path]
                self.send(HTTPStatus.OK, content_type, (STATIC / filename).read_bytes())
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
    parser.add_argument("--port", type=int, default=8876)
    default_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default_device)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        viewer = SliceViewer(args.device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Không thể khởi động demo: {error}\n")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(viewer))
    except OSError as error:
        parser.exit(1, f"Không thể mở cổng {args.port}: {error}\n")
    with server:
        print(f"BraTS Viewer · Import ca MRI · {args.device} · http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
