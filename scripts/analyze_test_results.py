"""
Mô tả: Phân tích bổ sung trên 39 ca kiểm thử BraTS 2020 cho Chương 3 của báo cáo.
    stats   : kiểm định Wilcoxon theo ca (có hiệu chỉnh Holm) và kết quả Exp041 theo HGG/LGG.
              Chỉ đọc outputs/expNNN/results.json, name_mapping.csv và tệp nhãn.
    nesting : chạy lại checkpoint đã lưu, so Dice theo ca với results.json và đếm voxel vi phạm ET ⊆ TC ⊆ WT
              trên mặt nạ sau ngưỡng (không hậu xử lý), đúng như khi tính bảng Dice.
    voxel-summary : tổng hợp TP, FP, FN cho TC và ET từ hồ sơ lồng nhau và nhãn.
    timing  : đo thời gian suy luận Exp041 trên thiết bị hiện có (MPS/CUDA/CPU).
Đầu ra: outputs/analysis/*.json
Ví dụ:
    python scripts/analyze_test_results.py stats
    python scripts/analyze_test_results.py nesting --exps exp034 exp035 exp040 exp041 exp043
    python scripts/analyze_test_results.py voxel-summary
    python scripts/analyze_test_results.py timing --repeats 3 --tta-repeats 1
"""
import argparse
import csv
import glob
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_DIR = os.path.join("outputs", "analysis")
REGIONS = ("WT", "TC", "ET")
PAIRS = [  # (sau, trước, thay đổi được kiểm định)
    ("exp035", "exp034", "Thêm loss phân cấp (hợp nhất chung–riêng, ba đầu ra)"),
    ("exp041", "exp040", "Ba đầu ra và loss phân cấp (ResNet34 U-Net)"),
    ("exp041", "exp035", "So sánh hai kiến trúc phân đoạn"),
    ("exp041", "exp042", "Bỏ lấy mẫu 3:1"),
    ("exp041", "exp043", "Bỏ BCE có trọng số"),
    ("exp039", "exp035", "Thêm TTA trên checkpoint Exp035"),
    ("exp024", "exp022", "Thêm ngưỡng theo vùng"),
]


def load_per_subject(exp):
    with open(os.path.join("outputs", exp, "results.json")) as f:
        return {p["subject_id"]: p for p in json.load(f)["per_subject"]}


def case_mean(p, metric="DICE"):
    return float(np.mean([p[metric][r] for r in REGIONS]))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def find_seg(case_dir):
    files = [f for f in glob.glob(os.path.join(case_dir, "*")) if "seg" in os.path.basename(f).lower()]
    if not files:
        raise FileNotFoundError(case_dir)
    return files[0]


def cmd_stats(args):
    import nibabel as nib
    import scipy
    from scipy.stats import mannwhitneyu, wilcoxon

    pairs = []
    for after, before, label in PAIRS:
        A, B = load_per_subject(after), load_per_subject(before)
        ids = sorted(A)
        assert set(A) == set(B), (after, before)
        row = {"after": after, "before": before, "change": label, "n": len(ids), "dice": {}}
        for key in REGIONS + ("Mean",):
            a = np.array([case_mean(A[i]) if key == "Mean" else A[i]["DICE"][key] for i in ids])
            b = np.array([case_mean(B[i]) if key == "Mean" else B[i]["DICE"][key] for i in ids])
            d = a - b
            row["dice"][key] = {
                "mean_diff_pp": float(100 * d.mean()),
                "n_better": int((d > 1e-12).sum()),
                "n_worse": int((d < -1e-12).sum()),
                "p_wilcoxon": float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0,
            }
        pairs.append(row)
    for row, p_adj in zip(pairs, holm([r["dice"]["Mean"]["p_wilcoxon"] for r in pairs])):
        row["dice"]["Mean"]["p_holm"] = p_adj

    grade = {r["BraTS_2020_subject_ID"]: r["Grade"] for r in csv.DictReader(open(args.name_mapping))}
    per = load_per_subject("exp041")
    et_vox = {sid: int((nib.load(find_seg(os.path.join(args.data_dir, sid))).get_fdata() == 4).sum()) for sid in per}
    groups = {}
    for g in ("HGG", "LGG"):
        s = [p for sid, p in per.items() if grade[sid] == g]
        groups[g] = {
            "n": len(s),
            "dice_mean_pct": {r: float(100 * np.mean([p["DICE"][r] for p in s])) for r in REGIONS},
            "dice_median_pct": {r: float(100 * np.median([p["DICE"][r] for p in s])) for r in REGIONS},
            "mean_dice_pct": float(100 * np.mean([case_mean(p) for p in s])),
            "hd95_mean_mm": {r: float(np.mean([p["HD95"][r] for p in s])) for r in REGIONS},
            "hd95_median_mm": {r: float(np.median([p["HD95"][r] for p in s])) for r in REGIONS},
            "et_label_voxels_median": float(np.median([et_vox[p["subject_id"]] for p in s])),
            "cases_empty_et_label": sorted(p["subject_id"] for p in s if et_vox[p["subject_id"]] == 0),
            "cases_hd95_et_penalty": sorted(p["subject_id"] for p in s if p["HD95"]["ET"] > 370),
        }
    lgg_no_pen = [p["HD95"]["ET"] for sid, p in per.items() if grade[sid] == "LGG" and p["HD95"]["ET"] <= 370]
    groups["LGG"]["hd95_et_mean_mm_without_penalty"] = float(np.mean(lgg_no_pen))
    H = [p for sid, p in per.items() if grade[sid] == "HGG"]
    L = [p for sid, p in per.items() if grade[sid] == "LGG"]
    mwu = {r: float(mannwhitneyu([p["DICE"][r] for p in H], [p["DICE"][r] for p in L]).pvalue) for r in REGIONS}
    worst8 = sorted(per.values(), key=case_mean)[:8]

    out = {
        "note": "Wilcoxon signed-rank hai phía (scipy mặc định, bỏ cặp chênh 0); Holm trên 7 phép so sánh Mean Dice. "
                "mean_diff_pp tính trực tiếp từ Dice theo ca, có thể lệch 0,01 đpt so với hiệu của các giá trị đã làm tròn.",
        "scipy": scipy.__version__,
        "pairs": pairs,
        "exp041_by_grade": groups,
        "exp041_grade_mannwhitney_p": mwu,
        "exp041_worst8": [(p["subject_id"], grade[p["subject_id"]]) for p in worst8],
    }
    path = os.path.join(OUT_DIR, "stats_exp041.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
    print("saved", path)


def _evaluator(exp, data_dir, device):
    import torch
    import yaml
    from scripts.evaluate_brats2023 import get_model_architecture
    from src.engine.evaluator import Evaluator

    cfg = yaml.safe_load(open(os.path.join("configs", exp + ".yaml")))
    cfg["data"]["root_dir"] = data_dir
    res = json.load(open(os.path.join("outputs", exp, "results.json")))
    ids = [p["subject_id"] for p in res["per_subject"]]
    model = get_model_architecture(cfg, device)
    ckpt = res.get("checkpoint_path") or os.path.join("outputs", exp, "best_model.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return Evaluator(model, cfg, device, ids), res, ids


def _device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def _sync(device):
    import torch
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def cmd_nesting(args):
    import torch
    device = _device(args.device)
    for exp in args.exps:
        ev, res, ids = _evaluator(exp, args.data_dir, device)
        assert not res["evaluation"].get("tta", {}).get("enabled") and not res["evaluation"].get("postprocess", {}).get("enabled")
        ref = {p["subject_id"]: p["DICE"] for p in res["per_subject"]}
        rows = []
        with torch.no_grad():
            for sid in ids:
                stack, gt, sp = ev._load_subject(sid)
                pred = ev._apply_thresholds(ev._predict_prob_volume(stack), res["evaluation"]["thresholds"])
                dice = ev._score_subject(sid, pred, gt, sp, include_hd95=False)["DICE"]
                wt, tc, et = pred[:, 0] > 0, pred[:, 1] > 0, pred[:, 2] > 0
                rows.append({"subject_id": sid, "dice": dice, "dice_results_json": ref[sid],
                             "et_outside_tc": int((et & ~tc).sum()), "tc_outside_wt": int((tc & ~wt).sum()),
                             "et_pred_voxels": int(et.sum()), "tc_pred_voxels": int(tc.sum())})
        tot = lambda k: sum(r[k] for r in rows)
        summary = {
            "exp": exp, "device": str(device), "n_cases": len(rows),
            "max_abs_dice_diff_vs_results_json": max(abs(r["dice"][k] - r["dice_results_json"][k]) for r in rows for k in REGIONS),
            "cases_et_outside_tc": sum(r["et_outside_tc"] > 0 for r in rows),
            "voxels_et_outside_tc": tot("et_outside_tc"),
            "pct_of_predicted_et": 100 * tot("et_outside_tc") / tot("et_pred_voxels"),
            "cases_tc_outside_wt": sum(r["tc_outside_wt"] > 0 for r in rows),
            "voxels_tc_outside_wt": tot("tc_outside_wt"),
            "pct_of_predicted_tc": 100 * tot("tc_outside_wt") / tot("tc_pred_voxels"),
        }
        path = os.path.join(OUT_DIR, "nesting_%s.json" % exp)
        json.dump({"summary": summary, "per_subject": rows}, open(path, "w"), indent=1)
        print(json.dumps(summary), flush=True)



def cmd_voxel_summary(args):
    import nibabel as nib

    reference = load_per_subject("exp041")
    with open(os.path.join(OUT_DIR, "nesting_exp041.json")) as stream:
        cases = json.load(stream)["per_subject"]
    if {row["subject_id"] for row in cases} != set(reference) or len(cases) != len(reference):
        raise ValueError("Danh sách ca trong hai hồ sơ Exp041 không khớp.")

    totals = {"TC": [0, 0, 0], "ET": [0, 0, 0]}
    et_status = {"empty": 0, "miss": 0, "false": 0, "present": 0, "disjoint": 0}
    for row in cases:
        sid = row["subject_id"]
        path = find_seg(os.path.join(args.data_dir, sid))
        labels = np.asanyarray(nib.load(path).dataobj)
        masks = {"TC": (labels == 1) | (labels == 4), "ET": labels == 4}
        for region, mask in masks.items():
            truth = int(mask.sum())
            predicted = row[f"{region.lower()}_pred_voxels"]
            dice = reference[sid]["DICE"][region]
            overlap = round(dice * (truth + predicted) / 2)
            checked = 2 * overlap / (truth + predicted) if truth + predicted else 1.0
            if not 0 <= overlap <= min(truth, predicted) or abs(checked - dice) >= 1e-6:
                raise ValueError(f"Không khôi phục được TP từ Dice của {sid}, vùng {region}.")
            tp, fp, fn = totals[region]
            totals[region] = [tp + overlap, fp + predicted - overlap, fn + truth - overlap]
            if region == "ET":
                status = {
                    (False, False): "empty", (True, False): "miss",
                    (False, True): "false", (True, True): "present",
                }[bool(truth), bool(predicted)]
                et_status[status] += 1
                if status == "present" and overlap == 0:
                    et_status["disjoint"] += 1

    summary = {"exp": "exp041", "split": "BraTS 2020 test", "n_cases": len(cases),
               "counts_by_region": totals, "count_columns": ["TP", "FP", "FN"], "et_status": et_status}
    path = os.path.join(OUT_DIR, "voxel_summary_exp041.json")
    with open(path, "w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary))

def cmd_timing(args):
    import torch
    device = _device(args.device)
    runs = []
    for tta, repeats in ((False, args.repeats), (True, args.tta_repeats)):
        for rep in range(repeats):
            ev, res, ids = _evaluator("exp041", args.data_dir, device)
            ev.eval_cfg = {"tta": {"enabled": tta, "flips": ["none", "h", "w", "hw"]}}
            ids = ids[: args.max_cases] if args.max_cases else ids
            load_t, fwd_t = [], []
            with torch.no_grad():
                stack, _, _ = ev._load_subject(ids[0])
                ev._predict_prob_volume(stack[:16])  # khởi động, không tính giờ
                _sync(device)
                for sid in ids:
                    t0 = time.perf_counter()
                    stack, _, _ = ev._load_subject(sid)
                    t1 = time.perf_counter()
                    ev._predict_prob_volume(stack)  # 155 lát, batch 16, sigmoid, chuyển về CPU
                    _sync(device)
                    t2 = time.perf_counter()
                    load_t.append(t1 - t0)
                    fwd_t.append(t2 - t1)
            run = {"tta": tta, "repeat": rep, "n_cases": len(ids), "load_mean_s": float(np.mean(load_t)),
                   "forward_mean_s": float(np.mean(fwd_t)), "forward_std_s": float(np.std(fwd_t)),
                   "forward_per_slice_ms": float(1000 * np.mean(fwd_t) / stack.shape[0])}
            runs.append(run)
            print(json.dumps(run), flush=True)
    out = {
        "method": "time.perf_counter quanh Evaluator._predict_prob_volume cho cả 155 lát của một ca (batch 16, gồm sigmoid và chuyển "
                  "xác suất về CPU); đồng bộ thiết bị (torch.mps/cuda.synchronize) trước khi dừng đồng hồ; một batch khởi động "
                  "trước mỗi lượt không tính giờ; thời gian đọc NIfTI và chuẩn hóa đo riêng.",
        "device": str(device), "platform": platform.platform(), "processor": platform.processor(),
        "torch": torch.__version__, "runs": runs,
    }
    path = os.path.join(OUT_DIR, "timing_exp041_%s.json" % device.type)
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="demo_cases", help="Thư mục chứa 39 ca kiểm thử (mỗi ca một thư mục NIfTI)")
    ap.add_argument("--device", default="auto")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--name-mapping", default="MRI dataset/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/name_mapping.csv")
    n = sub.add_parser("nesting")
    n.add_argument("--exps", nargs="+", default=["exp034", "exp035", "exp040", "exp041", "exp043"])
    sub.add_parser("voxel-summary")
    t = sub.add_parser("timing")
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--tta-repeats", type=int, default=1)
    t.add_argument("--max-cases", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    {"stats": cmd_stats, "nesting": cmd_nesting, "timing": cmd_timing, "voxel-summary": cmd_voxel_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
