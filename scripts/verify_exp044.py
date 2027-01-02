"""Read-only verification of the local Exp052 v1 archive restored as Exp044.

Run from the repository root with python -m scripts.verify_exp044.
No MRI data, CUDA, or Mamba installation is needed for this log check.
"""
import hashlib
import json
from pathlib import Path
from statistics import mean

import yaml
from scipy.stats import wilcoxon

from src.utils.provenance import config_hash, subject_split_signature


RUN = Path("outputs/exp044")
ARCHIVE = RUN / "original_exp052"
REGIONS = ("WT", "TC", "ET")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, label):
    if not condition:
        raise ValueError(f"Exp044 verification failed: {label}")


def verify():
    original = read(ARCHIVE / "results.json")
    restored = read(RUN / "results.json")
    metadata = read(RUN / "best_model_meta.json")
    manifest = read(RUN / "run_manifest.json")
    diagnostic = read(ARCHIVE / "diagnostic_results.json")
    history = read(RUN / "history.json")
    for path, digest in [
        (ARCHIVE / "results.json", "580ba45f93841e659bfa4d41fdd3e20332554e265b8268144b0c2efbfe67d2a7"),
        (RUN / "best_model.pth", "f58c4c3e3245d23292b2efef7ab3ce79dbcce871d3f806b945d7f042973ee0c9"),
    ]:
        sha = hashlib.sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1048576), b""):
                sha.update(chunk)
        check(sha.hexdigest() == digest, path.name)

    old = yaml.safe_load((ARCHIVE / "exp052.yaml").read_text(encoding="utf-8"))
    new = yaml.safe_load(Path("configs/exp044.yaml").read_text(encoding="utf-8"))
    check(new == dict(old, exp_name="exp044", description=new["description"]), "YAML")
    # The Kaggle notebook substituted the dataset path before recording its hash.
    old["data"]["root_dir"] = diagnostic["data_root"]
    provenance = original["provenance"]
    splits = manifest["subjects"]
    check([len(splits[k]) for k in ("train", "validation", "test")] == [294, 36, 39],
          "split sizes")
    for record in (metadata, manifest, provenance, provenance["checkpoint"]):
        check(record["config_sha256"] == config_hash(old), "original configuration")
        check(record["split_sha256"] == subject_split_signature(splits), "patient split")
    scores = history["val_dice"]
    check(len(scores) == 30 and max(scores) == metadata["score"], "validation history")
    check(scores.index(max(scores)) + 1 == metadata["epoch"] == 28, "checkpoint epoch")
    check(restored["experiment_name"] == "exp044" and restored["source_experiment"] == "exp052", "alias")
    for key in ("per_subject", "metrics", "evaluation", "split", "status"):
        check(original[key] == restored[key], key)
    check(original["split"] == "test" and original["status"] == "done", "evaluation")
    rows = {row["subject_id"]: row for row in original["per_subject"]}
    check(len(rows) == len(original["per_subject"]) == 39 and set(rows) == set(splits["test"]), "39 cases")
    for ref in diagnostic["per_subject"]:
        row = ref["adapter_on"]
        for metric in ("DICE", "HD95"):
            check(row[metric] == rows[row["subject_id"]][metric], "adapter diagnostic")

    print(f"Exp044: {len(rows)} test cases, best epoch {metadata['epoch']}")
    for metric, scale in (("DICE", 100), ("HD95", 1)):
        values = {k: mean(row[metric][k] for row in rows.values()) * scale for k in REGIONS}
        values["Mean"] = mean(values.values())
        for key, value in values.items():
            check(round(value, 2) == original["metrics"][metric][key], f"{metric} {key}")
        print(metric, " ".join(f"{key}={v:.2f}" for key, v in values.items()))

    for name in ("exp027", "exp041"):
        reference = read(Path("outputs") / name / "results.json")["per_subject"]
        check(len(reference) == 39 and {r["subject_id"] for r in reference} == set(rows), name)
        diffs = [mean(rows[r["subject_id"]]["DICE"][k] - r["DICE"][k] for k in REGIONS)
                 for r in reference]
        print(f"Exp044 vs {name}: {100 * mean(diffs):+.2f} pp, higher on {sum(d > 0 for d in diffs)}/39")
        if name == "exp041":
            p = wilcoxon(diffs, alternative="two-sided").pvalue
            print(f"Paired Wilcoxon vs exp041 (unadjusted, outside Holm family): p={p:.3f}")


if __name__ == "__main__":
    try:
        verify()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"Missing local file: {exc.filename}. This check requires the original "
            "Exp044 archive, checkpoint and comparison results. See docs/EXP044.md."
        ) from exc
