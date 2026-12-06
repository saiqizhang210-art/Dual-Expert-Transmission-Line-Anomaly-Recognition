"""Verify archived decisions and Table 4 metrics without GPU or third-party packages."""
import csv
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, stdev
from math import isclose

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "historical_snapshot/runs/stage11d6_v3_final_reinference_paired_comparison"
CLASSES = ("broken", "foreign", "bird")
THRESHOLDS = (0.30, 0.25, 0.25)

def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def decide(row):
    scores = [float(row["score_" + c]) for c in CLASSES]
    valid = [i for i, (s, t) in enumerate(zip(scores, THRESHOLDS)) if s >= t]
    return CLASSES[max(valid, key=scores.__getitem__)] if valid else "review"

def metrics(rows):
    normal = [r for r in rows if r["gt_name"] == "normal"]
    anomaly = [r for r in rows if r["gt_name"] != "normal"]
    accepted = [r for r in anomaly if r["prediction_name"] != "review"]
    good = sum(r["prediction_name"] == r["gt_name"] for r in accepted)
    false = sum(r["prediction_name"] != "review" for r in normal)
    out = {"anomaly_coverage": len(accepted)/len(anomaly),
           "selective_accuracy": good/len(accepted), "accepted_errors": len(accepted)-good,
           "normal_fpr": false/len(normal),
           "combined_automatic_accuracy": (good+len(normal)-false)/len(rows)}
    for c in CLASSES:
        subset = [r for r in anomaly if r["gt_name"] == c]
        out[c+"_recall"] = sum(r["prediction_name"] == c for r in subset)/len(subset)
    out["macro_recall"] = mean(out[c+"_recall"] for c in CLASSES)
    return out

def main():
    rows = read("all_methods_fixed201_reinference.csv")
    groups = defaultdict(list)
    for r in rows:
        assert decide(r) == r["prediction_name"], (r["method"], r["seed"], r["image_key"])
        groups[r["method"], r["seed"]].append(r)
    assert len(rows) == 2412 and len(groups) == 12
    ref = {(r["method"], r["seed"]):r for r in read("system_metrics_per_seed.csv")}
    summaries = {r["method"]:r for r in read("system_metrics_mean_std.csv")}
    by_method = defaultdict(list)
    for key, group in groups.items():
        assert len(group) == len({r["image_key"] for r in group}) == 201
        assert Counter(r["gt_name"] for r in group) == {"broken":59,"foreign":15,"bird":12,"normal":115}
        m = metrics(group)
        for k, v in m.items():
            assert isclose(v, float(ref[key][k]), rel_tol=1e-10, abs_tol=1e-12), (key,k,v)
        by_method[key[0]].append(m)
    for name, ms in by_method.items():
        assert len(ms) == 3
        for k in ms[0]:
            vals = [m[k] for m in ms]
            for suffix, v in [("mean", mean(vals)), ("std", stdev(vals))]:
                assert isclose(v, float(summaries[name][k+"_"+suffix]), rel_tol=1e-10, abs_tol=1e-12), (name,k,suffix,v)
        print(f"{name}: Combined Accuracy {100*mean(m['combined_automatic_accuracy'] for m in ms):.2f}%")
    print("PASS: 2412 archived decisions, 12 per-seed metric rows, 4 mean/std rows.")
    print("Historical evaluation only; not independent generalization validation.")

if __name__ == "__main__":
    main()
