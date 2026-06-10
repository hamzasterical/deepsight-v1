"""
DeepSight — Fast Threshold Calibration Script
=============================================
Fixes the "everything predicted as FORGED" problem by finding the
optimal confidence threshold that balances Authentic vs Forged accuracy.

NO retraining. Runs in ~2 minutes on CPU.
Automatically updates configs/config.yaml with the best threshold.

Usage:
    .venv\\Scripts\\python.exe calibrate_threshold.py
    .venv\\Scripts\\python.exe calibrate_threshold.py --metric balanced  (default)
    .venv\\Scripts\\python.exe calibrate_threshold.py --metric f1
    .venv\\Scripts\\python.exe calibrate_threshold.py --dry-run
"""

import re
import sys
import argparse
from pathlib import Path

# Ensure project root is on the path before importing src.* modules
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

from src.inference.predictor import Predictor
from src.models.dual_branch import DualBranchModel


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".tif", ".webp", ".heic", ".heif")


def load_config(path="configs/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_threshold_to_config(threshold: float, path="configs/config.yaml"):
    with open(path, "r") as f:
        content = f.read()
    updated = re.sub(
        r"(confidence_threshold\s*:\s*)[\d.]+",
        lambda m: f"{m.group(1)}{threshold:.2f}",
        content,
    )
    with open(path, "w") as f:
        f.write(updated)
    print(f"\n✅  configs/config.yaml updated → confidence_threshold: {threshold:.2f}")


def load_model(config):
    ckpt_path = "models/checkpoints/best_model.pth"
    print(f"Loading model from {ckpt_path} ...")
    model = DualBranchModel()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return Predictor(model, config=config, confidence_threshold=0.5)


def collect_samples(max_per_class=300, min_kb=6.0):
    raw = Path("data/raw/CASIA_v2")
    samples = []

    # Authentic
    for name in ["Au", "Au_jpg", "au", "au_jpg"]:
        d = raw / name
        if d.exists():
            count = 0
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() in SUPPORTED_EXT and p.stat().st_size >= min_kb * 1024:
                    samples.append((str(p), 0, "Authentic"))
                    count += 1
                    if count >= max_per_class:
                        break
            break

    # Tampered
    for name in ["Tp", "Tp_jpg", "tp", "tp_jpg"]:
        d = raw / name
        if d.exists():
            count = 0
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() in SUPPORTED_EXT and p.stat().st_size >= min_kb * 1024:
                    samples.append((str(p), 1, "Tampered"))
                    count += 1
                    if count >= max_per_class:
                        break
            break

    return samples


# ─────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────
def run_inference(predictor, samples):
    scores, labels = [], []
    n = len(samples)
    print(f"\nRunning inference on {n} samples...")
    print("─" * 50)
    for i, (path, label, ftype) in enumerate(samples):
        prob = None
        try:
            result = predictor.predict_from_path(path)
            prob = result["confidence"] / 100.0
            scores.append(prob)
            labels.append(label)
        except Exception:
            pass
        if prob is not None and ((i + 1) % 100 == 0 or i == 0):
            print(f"  {i+1:>4}/{n}  last: {ftype} → {prob:.3f}")
    return np.array(labels), np.array(scores)


def find_best_threshold(labels, scores, metric="balanced"):
    """
    Sweep thresholds and find the one that maximises the chosen metric.

    metric options:
      'balanced'  — (sensitivity + specificity) / 2   ← fixes the FP problem
      'f1'        — standard F1 score
      'youden'    — Youden's J = sensitivity + specificity - 1
    """
    authentic_idx = np.where(labels == 0)[0]
    tampered_idx  = np.where(labels == 1)[0]

    thresholds = np.arange(0.10, 0.96, 0.01)
    results = []

    for t in thresholds:
        preds = (scores >= t).astype(int)

        # sensitivity = recall on tampered (TP / all tampered)
        if len(tampered_idx) > 0:
            sensitivity = preds[tampered_idx].mean()
        else:
            sensitivity = 0.0

        # specificity = correct on authentic (TN / all authentic)
        if len(authentic_idx) > 0:
            specificity = (1 - preds[authentic_idx]).mean()
        else:
            specificity = 0.0

        balanced_acc = (sensitivity + specificity) / 2.0
        youden_j     = sensitivity + specificity - 1.0
        f1           = f1_score(labels, preds, zero_division=0)
        overall_acc  = (preds == labels).mean()

        results.append({
            "threshold": t,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_acc": balanced_acc,
            "youden_j": youden_j,
            "f1": f1,
            "accuracy": overall_acc,
        })

    # Sort by chosen metric
    sort_key = {
        "balanced": "balanced_acc",
        "f1": "f1",
        "youden": "youden_j",
    }.get(metric, "balanced_acc")

    best = max(results, key=lambda r: r[sort_key])
    return best, results


def print_report(labels, scores, results, best, metric, old_threshold=0.45):
    auth_count = int((labels == 0).sum())
    tamp_count = int((labels == 1).sum())

    print("\n" + "=" * 68)
    print("  DEEPSIGHT — THRESHOLD CALIBRATION REPORT")
    print("=" * 68)
    print(f"  Samples: {len(labels)}  |  Authentic: {auth_count}  |  Tampered: {tamp_count}")
    print(f"  Optimising for: {metric.upper()}")
    print("=" * 68)
    print(f"\n{'Threshold':>10}  {'Sensitivity':>12}  {'Specificity':>12}  {'Balanced':>9}  {'F1':>7}  {'Acc':>7}")
    print("─" * 68)

    # Print every 5th threshold for readability, plus the best.
    # Use round() to avoid floating-point modulo precision issues with np.arange.
    best_t = best["threshold"]
    shown = {r["threshold"] for r in results if round(r["threshold"] * 20) % 1 == 0}
    shown.add(best_t)

    for r in results:
        if r["threshold"] not in shown:
            continue
        marker = "  ◀ BEST" if r["threshold"] == best_t else ""
        print(
            f"  {r['threshold']:>8.2f}  "
            f"{r['sensitivity']:>11.1%}  "
            f"{r['specificity']:>11.1%}  "
            f"{r['balanced_acc']:>8.1%}  "
            f"{r['f1']:>6.4f}  "
            f"{r['accuracy']:>6.1%}"
            f"{marker}"
        )

    print("─" * 68)
    print(f"\n  BEST THRESHOLD: {best_t:.2f}")
    print(f"    Sensitivity  (tampered caught) : {best['sensitivity']:.1%}")
    print(f"    Specificity  (authentic passed) : {best['specificity']:.1%}")
    print(f"    Balanced Accuracy               : {best['balanced_acc']:.1%}")
    print(f"    F1 Score                        : {best['f1']:.4f}")
    print(f"    Overall Accuracy                : {best['accuracy']:.1%}")

    # Compare with the threshold that was in config before this run
    print(f"\n  IMPROVEMENT vs. PREVIOUS THRESHOLD ({old_threshold:.2f}):")
    old = next((r for r in results if abs(r["threshold"] - old_threshold) < 0.005), None)
    if old:
        spec_gain = best["specificity"] - old["specificity"]
        sens_loss = old["sensitivity"] - best["sensitivity"]
        print(f"    Authentic FP rate:  {1-old['specificity']:.1%}  →  {1-best['specificity']:.1%}  "
              f"({'−' if spec_gain >= 0 else '+'}{abs(spec_gain):.1%} false positives)")
        print(f"    Tampered recall:    {old['sensitivity']:.1%}  →  {best['sensitivity']:.1%}  "
              f"({'−' if sens_loss >= 0 else '+'}{abs(sens_loss):.1%} detection)")
        print(f"    Balanced accuracy:  {old['balanced_acc']:.1%}  →  {best['balanced_acc']:.1%}")
    print("=" * 68)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Calibrate DeepSight confidence threshold")
    parser.add_argument("--metric", choices=["balanced", "f1", "youden"], default="balanced",
                        help="Metric to optimise (default: balanced accuracy)")
    parser.add_argument("--max-samples", type=int, default=300,
                        help="Max samples per class (default: 300)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't update config.yaml, just print results")
    args = parser.parse_args()

    config = load_config()
    predictor = load_model(config)

    samples = collect_samples(max_per_class=args.max_samples)
    print(f"Collected {len(samples)} samples  "
          f"({sum(1 for _,l,_ in samples if l==0)} authentic, "
          f"{sum(1 for _,l,_ in samples if l==1)} tampered)")

    labels, scores = run_inference(predictor, samples)

    if len(labels) == 0:
        print("ERROR: No samples could be processed.")
        sys.exit(1)

    # Capture the threshold currently in config BEFORE we overwrite it
    old_threshold = float(config.get("inference", {}).get("confidence_threshold", 0.45))

    best, all_results = find_best_threshold(labels, scores, metric=args.metric)
    print_report(labels, scores, all_results, best, metric=args.metric, old_threshold=old_threshold)

    if not args.dry_run:
        save_threshold_to_config(round(best["threshold"], 2))
        print(f"\n  Restart your API server to apply the new threshold.")
    else:
        print(f"\n  DRY RUN — config.yaml NOT modified.")
        print(f"  To apply, run without --dry-run flag.")


if __name__ == "__main__":
    main()
