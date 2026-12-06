"""Paired bootstrap confidence intervals for the headline comparisons in the dissertation.

The five seeds of a configuration share one test split, so seed spread only measures training noise. This script
measures the other source of uncertainty, which images happen to be in the test set: it resamples the test images
(suspicious and non-suspicious separately, so the class mix stays fixed), recomputes each configuration's metrics on
every resample exactly as report.py does (mean over seeds of sensitivity and specificity, GM of the means, mean AUROC),
and reports a 95% percentile interval for each metric and for the difference between two configurations. The same
resampled images are used for both configurations of a pair, so the comparison is paired.

Usage: python src/significance.py            # writes results/tables/significance.{csv,md}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("results/manifest_train5")
OUT = Path("results/tables")
B = 2000

# (label, baseline run, comparison run)
PAIRS = [
    ("Geometric vs no augmentation (BCE)", "mobilevitv2_none_bce", "mobilevitv2_geometric_bce"),
    ("NIQE weighting vs baseline", "mobilevitv2_none_bce", "mobilevitv2_none_bce_niqe"),
    ("CLIP-IQA weighting vs baseline", "mobilevitv2_none_bce", "mobilevitv2_none_bce_clipiqa"),
    ("Undersampling vs baseline", "mobilevitv2_none_bce", "mobilevitv2_none_bce_under"),
    ("Weighted CE vs baseline", "mobilevitv2_none_bce", "mobilevitv2_none_wce"),
    ("Balanced Mix-up 0.1 vs baseline", "mobilevitv2_none_bce", "mobilevitv2_none_bce_mixup0.1"),
    ("Undersampling vs weighted CE", "mobilevitv2_none_wce", "mobilevitv2_none_bce_under"),
    ("KD Swin-B b=1.0 vs recipe", "mobilevitv2_geometric_wce", "mobilevitv2_geometric_wce_kd-swin_b-b1.0"),
    ("KD Swin-B b=0.5 vs recipe", "mobilevitv2_geometric_wce", "mobilevitv2_geometric_wce_kd-swin_b-b0.5"),
    ("KD ViT-B/16 b=1.0 vs recipe", "mobilevitv2_geometric_wce", "mobilevitv2_geometric_wce_kd-vit_b16-b1.0"),
]


def load(run: Path, split="test"):
    """seeds x images probability matrix and the labels, aligned on image id."""
    frames = [pd.read_csv(f).set_index("id").sort_index() for f in sorted(run.glob(f"seed*_{split}_preds.csv"))]
    y = frames[0]["label"].to_numpy().astype(int)
    p = np.stack([f["prob"].to_numpy() for f in frames])
    return y, p


def metrics(y, p):
    pred = p >= 0.5
    pos, neg = y == 1, y == 0
    sens = (pred[:, pos]).mean(1).mean()
    spec = (~pred[:, neg]).mean(1).mean()
    auc = np.mean([roc_auc_score(y, s) for s in p])
    return np.array([sens, spec, np.sqrt(sens * spec), auc]) * 100


def resamples(y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(B):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    rows = []
    names = ["Sens", "Spec", "GM", "AUROC"]
    for label, a, b in PAIRS:
        ya, pa = load(ROOT / a)
        yb, pb = load(ROOT / b)
        assert (ya == yb).all(), "runs must share the test split"
        point = metrics(yb, pb) - metrics(ya, pa)
        diffs = np.array([metrics(yb[i], pb[:, i]) - metrics(ya[i], pa[:, i]) for i in resamples(ya, rng)])
        for k, n in enumerate(names[2:], start=2):
            lo, hi = ci(diffs[:, k])
            rows.append({"Comparison": label, "Metric": n, "Difference": round(point[k], 2),
                         "95% CI": f"[{lo:.1f}, {hi:.1f}]", "Excludes 0": "yes" if lo > 0 or hi < 0 else "no"})
    # held-in vs held-out source for the recipe: separate image sets, so intervals per set, not a paired difference
    ext = Path("results/manifest_external/mobilevitv2_geometric_wce")
    for split, name in [("test", "held-in Mendeley test"), ("external", "held-out Kaggle source")]:
        y, p = load(ext, split)
        point = metrics(y, p)
        boot = np.array([metrics(y[i], p[:, i]) for i in resamples(y, rng)])
        lo, hi = ci(boot[:, 3])
        rows.append({"Comparison": f"Recipe AUROC on {name}", "Metric": "AUROC", "Difference": round(point[3], 2),
                     "95% CI": f"[{lo:.1f}, {hi:.1f}]", "Excludes 0": ""})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "significance.csv", index=False)
    (OUT / "significance.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
