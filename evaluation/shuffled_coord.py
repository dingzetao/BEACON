"""BEACON-ShuffledCoord ablation on the manuscript 6/2 split.

Identical to the main GAT training setup (both niches: seed 1, 300 epochs,
k = 6, Adam lr = 1e-4, weight decay = 1e-5, log1p / expm1, MSE).

The only change: within each slide, permute the (x, y) pairs before building
the k-NN graph. Feature vectors and abundance labels stay on their original
rows, so each spot aggregates a random spatial neighborhood. Scatter plots and
prediction tables keep the true coordinates.

The permutation is deterministic from seed 1 and the study-ID stem
(ST1 -> BCB1_0128, and so on). See evaluation.common.per_slide_coord_rng.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.common import (
    EPOCHS,
    K_NEIGHBORS,
    LR,
    SEED,
    TRAIN_SAMPLES,
    VAL_SAMPLES,
    WEIGHT_DECAY,
    device_or_cpu,
    evaluate_graph,
    feature_dir_for,
    load_graphs,
    parse_niches,
    print_metric_line,
    save_state,
    scatter,
    train_head,
    write_metrics,
    write_spot_table,
)


def run_niche(niche: str, feature_dir: Path, out_dir: Path, epochs: int) -> pd.DataFrame:
    device = device_or_cpu()
    niche_dir = out_dir / niche
    print("=" * 80)
    print(f"ShuffledCoord | niche={niche}")
    print(
        f"device={device} seed={SEED} epochs={epochs} k={K_NEIGHBORS} "
        f"lr={LR} weight_decay={WEIGHT_DECAY}"
    )
    print(f"train={TRAIN_SAMPLES}")
    print(f"validation={VAL_SAMPLES}")
    print("Only change vs the main model: permute (x, y) within each slide before k-NN.")
    print("Plots use the true coordinates.")
    print(f"features={feature_dir}")
    print("=" * 80)

    names = TRAIN_SAMPLES + VAL_SAMPLES
    graphs = load_graphs(feature_dir, names, shuffle_coords=True, seed=SEED)
    train_graphs = {name: graphs[name] for name in TRAIN_SAMPLES}
    model = train_head(train_graphs, device, epochs=epochs)
    weight_path = niche_dir / "weights" / "gat_abundance_head_shuffled_coord.pth"
    save_state(model, weight_path)
    print(f"  saved {weight_path}")

    rows = []
    for name in VAL_SAMPLES:
        labels, preds, metrics = evaluate_graph(model, graphs[name], device)
        rows.append(
            {
                "design": "ShuffledCoord",
                "niche": niche,
                "sample": name,
                "split": "validation",
                **metrics,
            }
        )
        write_spot_table(
            graphs[name],
            labels,
            preds,
            niche_dir / "spot_preds" / f"{name}_spot_preds.csv",
        )
        graph = graphs[name]
        perm_dir = niche_dir / "coord_perm"
        perm_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "row": np.arange(len(graph.coord_perm)),
                "x_true": graph.coords[:, 0],
                "y_true": graph.coords[:, 1],
                "x_knn": graph.coords_for_knn[:, 0],
                "y_knn": graph.coords_for_knn[:, 1],
                "source_row": graph.coord_perm,
            }
        ).to_csv(perm_dir / f"{name}_coord_perm.csv", index=False)
        scatter(graph, labels, preds, f"ShuffledCoord_{name}", niche_dir / "figures")
        print_metric_line(name, metrics)

    frame = write_metrics(rows, niche_dir / "shuffled_coord_metrics.csv")
    if len(frame):
        print(
            f"  validation mean Pearson={frame['Pearson'].mean():.4f} "
            f"Spearman={frame['Spearman'].mean():.4f} MAE={frame['MAE'].mean():.4f}"
        )
    print(f"metrics -> {niche_dir / 'shuffled_coord_metrics.csv'}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="BEACON within-slide coordinate shuffle")
    parser.add_argument("--niche", choices=["Tumor_EGFR", "Mac_EREG", "both"], default="both")
    parser.add_argument("--feature-root", default="data/features")
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", default="outputs/evaluation/shuffled_coord")
    args = parser.parse_args()
    if args.epochs != EPOCHS:
        print(f"Using epochs={args.epochs}. The manuscript setting is {EPOCHS}.")
    niches = parse_niches(args.niche)
    if args.feature_dir and len(niches) != 1:
        raise SystemExit("--feature-dir applies to one niche. Pass --niche Tumor_EGFR or Mac_EREG.")
    frames = []
    for niche in niches:
        feature_dir = Path(args.feature_dir) if args.feature_dir else feature_dir_for(niche, args.feature_root)
        frames.append(run_niche(niche, feature_dir, Path(args.output_dir), args.epochs))
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        out = Path(args.output_dir) / "shuffled_coord_metrics_all.csv"
        combined.to_csv(out, index=False)
        print(f"combined metrics -> {out}")


if __name__ == "__main__":
    main()
