"""Eight-fold leave-one-slide-out for Tumor_EGFR and Mac_EREG.

Each fold trains on seven slides and scores the held-out slide. Both niches
use seed 1 and 300 epochs. There is no early stopping on the held-out slide.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import (
    EPOCHS,
    K_NEIGHBORS,
    LR,
    PAPER_SAMPLES,
    SEED,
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


def run_niche(niche: str, feature_dir: Path, out_dir: Path, epochs: int) -> None:
    device = device_or_cpu()
    niche_dir = out_dir / niche
    print("=" * 80)
    print(f"LOOCV | niche={niche}")
    print(
        f"device={device} seed={SEED} epochs={epochs} k={K_NEIGHBORS} "
        f"lr={LR} weight_decay={WEIGHT_DECAY}"
    )
    print(f"slides={PAPER_SAMPLES}")
    print(f"features={feature_dir}")
    print("=" * 80)

    graphs = load_graphs(feature_dir, PAPER_SAMPLES, shuffle_coords=False, seed=SEED)
    rows = []
    for fold_idx, held_out in enumerate(PAPER_SAMPLES, start=1):
        train_names = [name for name in PAPER_SAMPLES if name != held_out]
        train_graphs = {name: graphs[name] for name in train_names}
        print(f"\n--- fold {fold_idx}/8 | validation={held_out} | train={train_names} ---")
        model = train_head(train_graphs, device, epochs=epochs)
        weight_path = niche_dir / "weights" / f"gat_abundance_head_loocv_{held_out}.pth"
        save_state(model, weight_path)
        print(f"  saved {weight_path}")

        labels, preds, metrics = evaluate_graph(model, graphs[held_out], device)
        rows.append({"design": "LOOCV", "niche": niche, "sample": held_out, "split": "held_out", **metrics})
        write_spot_table(
            graphs[held_out],
            labels,
            preds,
            niche_dir / "spot_preds" / f"LOOCV_{held_out}.csv",
        )
        scatter(graphs[held_out], labels, preds, f"LOOCV_{held_out}", niche_dir / "figures")
        print_metric_line(held_out, metrics)

    frame = write_metrics(rows, niche_dir / "loocv_metrics.csv")
    print(
        f"\nLOOCV {niche} mean +/- sd: "
        f"Pearson={frame['Pearson'].mean():.4f} +/- {frame['Pearson'].std(ddof=0):.4f}, "
        f"Spearman={frame['Spearman'].mean():.4f} +/- {frame['Spearman'].std(ddof=0):.4f}"
    )
    print(f"metrics -> {niche_dir / 'loocv_metrics.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BEACON 8-fold leave-one-slide-out")
    parser.add_argument("--niche", choices=["Tumor_EGFR", "Mac_EREG", "both"], default="both")
    parser.add_argument(
        "--feature-root",
        default="data/features",
        help="Directory that contains Tumor_EGFR/ and Mac_EREG/ feature folders",
    )
    parser.add_argument("--feature-dir", default=None, help="Override the feature folder for a single niche")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", default="outputs/evaluation/loocv")
    args = parser.parse_args()
    if args.epochs != EPOCHS:
        print(f"Using epochs={args.epochs}. The manuscript setting is {EPOCHS}.")
    niches = parse_niches(args.niche)
    if args.feature_dir and len(niches) != 1:
        raise SystemExit("--feature-dir applies to one niche. Pass --niche Tumor_EGFR or Mac_EREG.")
    for niche in niches:
        feature_dir = Path(args.feature_dir) if args.feature_dir else feature_dir_for(niche, args.feature_root)
        run_niche(niche, feature_dir, Path(args.output_dir), args.epochs)


if __name__ == "__main__":
    main()
