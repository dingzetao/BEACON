"""Leave-one-dataset-out for Tumor_EGFR and Mac_EREG.

Two directions, each trained for 300 epochs at seed 1:

- ST_to_BC: train on in-house ST1–ST4, test on public BC_A1–D1
- BC_to_ST: train on public BC_A1–D1, test on in-house ST1–ST4

There is no early stopping on the held-out dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import (
    EPOCHS,
    INHOUSE_SAMPLES,
    K_NEIGHBORS,
    LR,
    PUBLIC_SAMPLES,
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

FOLDS = (
    {
        "fold_id": "ST_to_BC",
        "train": INHOUSE_SAMPLES,
        "test": PUBLIC_SAMPLES,
    },
    {
        "fold_id": "BC_to_ST",
        "train": PUBLIC_SAMPLES,
        "test": INHOUSE_SAMPLES,
    },
)


def run_niche(niche: str, feature_dir: Path, out_dir: Path, epochs: int) -> None:
    device = device_or_cpu()
    niche_dir = out_dir / niche
    all_names = INHOUSE_SAMPLES + PUBLIC_SAMPLES
    print("=" * 80)
    print(f"LODO | niche={niche}")
    print(
        f"device={device} seed={SEED} epochs={epochs} k={K_NEIGHBORS} "
        f"lr={LR} weight_decay={WEIGHT_DECAY}"
    )
    print(f"in-house={INHOUSE_SAMPLES}")
    print(f"public={PUBLIC_SAMPLES}")
    print(f"features={feature_dir}")
    print("=" * 80)

    graphs = load_graphs(feature_dir, all_names, shuffle_coords=False, seed=SEED)
    rows = []
    for fold in FOLDS:
        fold_id = fold["fold_id"]
        train_graphs = {name: graphs[name] for name in fold["train"]}
        print(f"\n--- {fold_id} | train={fold['train']} | test={fold['test']} ---")
        model = train_head(train_graphs, device, epochs=epochs)
        weight_path = niche_dir / "weights" / f"gat_abundance_head_lodo_{fold_id}.pth"
        save_state(model, weight_path)
        print(f"  saved {weight_path}")

        for name in fold["test"]:
            labels, preds, metrics = evaluate_graph(model, graphs[name], device)
            rows.append(
                {
                    "design": "LODO",
                    "niche": niche,
                    "fold": fold_id,
                    "sample": name,
                    "split": "test",
                    **metrics,
                }
            )
            write_spot_table(
                graphs[name],
                labels,
                preds,
                niche_dir / "spot_preds" / f"{fold_id}_{name}.csv",
            )
            scatter(graphs[name], labels, preds, f"{fold_id}_{name}", niche_dir / "figures")
            print_metric_line(f"{fold_id} {name}", metrics)

    frame = write_metrics(rows, niche_dir / "lodo_metrics.csv")
    for fold_id, group in frame.groupby("fold"):
        print(
            f"  {fold_id} mean Pearson={group['Pearson'].mean():.4f} "
            f"Spearman={group['Spearman'].mean():.4f} MAE={group['MAE'].mean():.4f}"
        )
    print(f"metrics -> {niche_dir / 'lodo_metrics.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BEACON leave-one-dataset-out")
    parser.add_argument("--niche", choices=["Tumor_EGFR", "Mac_EREG", "both"], default="both")
    parser.add_argument("--feature-root", default="data/features")
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", default="outputs/evaluation/lodo")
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
