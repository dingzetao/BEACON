"""Usage pointer for ``python -m evaluation``."""

from __future__ import annotations


def main() -> None:
    print("BEACON evaluation runners (seed=1, epochs=300, k=6, Adam lr=1e-4, wd=1e-5)")
    print("  python -m evaluation.loocv --niche both")
    print("  python -m evaluation.lodo --niche both")
    print("  python -m evaluation.shuffled_coord --niche both")
    print("See evaluation/README.md for feature-file layout.")


if __name__ == "__main__":
    main()
