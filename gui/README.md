# BEACON inference GUI

English interface for dense Tumor_EGFR and Mac_EREG abundance maps.

## Launch from the repository root

```bash
pip install -r requirements-gui.txt
PYTHONPATH=gui python -m src
```

Or, from `gui/`:

```bash
python -m src
```

The page is served on port 8088. Open the URL printed in the terminal.

## Local model files

See [`model/README.md`](model/README.md) for the expected filenames under `gui/model/`. The interface names the niches **Tumor_EGFR** and **Mac_EREG**. Run outputs are written under `gui/outputs/`.

## Smoke check

```bash
cd gui
python -m src.cli_smoke
```
