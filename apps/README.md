# Interactive apps

Browser-based versions of the PyAutoSci activities, written as [Marimo](https://marimo.io) notebooks
(pure Python, reactive). Each one runs entirely in the browser via WebAssembly, so students install nothing.

## `catapult.py`

Guided experimentation with a Gaussian Process model and a 12-run budget:

1. **Design**: compare LHS / Maximin / Random initial designs in rotatable 3D plots.
2. **Lab notebook**: an editable table of runs and measured distances, saved/restored as CSV.
3. **Next run**: interactive heatmaps for the Exploit / Explore / Expected-Improvement policies, a suggested
   run (or your own), and a box to record each measurement.
4. **Results**: progress plot, the model's best experiment, and 3 confirmation runs with mean and SD.

A **virtual catapult** (simulated physics + noise) is built in for practice, demos, or when the hardware
isn't available. The real catapult just replaces it by typing in measured distances.

### Run it locally (Python 3.10+)

```bash
pip install marimo numpy pandas plotly scikit-learn scipy
marimo run apps/catapult.py     # student app view
marimo edit apps/catapult.py    # full notebook with the code
```

### Publish it

`.github/workflows/deploy-apps.yml` exports two WebAssembly builds to GitHub Pages on push to `main`:
`/catapult/` (student app) and `/catapult/edit/` (same notebook with code visible and editable).
Enable it once under **Settings → Pages → Source: GitHub Actions**.
