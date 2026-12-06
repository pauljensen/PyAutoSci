# Interactive apps

Browser-based versions of the PyAutoSci activities, written as [Marimo](https://marimo.io) notebooks
(pure Python, reactive). Each one runs entirely in the browser via WebAssembly, so students install nothing.

## `catapult.py`

Guided experimentation with a Gaussian Process model (12 experiments by default). It covers the Level 2 loop of the
autonomous-science framework (training, planning, experimental design); the student plays the Level 1 system that
executes each experiment and returns the data. The page has three phases, and the **lab notebook** (an editable table of
experiments and measured distances, saved and restored as CSV) is available in every one:

1. **Screening and initializing**: screen the factors (add, remove or edit them in a table; 2 to 5 factors), set the
   size of the space-filling design and the number of model-guided experiments, then compare LHS / Maximin / Random
   designs (scored by minimum distance). The factors and budget are fixed once a design is adopted, and are saved
   with the downloaded notebook so an uploaded notebook restores them. The virtual catapult only responds to
   `projectile`, `draw_angle`, `rubber_bands` and (optionally, add it as an ordinal factor with levels 0, 15, ..., 75) `release_angle`.
2. **Model-guided runs**: heatmaps for the Exploitation / Exploration / Expected improvement policies, the proposed
   experiment (or your own), a progress plot, and a box to record each measurement.
3. **Confirmation runs**: verify the model's best experiment with 3 replicates (mean and SD).

Each phase is a column of numbered step cards. Two switches under the phase tabs, **Show the Python for each step** and
**Include the functions each step calls**, reveal the same calls as the original notebook (`create_design`, `train_model`,
`plan_next_experiment`, `update_model`) with your real values filled in, inside the matching card. Each step is its own
cell, so interacting with one step only refreshes that step and the page does not jump. Every step works the same way: choose its options, then press its **Run Step N** button; its result appears only
after you run it, and a step stays locked until the steps it depends on have been run (for example, the model is trained
only when you press Run Step 5, and again when you press Run Step 4 in the loop). Back / Next buttons at the
bottom move between phases once the current phase is complete.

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
