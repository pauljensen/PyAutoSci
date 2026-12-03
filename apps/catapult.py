# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "plotly",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Catapult: Automated Science")


@app.cell(hide_code=True)
def _():
    import io

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    return go, io, mo, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 🎯 Catapult: Guided Experimentation

    **Goal:** find the catapult settings that land the ball as close to the
    target as possible, using only a **budget of 12 runs**.

    | Factor | Type | Options |
    |---|---|---|
    | Projectile | categorical | pingpong, whiffle |
    | Draw angle | continuous | 20° – 120° |
    | Rubber bands | ordinal | 1, 2, 3 |

    **Plan:** (1) choose a space-filling *initial design* of 6 runs,
    (2) run them and record each distance in your **lab notebook**, then
    (3) let a Gaussian Process model pick the remaining runs.

    *Curious how it works? Open the [editable version with all the code](./edit/) in a new tab and
    change anything you like. It is the same notebook.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1 · Choose an initial design

    Three ways to pick 6 starting experiments. Rotate the plots (drag) and
    compare how well each one **covers** the factor space. The *spread score*
    is the smallest distance between any two runs (bigger is better: runs are
    not wasted on near-duplicates).
    """)
    return


@app.cell
def _():
    # The factor space. Everything below is generated from this definition.
    BUDGET = 12
    N_INITIAL = 6
    FACTORS = {
        "projectile": {"type": "categorical", "levels": ["pingpong", "whiffle"]},
        "draw_angle": {"type": "continuous", "range": (20, 120)},
        "rubber_bands": {"type": "ordinal", "levels": [1, 2, 3]},
    }
    return BUDGET, FACTORS, N_INITIAL


@app.cell
def _(FACTORS, N_INITIAL, np, pd):
    def _to_frame(u):
        """Map points in the unit cube (one column per factor) onto real settings."""
        out = {}
        for j, (name, f) in enumerate(FACTORS.items()):
            if f["type"] == "continuous":
                lo, hi = f["range"]
                out[name] = np.round(lo + u[:, j] * (hi - lo)).astype(int)  # whole degrees
            else:
                levels = f["levels"]
                idx = np.minimum((u[:, j] * len(levels)).astype(int), len(levels) - 1)
                out[name] = [levels[i] for i in idx]
        return pd.DataFrame(out)

    def _encode(df):
        """Real settings -> [0, 1] per factor, for measuring spread."""
        cols = []
        for name, f in FACTORS.items():
            if f["type"] == "continuous":
                lo, hi = f["range"]
                cols.append((df[name].to_numpy(float) - lo) / (hi - lo))
            else:
                k = len(f["levels"])
                cols.append(np.array([f["levels"].index(v) for v in df[name]]) / (k - 1))
        return np.column_stack(cols)

    def _latin_hypercube(rng, n, d):
        """One point per stratum in every dimension, randomly paired."""
        strata = np.column_stack([rng.permutation(n) for _ in range(d)])
        return (strata + rng.random((n, d))) / n

    def spread_score(df):
        """Smallest pairwise distance between runs (in the unit cube)."""
        z = _encode(df)
        d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        return float(d[np.triu_indices(len(z), k=1)].min())

    def make_designs(seed, n=N_INITIAL):
        rng = np.random.default_rng(seed)
        d = len(FACTORS)
        lhs = _to_frame(_latin_hypercube(rng, n, d))
        random_ = _to_frame(rng.random((n, d)))
        # Maximin: draw many Latin hypercubes and keep the most spread-out one.
        candidates = [_to_frame(_latin_hypercube(rng, n, d)) for _ in range(500)]
        maximin = max(candidates, key=spread_score)
        return {"LHS": lhs, "Maximin": maximin, "Random": random_}

    return make_designs, spread_score


@app.cell(hide_code=True)
def _(mo):
    seed = mo.ui.number(start=0, stop=9999, value=1, label="Random seed (change it to redraw)")
    seed
    return (seed,)


@app.cell(hide_code=True)
def _(FACTORS, go, make_designs, mo, seed, spread_score):
    designs = make_designs(seed.value)

    def _plot(name, df):
        fig = go.Figure(
            go.Scatter3d(
                x=df["draw_angle"],
                y=df["rubber_bands"],
                z=df["projectile"],
                mode="markers+text",
                text=[str(i + 1) for i in range(len(df))],
                textposition="top center",
                marker=dict(size=7, color="#2563eb"),
                hovertemplate="run %{text}<br>angle %{x}°<br>bands %{y}<br>%{z}<extra></extra>",
            )
        )
        fig.update_layout(
            height=420,
            margin=dict(l=0, r=0, t=30, b=0),
            title=f"{name} · spread score {spread_score(df):.2f}",
            scene=dict(
                xaxis=dict(title="draw angle (°)", range=list(FACTORS["draw_angle"]["range"])),
                yaxis=dict(title="rubber bands", tickvals=[1, 2, 3], range=[0.5, 3.5]),
                zaxis=dict(title="projectile"),
            ),
        )
        return mo.ui.plotly(fig)

    design_tabs = mo.ui.tabs({name: _plot(name, df) for name, df in designs.items()})
    design_tabs
    return (designs,)


@app.cell(hide_code=True)
def _(mo):
    choice = mo.ui.radio(
        options=["LHS", "Maximin", "Random"],
        value="Maximin",
        label="**Which design will you run?**",
        inline=True,
    )
    choice
    return (choice,)


@app.cell(hide_code=True)
def _(N_INITIAL, choice, designs, mo, pd):
    _d = designs[choice.value].copy()
    _d.insert(0, "run", range(1, N_INITIAL + 1))
    _d.insert(1, "phase", "initial design")
    _d["distance"] = pd.Series([float("nan")] * len(_d))
    _d["notes"] = ""
    chosen = _d

    def _lock(_):
        set_lab(chosen)

    lock_button = mo.ui.button(
        label=f"🔒 Use the {choice.value} design",
        kind="success",
        on_click=_lock,
    )
    return chosen, lock_button


@app.cell(hide_code=True)
def _(mo):
    get_lab, set_lab = mo.state(None)
    return get_lab, set_lab


@app.cell(hide_code=True)
def _(chosen, lock_button, mo):
    mo.vstack(
        [
            mo.md("The runs you will perform:"),
            mo.ui.table(chosen, selection=None, pagination=False),
            lock_button,
            mo.md(
                "_Locking the design starts your lab notebook below. "
                "Choosing a different design later will replace it._"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2 · Lab notebook

    Run each experiment on the real catapult and type the measured
    **distance from the target** in the table (double-click a cell). Only the
    `distance` and `notes` columns are editable. Your notebook is the data the
    model will learn from.
    """)
    return


@app.cell(hide_code=True)
def _(get_lab, mo):
    lab = get_lab()
    editor = None
    if lab is not None:
        editor = mo.ui.data_editor(
            lab,
            editable_columns=["distance", "notes"],
            label="",
        )
    return (editor,)


@app.cell(hide_code=True)
def _(BUDGET, editor, mo, pd):
    if editor is None:
        _view = mo.callout(mo.md("Lock in a design above to start your lab notebook."), kind="neutral")
    else:
        _nb = editor.value
        _dist = pd.to_numeric(_nb["distance"], errors="coerce")
        _typed = _nb["distance"].notna() & (_nb["distance"].astype(str).str.strip() != "")
        _bad = _typed & (_dist.isna() | (_dist < 0))
        _done = int(_dist.notna().sum() - (_bad & _dist.notna()).sum())
        _stats = mo.hstack(
            [
                mo.stat(f"{len(_nb)} / {BUDGET}", label="runs planned"),
                mo.stat(f"{_done} / {len(_nb)}", label="distances recorded"),
                mo.stat(
                    f"{_dist[~_bad].min():.1f}" if _done else "—",
                    label="best distance so far",
                ),
            ],
            justify="start",
            gap=2,
        )
        _warn = (
            mo.callout(
                mo.md(f"Check run(s) **{', '.join(map(str, _nb.loc[_bad, 'run']))}**: distance must be a non-negative number."),
                kind="danger",
            )
            if _bad.any()
            else None
        )
        _view = mo.vstack([_stats, editor, _warn] if _warn else [_stats, editor])
    _view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Save & restore your work

    Your lab notebook lives in this browser tab. **Download it** before you
    close the page, and **upload** it later to pick up where you left off.
    """)
    return


@app.cell(hide_code=True)
def _(io, mo, pd, set_lab):
    def _on_upload(files):
        if files:
            set_lab(pd.read_csv(io.BytesIO(files[0].contents)))

    upload = mo.ui.file(
        filetypes=[".csv"], kind="button", label="Upload a saved notebook (.csv)", on_change=_on_upload
    )
    return (upload,)


@app.cell(hide_code=True)
def _(editor, mo, upload):
    if editor is None:
        _out = upload
    else:
        _out = mo.hstack(
            [
                mo.download(
                    data=lambda: editor.value.to_csv(index=False).encode(),
                    filename="catapult_lab_notebook.csv",
                    mimetype="text/csv",
                    label="⬇ Download lab notebook (.csv)",
                ),
                upload,
            ],
            justify="start",
            gap=2,
        )
    _out
    return


if __name__ == "__main__":
    app.run()
