# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "plotly",
#     "scikit-learn",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="Catapult: Automated Science")


# ─────────────────────────────────────────────────────────────────────────────
# Setup: imports, the factor space, and the plain-Python "engine"
# ─────────────────────────────────────────────────────────────────────────────


@app.cell(hide_code=True)
def _():
    import io
    import warnings

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    return (
        ConstantKernel,
        GaussianProcessRegressor,
        RBF,
        go,
        io,
        make_subplots,
        mo,
        norm,
        np,
        pd,
        warnings,
    )


@app.cell
def _():
    # The experiment: what you can change, and how many runs you may spend.
    BUDGET = 12  # 6 initial design runs + 6 guided runs
    N_INITIAL = 6
    N_CONFIRM = 3  # replicate runs of the final best experiment (not part of the budget)
    ANGLES = list(range(20, 121))  # draw angles the catapult can be set to (whole degrees)
    PROJECTILES = ["pingpong", "whiffle"]
    BANDS = [1, 2, 3]
    COLUMNS = ["run", "phase", "policy", "projectile", "draw_angle", "rubber_bands", "distance", "notes"]
    return ANGLES, BANDS, BUDGET, COLUMNS, N_CONFIRM, N_INITIAL, PROJECTILES


@app.cell
def _(ANGLES, BANDS, N_INITIAL, PROJECTILES, np, pd):
    # ── Initial designs ──────────────────────────────────────────────────────
    # Each design is a set of points in the unit cube, then mapped to real settings.

    def _to_settings(u):
        """Unit-cube points (angle, bands, projectile) -> real catapult settings."""
        angle = np.round(ANGLES[0] + u[:, 0] * (ANGLES[-1] - ANGLES[0])).astype(int)
        bands = [BANDS[min(int(v * len(BANDS)), len(BANDS) - 1)] for v in u[:, 1]]
        proj = [PROJECTILES[min(int(v * len(PROJECTILES)), len(PROJECTILES) - 1)] for v in u[:, 2]]
        return pd.DataFrame({"projectile": proj, "draw_angle": angle, "rubber_bands": bands})

    def _latin_hypercube(rng, n, d):
        """One point in each of n strata per dimension, randomly paired across dimensions."""
        strata = np.column_stack([rng.permutation(n) for _ in range(d)])
        return (strata + rng.random((n, d))) / n

    def spread_score(df):
        """Smallest pairwise distance between runs (in the unit cube). Bigger = better coverage."""
        z = np.column_stack(
            [
                (df["draw_angle"].to_numpy(float) - ANGLES[0]) / (ANGLES[-1] - ANGLES[0]),
                (df["rubber_bands"].to_numpy(float) - 1) / (len(BANDS) - 1),
                np.array([PROJECTILES.index(p) for p in df["projectile"]], float) / (len(PROJECTILES) - 1),
            ]
        )
        d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        return float(d[np.triu_indices(len(z), k=1)].min())

    def make_designs(seed, n=N_INITIAL):
        rng = np.random.default_rng(seed)
        lhs = _to_settings(_latin_hypercube(rng, n, 3))
        random_ = _to_settings(rng.random((n, 3)))
        # Maximin: draw many Latin hypercubes and keep the most spread-out one.
        candidates = [_to_settings(_latin_hypercube(rng, n, 3)) for _ in range(500)]
        maximin = max(candidates, key=spread_score)
        return {"LHS": lhs, "Maximin": maximin, "Random": random_}

    return make_designs, spread_score


@app.cell
def _(ANGLES, BANDS, ConstantKernel, GaussianProcessRegressor, PROJECTILES, RBF, norm, np, pd, warnings):
    # ── The Gaussian Process model ───────────────────────────────────────────
    # All factors are rescaled to [0, 1] so one length-scale per factor is comparable.

    def encode(df):
        return np.column_stack(
            [
                (df["draw_angle"].to_numpy(float) - ANGLES[0]) / (ANGLES[-1] - ANGLES[0]),
                (df["rubber_bands"].to_numpy(float) - 1) / (len(BANDS) - 1),
                np.array([PROJECTILES.index(p) for p in df["projectile"]], float),
            ]
        )

    def fit_gp(X_df, y):
        """Fit a GP (smooth RBF kernel, one length-scale per factor) to the runs so far."""
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF([0.5, 0.5, 0.5], (0.05, 10.0))
        gp = GaussianProcessRegressor(kernel, alpha=1e-4, normalize_y=True, n_restarts_optimizer=3, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(encode(X_df), np.asarray(y, float))
        return gp

    # Every setting the catapult can take: 2 projectiles x 3 band counts x 101 angles.
    GRID = pd.DataFrame(
        [(p, a, b) for p in PROJECTILES for b in BANDS for a in ANGLES],
        columns=["projectile", "draw_angle", "rubber_bands"],
    )

    def score_grid(gp, y_best):
        """Predicted distance (mean), uncertainty (std) and expected improvement for every setting."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = gp.predict(encode(GRID), return_std=True)
        sd = np.maximum(sd, 1e-9)
        gain = y_best - mu  # how much better than our best run so far?
        z = gain / sd
        ei = gain * norm.cdf(z) + sd * norm.pdf(z)
        shape = (len(PROJECTILES), len(BANDS), len(ANGLES))
        return {
            "Exploitation": mu.reshape(shape),
            "Exploration": sd.reshape(shape),
            "EI": ei.reshape(shape),
            "mu": mu,
            "sd": sd,
            "ei": ei,
        }

    def predict_point(gp, projectile, angle, bands):
        row = pd.DataFrame({"projectile": [projectile], "draw_angle": [angle], "rubber_bands": [bands]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = gp.predict(encode(row), return_std=True)
        return float(mu[0]), float(sd[0])

    return GRID, fit_gp, predict_point, score_grid


@app.cell
def _(np):
    # ── A virtual catapult (for practice, demos, or when the hardware is unavailable) ──
    # A made-up physics model with noise. The real catapult replaces this entirely.
    TARGET = 180  # cm

    def virtual_catapult(projectile, draw_angle, rubber_bands, run):
        speed = {"pingpong": 1.0, "whiffle": 0.75}[projectile]
        energy = rubber_bands * draw_angle / 100
        landing = speed * 120 * energy**0.8 * (1 - 0.25 * ((draw_angle - 80) / 60) ** 2)
        landing += np.random.default_rng(1000 + int(run)).normal(0, 6)  # measurement noise
        return round(abs(landing - TARGET), 1)  # distance from the target

    return TARGET, virtual_catapult


@app.cell
def _(mo):
    get_lab, set_lab = mo.state(None)  # the lab notebook (a DataFrame, or None before a design is locked)
    return get_lab, set_lab


# ─────────────────────────────────────────────────────────────────────────────
# Widgets that keep their value while the rest of the app updates
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(mo):
    seed = mo.ui.number(start=0, stop=9999, value=1, label="Random seed")
    choice = mo.ui.radio(
        options=["LHS", "Maximin", "Random"], value="Maximin", label="**Which design will you run?**", inline=True
    )
    policy = mo.ui.radio(
        options={
            "Exploit: aim for the lowest predicted distance": "Exploitation",
            "Explore: go where the model is most uncertain": "Exploration",
            "Balanced: maximise expected improvement": "EI",
        },
        value="Balanced: maximise expected improvement",
        label="**Policy: how should we pick the next run?**",
    )
    confirm_reset = mo.ui.checkbox(label="Yes, erase my notebook")
    # The tab bar is created once (it has no dependencies) so it never resets while the page updates.
    nav = mo.ui.tabs({name: mo.md("") for name in ["① Design", "② Lab notebook", "③ Next run", "④ Results"]})
    return choice, confirm_reset, nav, policy, seed


# ─────────────────────────────────────────────────────────────────────────────
# Tab ①: choose an initial design
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(ANGLES, BANDS, choice, go, make_designs, mo, seed, spread_score):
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
                xaxis=dict(title="draw angle (°)", range=[ANGLES[0], ANGLES[-1]]),
                yaxis=dict(title="rubber bands", tickvals=BANDS, range=[0.5, 3.5]),
                zaxis=dict(title="projectile"),
            ),
        )
        return mo.ui.plotly(fig)

    design_tabs = mo.ui.tabs({name: _plot(name, df) for name, df in designs.items()})
    chosen = designs[choice.value].copy()
    chosen.insert(0, "run", range(1, len(chosen) + 1))
    chosen.insert(1, "phase", "initial design")
    chosen.insert(2, "policy", f"{choice.value} design")
    chosen["distance"] = float("nan")
    chosen["notes"] = ""
    return chosen, design_tabs


@app.cell
def _(chosen, choice, mo, set_lab):
    lock_button = mo.ui.button(
        label=f"🔒 Start my lab notebook with the {choice.value} design",
        kind="success",
        on_click=lambda _: set_lab(chosen),
    )
    return (lock_button,)


@app.cell
def _(chosen, choice, design_tabs, lock_button, mo, seed):
    view_design = mo.vstack(
        [
            mo.md(
                r"""
                ### Pick 6 starting experiments

                Before the model has any data, spread the first runs out so they cover the whole factor space.
                Drag to rotate each plot and compare. The **spread score** is the smallest distance between any two
                runs, so bigger means fewer wasted near-duplicates.
                """
            ),
            seed,
            design_tabs,
            choice,
            mo.md(f"**The 6 runs of the {choice.value} design:**"),
            mo.ui.table(chosen, selection=None, pagination=False),
            lock_button,
            mo.callout(
                mo.md("Locking a design **replaces** your notebook, so do this once, then head to **② Lab notebook**."),
                kind="warn",
            ),
        ]
    )
    return (view_design,)


# ─────────────────────────────────────────────────────────────────────────────
# The lab notebook: a table students edit, plus parsing/validation of what they type
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(get_lab, mo):
    lab = get_lab()
    editor = None
    if lab is not None:
        editor = mo.ui.data_editor(lab, editable_columns=["distance", "notes"], label="")
    return (editor,)


@app.cell
def _(BUDGET, editor, pd):
    # Turn whatever is in the table into clean numbers, and flag anything invalid.
    if editor is None:
        nb = None
    else:
        _raw = editor.value.reset_index(drop=True)
        _dist = pd.to_numeric(_raw["distance"], errors="coerce")
        _typed = _raw["distance"].notna() & (_raw["distance"].astype(str).str.strip() != "")
        _bad = _typed & (_dist.isna() | (_dist < 0))
        nb = _raw.assign(dist=_dist, ok=_dist.notna() & (_dist >= 0), bad=_bad)

    if nb is None:
        n_core = n_done = 0
        best_obs = None
        init_done = False
        pending = None
    else:
        n_core = int((nb["phase"] != "confirmation").sum())  # runs counted against the budget
        n_done = int(nb["ok"].sum())
        best_obs = float(nb.loc[nb["ok"] & (nb["phase"] != "confirmation"), "dist"].min()) if n_done else None
        _init = nb[nb["phase"] == "initial design"]
        init_done = len(_init) > 0 and bool(_init["ok"].all())
        _wait = nb[~nb["ok"] & ~nb["bad"]]
        pending = _wait.iloc[0] if len(_wait) else None
    remaining = BUDGET - n_core
    return best_obs, init_done, n_core, n_done, nb, pending, remaining


@app.cell
def _(fit_gp, init_done, nb, score_grid):
    # Fit the Gaussian Process to every run with a valid distance (not the pending ones).
    if nb is None or not init_done:
        gp = None
        scores = None
    else:
        _train = nb[nb["ok"]]
        gp = fit_gp(_train, _train["dist"])
        scores = score_grid(gp, float(_train["dist"].min()))
    return gp, scores


# ─────────────────────────────────────────────────────────────────────────────
# Actions: everything that edits the notebook
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(editor, pd, set_lab, virtual_catapult):
    def current_table():
        return editor.value.reset_index(drop=True)

    def record(run, value):
        """Write a measured distance into the notebook."""
        df = current_table()
        df.loc[df["run"] == run, "distance"] = float(value)
        set_lab(df)

    def append_run(projectile, angle, bands, phase, policy_name, count=1):
        """Add `count` pending rows (blank distance) in a single notebook update."""
        df = current_table()
        first = int(df["run"].max()) + 1 if len(df) else 1
        rows = [
            {
                "run": first + k,
                "phase": phase,
                "policy": policy_name,
                "projectile": projectile,
                "draw_angle": int(angle),
                "rubber_bands": int(bands),
                "distance": float("nan"),
                "notes": "",
            }
            for k in range(count)
        ]
        set_lab(pd.concat([df, pd.DataFrame(rows)], ignore_index=True))

    def fill_virtual(only_run=None):
        """Measure pending runs with the virtual catapult."""
        df = current_table()
        d = pd.to_numeric(df["distance"], errors="coerce")
        for i in df.index[d.isna()]:
            if only_run is None or df.loc[i, "run"] == only_run:
                df.loc[i, "distance"] = virtual_catapult(
                    df.loc[i, "projectile"], df.loc[i, "draw_angle"], df.loc[i, "rubber_bands"], df.loc[i, "run"]
                )
        set_lab(df)

    return append_run, fill_virtual, record


@app.cell
def _(fill_virtual, mo, pending, record):
    # The "record a distance" box for the run that is waiting on a measurement.
    def _check(text):
        try:
            return None if float(text) >= 0 else "The distance can't be negative."
        except (TypeError, ValueError):
            return "Enter a number, such as 42.5"

    dist_form = mo.ui.text(placeholder="e.g. 42.5", label="Measured distance from the target").form(
        submit_button_label="✔ Record in notebook",
        bordered=False,
        clear_on_submit=True,
        validate=_check,
        on_change=lambda text: record(int(pending["run"]), float(text)) if text is not None and pending is not None else None,
    )
    virtual_one_button = mo.ui.button(
        label="🤖 Measure on the virtual catapult",
        on_click=lambda _: fill_virtual(int(pending["run"])) if pending is not None else None,
    )
    virtual_all_button = mo.ui.button(
        label="🤖 Fill every blank distance with the virtual catapult",
        on_click=lambda _: fill_virtual(),
    )
    return dist_form, virtual_all_button, virtual_one_button


# ─────────────────────────────────────────────────────────────────────────────
# Tab ②: the lab notebook
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(BUDGET, best_obs, editor, mo, n_core, n_done, nb):
    if editor is None:
        notebook_table = mo.callout(
            mo.md("Your lab notebook starts empty. Lock in an initial design in **① Design** first."),
            kind="neutral",
        )
    else:
        _issues = nb.loc[nb["bad"], "run"].tolist()
        notebook_table = mo.vstack(
            [
                mo.hstack(
                    [
                        mo.stat(f"{n_core} / {BUDGET}", label="runs planned"),
                        mo.stat(f"{n_done} / {len(nb)}", label="distances recorded"),
                        mo.stat("—" if best_obs is None else f"{best_obs:.1f}", label="best distance so far"),
                    ],
                    justify="start",
                    gap=3,
                ),
                mo.callout(
                    mo.md(f"Check run(s) **{', '.join(map(str, _issues))}**: distance must be a non-negative number."),
                    kind="danger",
                )
                if _issues
                else mo.md(""),
                editor,
            ]
        )
    return (notebook_table,)


@app.cell
def _(confirm_reset, io, mo, pd, set_lab):
    def _on_upload(files):
        if not files:
            return
        df = pd.read_csv(io.BytesIO(files[0].contents))
        df["notes"] = df["notes"].fillna("") if "notes" in df else ""
        df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
        set_lab(df)

    upload = mo.ui.file(filetypes=[".csv"], kind="button", label="Upload a saved notebook (.csv)", on_change=_on_upload)
    reset_button = mo.ui.button(
        label="Erase notebook and start over",
        kind="danger",
        disabled=not confirm_reset.value,
        on_click=lambda _: set_lab(None),
    )
    return reset_button, upload


@app.cell
def _(confirm_reset, editor, mo, notebook_table, reset_button, upload, virtual_all_button):
    _save = [
        mo.download(
            data=lambda: editor.value.to_csv(index=False).encode(),
            filename="catapult_lab_notebook.csv",
            mimetype="text/csv",
            label="⬇ Download lab notebook (.csv)",
        )
        if editor is not None
        else mo.md(""),
        upload,
    ]
    view_notebook = mo.vstack(
        [
            mo.md(
                r"""
                ### Your lab notebook

                Run each experiment on the catapult and type the **distance from the target** into the table
                (double-click a cell, type, press Enter). `distance` and `notes` are the only editable columns.
                Every distance you record becomes training data for the model.
                """
            ),
            notebook_table,
            mo.md("#### Save & restore\nYour work lives in this browser tab. **Download** it before closing, and **upload** it later to continue."),
            mo.hstack(_save, justify="start", gap=2),
            mo.accordion(
                {
                    "🤖 No catapult handy? Use the virtual catapult": mo.vstack(
                        [
                            mo.md("A simulated catapult with measurement noise, for practice or demos. It fills in distances for you."),
                            virtual_all_button if editor is not None else mo.md("_Lock in a design first._"),
                        ]
                    ),
                    "⚠ Start over": mo.hstack([confirm_reset, reset_button], justify="start", gap=2),
                }
            ),
        ]
    )
    return (view_notebook,)


# ─────────────────────────────────────────────────────────────────────────────
# Tab ③: the experiment loop (model → heatmaps → pick a policy → run → record)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(ANGLES, BANDS, PROJECTILES, go, make_subplots, nb, np, policy, scores):
    # Interactive heatmaps for the chosen policy, one panel per projectile.
    def _heatmap_figure():
        key = policy.value
        z_all = scores[key]
        best = np.unravel_index(np.argmin(z_all) if key == "Exploitation" else np.argmax(z_all), z_all.shape)
        names = {
            "Exploitation": ("predicted distance (lower is better)", "RdYlGn_r"),
            "Exploration": ("uncertainty (std)", "Purples"),
            "EI": ("expected improvement", "Blues"),
        }
        label, colorscale = names[key]
        fig = make_subplots(rows=1, cols=2, subplot_titles=[p for p in PROJECTILES], shared_yaxes=True, horizontal_spacing=0.04)
        zmin, zmax = float(z_all.min()), float(z_all.max())
        done = nb[nb["ok"]]
        for i, proj in enumerate(PROJECTILES):
            fig.add_trace(
                go.Heatmap(
                    z=z_all[i],
                    x=ANGLES,
                    y=BANDS,
                    zmin=zmin,
                    zmax=zmax,
                    colorscale=colorscale,
                    showscale=(i == 1),
                    colorbar=dict(title=label, len=0.9),
                    hovertemplate="angle %{x}°<br>bands %{y}<br>" + label + ": %{z:.2f}<extra></extra>",
                ),
                row=1,
                col=i + 1,
            )
            obs = done[done["projectile"] == proj]
            fig.add_trace(
                go.Scatter(
                    x=obs["draw_angle"],
                    y=obs["rubber_bands"],
                    mode="markers+text",
                    text=obs["run"].astype(str),
                    textposition="middle center",
                    marker=dict(size=22, color="white", line=dict(color="black", width=1.5)),
                    textfont=dict(size=11, color="black"),
                    customdata=obs["dist"],
                    hovertemplate="run %{text}<br>measured distance %{customdata}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=i + 1,
            )
            if best[0] == i:
                fig.add_trace(
                    go.Scatter(
                        x=[ANGLES[best[2]]],
                        y=[BANDS[best[1]]],
                        mode="markers",
                        marker=dict(symbol="star", size=24, color="gold", line=dict(color="black", width=1.5)),
                        hovertemplate="suggested run<extra></extra>",
                        showlegend=False,
                    ),
                    row=1,
                    col=i + 1,
                )
            fig.update_xaxes(title_text="draw angle (°)", range=[ANGLES[0] - 0.5, ANGLES[-1] + 0.5], row=1, col=i + 1)
        fig.update_yaxes(tickvals=BANDS, title_text="rubber bands", row=1, col=1)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        return fig, best

    if scores is None:
        heat_fig = None
        best_idx = None
    else:
        heat_fig, best_idx = _heatmap_figure()
    return best_idx, heat_fig


@app.cell
def _(ANGLES, BANDS, PROJECTILES, best_idx, gp, policy, predict_point):
    if gp is None or best_idx is None:
        suggestion = None
    else:
        _p, _b, _a = int(best_idx[0]), int(best_idx[1]), int(best_idx[2])
        suggestion = {"projectile": PROJECTILES[_p], "rubber_bands": BANDS[_b], "draw_angle": ANGLES[_a]}
        suggestion["mu"], suggestion["sd"] = predict_point(
            gp, suggestion["projectile"], suggestion["draw_angle"], suggestion["rubber_bands"]
        )
    return (suggestion,)


@app.cell
def _(BUDGET, PROJECTILES, append_run, mo, n_core, nb, pending, policy, suggestion):
    # Buttons to queue the suggested run (or one the student picks by hand).
    _can_queue = nb is not None and pending is None and n_core < BUDGET and suggestion is not None
    _iteration = 1 + int((nb["phase"].str.startswith("iteration")).sum()) if nb is not None else 1
    _label = f"iteration {_iteration}"

    queue_button = mo.ui.button(
        label="🚀 Queue the suggested experiment",
        kind="success",
        disabled=not _can_queue,
        on_click=lambda _: append_run(
            suggestion["projectile"], suggestion["draw_angle"], suggestion["rubber_bands"], _label, policy.value
        ),
    )
    custom_card = (
        mo.md("{projectile} {bands}\n\n{angle}")
        .batch(
            projectile=mo.ui.dropdown(PROJECTILES, value=PROJECTILES[0], label="projectile"),
            bands=mo.ui.radio(["1", "2", "3"], value="2", label="rubber bands", inline=True),
            angle=mo.ui.slider(20, 120, value=70, label="draw angle (°)", show_value=True, full_width=True),
        )
        .form(
            submit_button_label="➕ Queue my own experiment",
            submit_button_disabled=not _can_queue,
            bordered=False,
            on_change=lambda v: append_run(v["projectile"], v["angle"], int(v["bands"]), _label, "my choice") if v else None,
        )
    )
    return custom_card, queue_button


@app.cell
def _(
    BUDGET,
    custom_card,
    dist_form,
    gp,
    heat_fig,
    init_done,
    mo,
    n_core,
    nb,
    pending,
    policy,
    predict_point,
    queue_button,
    remaining,
    suggestion,
    virtual_one_button,
):
    _blurbs = {
        "Exploitation": "Picks the setting the model *predicts* will land closest to the target. Great once the model is good, but it can get stuck near what it already knows.",
        "Exploration": "Picks the setting the model is *least sure about*. Great for learning the whole space, but doesn't try to hit the target.",
        "EI": "**Expected improvement** balances both: settings that are predicted to be good *or* uncertain enough that they might be.",
    }
    if nb is None:
        view_loop = mo.callout(mo.md("Start by choosing and locking in a design in **① Design**."), kind="neutral")
    elif not init_done:
        view_loop = mo.callout(
            mo.md("Record the distances for **all 6 initial runs** in **② Lab notebook**. The model needs them before it can make suggestions."),
            kind="neutral",
        )
    else:
        _pend_box = None
        if pending is not None:
            _mu, _sd = predict_point(gp, pending["projectile"], int(pending["draw_angle"]), int(pending["rubber_bands"]))
            _pend_box = mo.callout(
                mo.vstack(
                    [
                        mo.md(
                            f"### Run **#{int(pending['run'])}** is waiting for a measurement\n"
                            f"Set the catapult to **{pending['projectile']}**, **{int(pending['draw_angle'])}°**, "
                            f"**{int(pending['rubber_bands'])} rubber band(s)**, launch, and enter the distance from the target.  \n"
                            f"_The model expects about **{_mu:.1f}** (± {_sd:.1f}). Let's see how close it was._"
                        ),
                        dist_form,
                        mo.accordion({"No catapult? Simulate it": virtual_one_button}),
                    ]
                ),
                kind="warn",
            )
        if n_core >= BUDGET:
            _next = mo.callout(
                mo.md("**Budget used up.** Head to **④ Results** to pick the final best experiment and confirm it."),
                kind="success",
            )
        else:
            _sugg_text = (
                f"**Suggested run #{n_core + 1}:** {suggestion['projectile']}, **{suggestion['draw_angle']}°**, "
                f"**{suggestion['rubber_bands']}** band(s) → model expects **{suggestion['mu']:.1f}** from the target "
                f"(± {suggestion['sd']:.1f}). It is the ⭐ on the map. {remaining} run(s) left in the budget."
            )
            _next = mo.vstack(
                [
                    mo.md(_sugg_text),
                    queue_button,
                    mo.accordion({"Or choose your own experiment": custom_card}),
                ]
            )
        view_loop = mo.vstack(
            [
                _pend_box if _pend_box is not None else _next,
                mo.md(
                    "### What does the model think?\n"
                    "The model has been trained on every distance in your notebook. White circles are your numbered runs; "
                    "the ⭐ is the policy's pick."
                ),
                policy,
                mo.callout(mo.md(_blurbs[policy.value]), kind="info"),
                mo.ui.plotly(heat_fig),
            ]
        )
    return (view_loop,)


# ─────────────────────────────────────────────────────────────────────────────
# Tab ④: results (progress, final best experiment, confirmation runs)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(GRID, scores):
    # The model's best guess: the setting with the lowest predicted distance.
    if scores is None:
        best_settings = None
    else:
        _r = GRID.iloc[int(scores["mu"].argmin())]
        best_settings = (_r["projectile"], int(_r["draw_angle"]), int(_r["rubber_bands"]))
    return (best_settings,)


@app.cell
def _(BUDGET, N_CONFIRM, append_run, best_settings, mo, n_core, nb):
    _ready = (
        nb is not None
        and best_settings is not None
        and n_core >= BUDGET
        and bool(nb.loc[nb["phase"] != "confirmation", "ok"].all())
    )
    _has_confirm = nb is not None and bool((nb["phase"] == "confirmation").any())
    confirm_button = mo.ui.button(
        label=f"🎯 Queue {N_CONFIRM} confirmation runs of the best experiment",
        kind="success",
        disabled=not (_ready and not _has_confirm),
        on_click=lambda _: append_run(*best_settings, "confirmation", "final best", count=N_CONFIRM),
    )
    return (confirm_button,)


@app.cell
def _(BUDGET, N_CONFIRM, best_settings, confirm_button, go, mo, n_core, nb, np):
    def _progress_figure():
        d = nb[nb["ok"]].sort_values("run").copy()
        d["kind"] = np.where(
            d["phase"] == "initial design", "initial design", np.where(d["phase"] == "confirmation", "confirmation", "guided run")
        )
        fig = go.Figure()
        core = d[d["phase"] != "confirmation"]
        for kind, g in d.groupby("kind"):
            fig.add_trace(
                go.Scatter(
                    x=g["run"],
                    y=g["dist"],
                    mode="markers",
                    name=kind,
                    marker=dict(size=11),
                    customdata=np.stack([g["projectile"], g["draw_angle"], g["rubber_bands"], g["policy"]], axis=-1),
                    hovertemplate="run %{x}: %{y}<br>%{customdata[0]}, %{customdata[1]}°, %{customdata[2]} bands<br>%{customdata[3]}<extra></extra>",
                )
            )
        if len(core):
            fig.add_trace(
                go.Scatter(
                    x=core["run"],
                    y=core["dist"].cummin(),
                    mode="lines",
                    line=dict(shape="hv", color="black", dash="dot"),
                    name="best so far",
                )
            )
        fig.update_layout(
            height=340,
            xaxis_title="run",
            yaxis_title="distance from target",
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(dtick=1),
        )
        return fig

    if nb is None or not nb["ok"].any():
        view_results = mo.callout(mo.md("Results will appear here once you have recorded some distances."), kind="neutral")
    else:
        _parts = [
            mo.md("### How the search is going\nLower is better. The dotted line is the best distance you have found so far."),
            mo.ui.plotly(_progress_figure()),
        ]
        if best_settings is not None:
            _p, _a, _b = best_settings
            _done = n_core >= BUDGET and bool(nb.loc[nb["phase"] != "confirmation", "ok"].all())
            _parts.append(
                mo.md(
                    ("### Final best experiment\n" if _done else "### Model's current best guess\n")
                    + f"**{_p}**, draw angle **{_a}°**, **{_b}** rubber band(s). "
                    + (
                        ""
                        if _done
                        else f"_(Tentative: you still have {BUDGET - n_core} run(s) left.)_"
                    )
                )
            )
            _all_conf = nb[nb["phase"] == "confirmation"]
            _conf = _all_conf[_all_conf["ok"]]
            if _done:
                _parts.append(confirm_button)
            if len(_all_conf) and len(_conf) < len(_all_conf):
                _parts.append(
                    mo.callout(
                        mo.md(
                            f"{len(_all_conf)} confirmation runs are queued ({len(_conf)} measured). Record their distances in "
                            "**③ Next run** (one at a time) or in **② Lab notebook**."
                        ),
                        kind="warn",
                    )
                )
            if len(_conf):
                _m = float(_conf["dist"].mean())
                _s = float(_conf["dist"].std(ddof=1)) if len(_conf) > 1 else float("nan")
                _parts.append(
                    mo.md(
                        f"**{len(_conf)} of {N_CONFIRM} confirmation runs recorded.**  \n"
                        f"Mean distance from the target: **{_m:.1f}**"
                        + (f", standard deviation: **{_s:.1f}**" if len(_conf) > 1 else "")
                        + "."
                    )
                )
        view_results = mo.vstack(_parts)
    return (view_results,)


# ─────────────────────────────────────────────────────────────────────────────
# The page: a status bar and the four tabs
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(BUDGET, N_CONFIRM, best_obs, init_done, mo, n_core, n_done, nb, pending):
    if nb is None:
        _hint = "Start in **① Design**: choose your 6 initial experiments."
    elif not init_done:
        _hint = f"In **② Lab notebook**, record the distance for each initial run ({int((nb['phase'] == 'initial design').sum() - nb[nb['phase'] == 'initial design']['ok'].sum())} left)."
    elif pending is not None:
        _hint = f"Run #{int(pending['run'])} needs a measured distance (see **③ Next run** or **② Lab notebook**)."
    elif n_core < BUDGET:
        _hint = "Pick a policy in **③ Next run** and queue your next experiment."
    elif not (nb["phase"] == "confirmation").any():
        _hint = "Budget used! Confirm your best experiment in **④ Results**."
    else:
        _hint = "Record the confirmation distances and report the mean and standard deviation."
    status = mo.hstack(
        [
            mo.stat(f"{n_core} / {BUDGET}", label="runs of budget planned"),
            mo.stat(f"{n_done}", label="distances recorded"),
            mo.stat("—" if best_obs is None else f"{best_obs:.1f}", label="best distance so far"),
            mo.callout(mo.md(_hint), kind="info"),
        ],
        justify="start",
        align="center",
        gap=3,
    )
    return (status,)


@app.cell
def _(mo, nav, status, view_design, view_loop, view_notebook, view_results):
    _views = {
        "① Design": view_design,
        "② Lab notebook": view_notebook,
        "③ Next run": view_loop,
        "④ Results": view_results,
    }
    mo.vstack(
        [
            mo.md(
                "# 🎯 Catapult: Guided Experimentation\n"
                "Find the catapult settings that land the ball closest to the target using only **12 runs**. "
                "Spread out 6 starting runs, then let a Gaussian Process model guide the other 6. "
                "Curious how it works? Open the [editable version with all the code](./edit/) in a new tab."
            ),
            status,
            nav,
            _views[nav.value],
        ]
    )
    return


if __name__ == "__main__":
    app.run()
