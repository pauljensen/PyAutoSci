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
    import inspect
    import io
    import textwrap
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
        inspect,
        io,
        make_subplots,
        mo,
        norm,
        np,
        pd,
        textwrap,
        warnings,
    )


@app.cell
def _():
    # The experiment: what you can change, and how many experiments you may spend.
    BUDGET = 12  # 6 initial-design experiments + 6 model-guided experiments
    N_INITIAL = 6
    N_CONFIRM = 3  # replicates of the final best experiment (not part of the budget)
    ANGLES = list(range(20, 121))  # draw angles the catapult can be set to (whole degrees)
    PROJECTILES = ["pingpong", "whiffle"]
    BANDS = [1, 2, 3]
    COLUMNS = ["experiment", "phase", "policy", "projectile", "draw_angle", "rubber_bands", "distance", "notes"]
    POLICY_NAMES = {"Exploitation": "Exploitation", "Exploration": "Exploration", "EI": "Expected improvement"}
    return ANGLES, BANDS, BUDGET, COLUMNS, N_CONFIRM, N_INITIAL, POLICY_NAMES, PROJECTILES


@app.cell
def _(ANGLES, BANDS, PROJECTILES):
    class FactorSet:
        """The factors we can change on the catapult."""

        def __init__(self):
            self.factors = []

        def add_continuous(self, name, minimum, maximum):
            self.factors.insert(0, [name, [minimum, maximum], "Continuous"])

        def add_ordinal(self, name, levels):
            self.factors.append([name, levels, "Ordinal"])

        def add_categorical(self, name, levels):
            self.factors.append([name, levels, "Categorical"])

    factors = FactorSet()
    factors.add_categorical(name="projectile", levels=PROJECTILES)
    factors.add_continuous(name="draw_angle", minimum=ANGLES[0], maximum=ANGLES[-1])
    factors.add_ordinal(name="rubber_bands", levels=BANDS)
    FACTORSET_SOURCE = """class FactorSet:
    def __init__(self):
        self.factors = []

    def add_continuous(self, name, minimum, maximum):
        self.factors.insert(0, [name, [minimum, maximum], "Continuous"])

    def add_ordinal(self, name, levels):
        self.factors.append([name, levels, "Ordinal"])

    def add_categorical(self, name, levels):
        self.factors.append([name, levels, "Categorical"])
"""
    return FACTORSET_SOURCE, FactorSet, factors


@app.cell
def _(ANGLES, BANDS, N_INITIAL, PROJECTILES, np, pd):
    # ── Initial designs ──────────────────────────────────────────────────────
    # Each design is a set of points in the unit cube, then mapped to real settings.

    def to_settings(u):
        """Unit-cube points (angle, bands, projectile) -> real catapult settings."""
        angle = np.round(ANGLES[0] + u[:, 0] * (ANGLES[-1] - ANGLES[0])).astype(int)
        bands = [BANDS[min(int(v * len(BANDS)), len(BANDS) - 1)] for v in u[:, 1]]
        proj = [PROJECTILES[min(int(v * len(PROJECTILES)), len(PROJECTILES) - 1)] for v in u[:, 2]]
        return pd.DataFrame({"projectile": proj, "draw_angle": angle, "rubber_bands": bands})

    def latin_hypercube(rng, n, d):
        """One point in each of n strata per dimension, randomly paired across dimensions."""
        strata = np.column_stack([rng.permutation(n) for _ in range(d)])
        return (strata + rng.random((n, d))) / n

    def min_distance(df):
        """Minimum pairwise distance between experiments in the scaled factor space (unit cube). Bigger = better coverage."""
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
        lhs = to_settings(latin_hypercube(rng, n, 3))
        random_ = to_settings(rng.random((n, 3)))
        # Maximin: draw many Latin hypercubes and keep the most spread-out one.
        candidates = [to_settings(latin_hypercube(rng, n, 3)) for _ in range(500)]
        maximin = max(candidates, key=min_distance)
        return {"LHS": lhs, "Maximin": maximin, "Random": random_}

    def create_design(design, factors, n=N_INITIAL, seed=1):
        """An initial experimental design ("LHS", "Maximin" or "Random"): n experiments covering the factor space."""
        return make_designs(seed, n)[design]

    return create_design, latin_hypercube, make_designs, min_distance, to_settings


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
        """Fit a GP (smooth RBF kernel, one length-scale per factor) to the experiments so far."""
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
        gain = y_best - mu  # how much better than our best distance so far?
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

    def train_model(X, y, factors):
        """Train a Gaussian Process on the experiments X (decoded settings) and their measured distances y."""
        gp = fit_gp(X, y)
        gp.X_df_, gp.y_ = X.reset_index(drop=True), np.asarray(y, float)  # remembered so the model can be updated
        return gp

    def update_model(gp, X_new, y_new, factors):
        """Add one new experiment and its distance, then retrain on all the data so far."""
        X_all = pd.concat([gp.X_df_, X_new], ignore_index=True)
        return train_model(X_all, np.append(gp.y_, y_new), factors)

    def plan_next_experiment(gp, factors, policy):
        """Score every possible experiment with the policy; return the best one and its score."""
        scores = score_grid(gp, float(gp.y_.min()))
        z = scores[policy]
        k = int(np.argmin(scores["mu"]) if policy == "Exploitation" else np.argmax(scores["ei"] if policy == "EI" else scores["sd"]))
        return GRID.iloc[[k]].reset_index(drop=True), float(z.ravel()[k])

    return GRID, encode, fit_gp, plan_next_experiment, predict_point, score_grid, train_model, update_model


@app.cell
def _(np):
    # ── A virtual catapult (for practice, demos, or when the hardware is unavailable) ──
    # A made-up physics model with noise. The real catapult replaces this entirely.
    TARGET = 180  # cm

    def virtual_catapult(projectile, draw_angle, rubber_bands, experiment):
        speed = {"pingpong": 1.0, "whiffle": 0.75}[projectile]
        energy = rubber_bands * draw_angle / 100
        landing = speed * 120 * energy**0.8 * (1 - 0.25 * ((draw_angle - 80) / 60) ** 2)
        landing += np.random.default_rng(1000 + int(experiment)).normal(0, 6)  # measurement noise
        return round(abs(landing - TARGET), 1)  # distance from the target

    return TARGET, virtual_catapult



@app.cell
def _(mo):
    get_lab, set_lab = mo.state(None)  # the lab notebook (a DataFrame, or None before a design is adopted)
    return get_lab, set_lab


@app.cell
def _(inspect, mo, show_fn, show_py, textwrap):
    def step_card(number, title, body, code=None, functions=()):
        """One numbered step: the interface for it and, if the switches are on, the Python that does it right underneath."""
        badge = (
            '<span style="background:#2563eb;color:#fff;padding:2px 10px;border-radius:10px;'
            f'font-size:12px;font-weight:600;letter-spacing:.04em">STEP {number}</span>'
        )
        parts = [mo.md(f"{badge}&nbsp; **{title}**"), *body]
        if code and show_py.value:
            parts.append(mo.md(f"<small>Python for Step {number}</small>\n```python\n{code.strip()}\n```"))
            if functions and show_fn.value:
                sources = []
                for f in functions:
                    try:
                        sources.append(f if isinstance(f, str) else textwrap.dedent(inspect.getsource(f)))
                    except (OSError, TypeError):  # source is not available in this environment
                        pass
                if sources:
                    parts.append(mo.md("<small>The functions this step calls</small>\n```python\n" + "\n\n".join(sources).strip() + "\n```"))
        return mo.vstack(parts, gap=1).style(
            {
                "border": "1px solid rgba(128,128,128,.35)",
                "border-left": "4px solid #2563eb",
                "border-radius": "8px",
                "padding": "12px 16px",
                "margin": "6px 0",
            }
        )

    return (step_card,)


# ─────────────────────────────────────────────────────────────────────────────
# Widgets that keep their value while the rest of the app updates
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(mo):
    seed = mo.ui.number(start=0, stop=9999, value=1, label="Random seed")
    choice = mo.ui.radio(
        options=["LHS", "Maximin", "Random"], value="Maximin", label="**Experimental design**", inline=True
    )
    policy = mo.ui.radio(
        options={
            "Exploitation: lowest predicted distance": "Exploitation",
            "Exploration: highest uncertainty": "Exploration",
            "Expected improvement: balance both": "EI",
        },
        value="Expected improvement: balance both",
        label="**Policy used for planning the next experiment**",
    )
    confirm_reset = mo.ui.checkbox(label="Yes, erase my notebook")
    # Two page-wide switches: the Python for every step, and the functions behind it. They stay put while the page updates.
    show_py = mo.ui.switch(label="Show the Python for each step")
    show_fn = mo.ui.switch(label="Include the functions each step calls")
    return choice, confirm_reset, policy, seed, show_fn, show_py


@app.cell
def _(mo):
    PHASES = ["1. Initializing", "2. Model-guided runs", "3. Confirmation runs"]
    get_phase, set_phase = mo.state(PHASES[0])  # lets the Next / Back buttons change the phase tab
    return PHASES, get_phase, set_phase


@app.cell
def _(PHASES, get_phase, mo, set_phase):
    # The phase selector only rebuilds when the phase itself changes, so it keeps its place while the page updates.
    nav = mo.ui.tabs({name: mo.md("") for name in PHASES}, value=get_phase(), on_change=set_phase)

    return (nav,)


@app.cell
def _(PHASES, get_phase, mo, set_phase):
    # Stable Back / Next buttons, created once in their own cell (a state setter never reruns the cell that calls it).
    def _step(delta):
        return lambda _: set_phase(PHASES[min(max(PHASES.index(get_phase()) + delta, 0), len(PHASES) - 1)])

    back_btn = mo.ui.button(label="Back", on_click=_step(-1))
    next_btn = mo.ui.button(label="Next", kind="success", on_click=_step(1))
    return back_btn, next_btn


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: initializing (defining the model, choosing the initial experimental design)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(ANGLES, BANDS, choice, go, make_designs, min_distance, mo, seed):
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
                hovertemplate="experiment %{text}<br>angle %{x}°<br>bands %{y}<br>%{z}<extra></extra>",
            )
        )
        fig.update_layout(
            height=420,
            margin=dict(l=0, r=0, t=30, b=0),
            title=f"{name} design · minimum distance {min_distance(df):.2f}",
            scene=dict(
                xaxis=dict(title="draw angle (°)", range=[ANGLES[0], ANGLES[-1]]),
                yaxis=dict(title="rubber bands", tickvals=BANDS, range=[0.5, 3.5]),
                zaxis=dict(title="projectile"),
            ),
        )
        return mo.ui.plotly(fig)

    design_tabs = mo.ui.tabs({name: _plot(name, df) for name, df in designs.items()})
    chosen = designs[choice.value].copy()
    chosen.insert(0, "experiment", range(1, len(chosen) + 1))
    chosen.insert(1, "phase", "initial design")
    chosen.insert(2, "policy", f"{choice.value} design")
    chosen["distance"] = float("nan")
    chosen["notes"] = ""
    return chosen, design_tabs


@app.cell
def _(chosen, choice, mo, set_lab):
    adopt_button = mo.ui.button(
        label=f"Use the {choice.value} design and start the lab notebook",
        kind="success",
        on_click=lambda _: set_lab(chosen),
    )
    return (adopt_button,)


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
        # The table widget lets students add blank rows; those are not experiments, so ignore them.
        _raw = _raw[_raw["experiment"].notna() & _raw["projectile"].notna()].reset_index(drop=True)
        _dist = pd.to_numeric(_raw["distance"], errors="coerce")
        _typed = _raw["distance"].notna() & (_raw["distance"].astype(str).str.strip() != "")
        _bad = _typed & (_dist.isna() | (_dist < 0))
        nb = _raw.assign(dist=_dist, ok=_dist.notna() & (_dist >= 0), bad=_bad)

    if nb is None:
        n_core = n_done = 0
        best_obs = None
        init_done = False
        core_done = False
        pending = None
    else:
        n_core = int((nb["phase"] != "confirmation").sum())  # experiments counted against the budget
        n_done = int(nb["ok"].sum())
        best_obs = float(nb.loc[nb["ok"] & (nb["phase"] != "confirmation"), "dist"].min()) if n_done else None
        _init = nb[nb["phase"] == "initial design"]
        init_done = len(_init) > 0 and bool(_init["ok"].all())
        core_done = n_core >= BUDGET and bool(nb.loc[nb["phase"] != "confirmation", "ok"].all())
        _wait = nb[~nb["ok"] & ~nb["bad"]]
        pending = _wait.iloc[0] if len(_wait) else None
    remaining = BUDGET - n_core
    return best_obs, core_done, init_done, n_core, n_done, nb, pending, remaining


@app.cell
def _(factors, init_done, nb, score_grid, train_model):
    # Training: fit the Gaussian Process to every experiment with a recorded distance.
    if nb is None or not init_done:
        gp = None
        scores = None
    else:
        # Confirmation runs verify the model, so they are not used to train it.
        _train = nb[nb["ok"] & (nb["phase"] != "confirmation")]
        gp = train_model(_train[["projectile", "draw_angle", "rubber_bands"]], _train["dist"], factors)
        scores = score_grid(gp, float(_train["dist"].min()))
    return gp, scores


# ─────────────────────────────────────────────────────────────────────────────
# Actions: everything that edits the notebook
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(editor, pd, set_lab, virtual_catapult):
    def current_table():
        df = editor.value.reset_index(drop=True)
        return df[df["experiment"].notna() & df["projectile"].notna()].reset_index(drop=True)

    def record(experiment, value):
        """Write a measured distance into the notebook."""
        df = current_table()
        df.loc[df["experiment"] == experiment, "distance"] = float(value)
        set_lab(df)

    def append_experiments(projectile, angle, bands, phase, policy_name, count=1):
        """Add `count` pending rows (blank distance) in a single notebook update."""
        df = current_table()
        first = int(df["experiment"].max()) + 1 if len(df) else 1
        rows = [
            {
                "experiment": first + k,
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

    def fill_virtual(only=None):
        """Measure pending experiments with the virtual catapult."""
        df = current_table()
        d = pd.to_numeric(df["distance"], errors="coerce")
        for i in df.index[d.isna()]:
            if only is None or df.loc[i, "experiment"] == only:
                df.loc[i, "distance"] = virtual_catapult(
                    df.loc[i, "projectile"], df.loc[i, "draw_angle"], df.loc[i, "rubber_bands"], df.loc[i, "experiment"]
                )
        set_lab(df)

    def remove_last_unmeasured():
        """Take the most recently planned experiment that has no distance back out of the plan."""
        df = current_table()
        d = pd.to_numeric(df["distance"], errors="coerce")
        waiting = df.index[d.isna() & (df["phase"] != "initial design")]
        if len(waiting):
            set_lab(df.drop(waiting[-1]).reset_index(drop=True))

    return append_experiments, fill_virtual, record, remove_last_unmeasured


@app.cell
def _(fill_virtual, mo, pending, record, remove_last_unmeasured):
    # The "record a distance" box for the experiment that is waiting on a measurement.
    def _check(text):
        try:
            return None if float(text) >= 0 else "The distance can't be negative."
        except (TypeError, ValueError):
            return "Enter a number, such as 42.5"

    dist_form = mo.ui.text(placeholder="e.g. 42.5", label="Distance from the target").form(
        submit_button_label="Record in lab notebook",
        bordered=False,
        clear_on_submit=True,
        validate=_check,
        on_change=lambda text: record(int(pending["experiment"]), float(text)) if text is not None and pending is not None else None,
    )
    virtual_one_button = mo.ui.button(
        label="Run this experiment on the virtual catapult",
        on_click=lambda _: fill_virtual(int(pending["experiment"])) if pending is not None else None,
    )
    virtual_all_button = mo.ui.button(
        label="Run every pending experiment on the virtual catapult",
        on_click=lambda _: fill_virtual(),
    )
    undo_button = mo.ui.button(
        label="Take the last planned experiment back out of the plan",
        on_click=lambda _: remove_last_unmeasured(),
    )
    return dist_form, undo_button, virtual_all_button, virtual_one_button


@app.cell
def _(confirm_reset, io, mo, pd, set_lab):
    def _on_upload(files):
        if not files:
            return
        df = pd.read_csv(io.BytesIO(files[0].contents))
        if "run" in df and "experiment" not in df:  # notebooks saved by an earlier version
            df = df.rename(columns={"run": "experiment"})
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
def _(
    BUDGET,
    COLUMNS,
    best_obs,
    confirm_reset,
    editor,
    mo,
    n_core,
    n_done,
    nb,
    reset_button,
    upload,
    virtual_all_button,
):
    # The lab notebook panel. The same panel is shown in all three phases.
    if editor is None:
        _body = mo.callout(
            mo.md("The lab notebook is empty. Adopt an initial experimental design in **1. Initializing** to fill it in."),
            kind="neutral",
        )
    else:
        _issues = nb.loc[nb["bad"], "experiment"].tolist()
        _body = mo.vstack(
            [
                mo.hstack(
                    [
                        mo.stat(f"{n_core} / {BUDGET}", label="experiments planned"),
                        mo.stat(f"{n_done} / {len(nb)}", label="distances recorded"),
                        mo.stat("n/a" if best_obs is None else f"{best_obs:.1f}", label="best distance so far"),
                    ],
                    justify="start",
                    gap=3,
                ),
                mo.callout(
                    mo.md(f"Check experiment(s) **{', '.join(map(str, _issues))}**: distance must be a non-negative number."),
                    kind="danger",
                )
                if _issues
                else mo.md(""),
                editor,
            ]
        )
    _save = [
        mo.download(
            data=nb[COLUMNS].to_csv(index=False).encode() if nb is not None else b"",
            filename="catapult_lab_notebook.csv",
            mimetype="text/csv",
            label="Download lab notebook (.csv)",
        )
        if editor is not None
        else mo.md(""),
        upload,
    ]
    notebook_panel = mo.vstack(
        [
            mo.md(
                r"""
                ---
                ### Lab notebook

                Each row is one experiment. As the Level 1 system you execute the experiment on the catapult and return
                the **distance from the target** (processed data) to the Level 2 agent. Double-click a `distance` cell,
                type, and press Enter. Only `distance` and `notes` are editable. Every recorded distance becomes
                training data for the model.
                """
            ),
            _body,
            mo.md("**Save and restore.** Your work lives in this browser tab. Download it before closing and upload it later to continue."),
            mo.hstack(_save, justify="start", gap=2),
            mo.accordion(
                {
                    "No catapult handy? Use the virtual catapult": mo.vstack(
                        [
                            mo.md("A simulated catapult with measurement noise, for practice or demos."),
                            virtual_all_button if editor is not None else mo.md("_Adopt a design first._"),
                        ]
                    ),
                    "Start over": mo.hstack([confirm_reset, reset_button], justify="start", gap=2),
                }
            ),
        ]
    )
    return (notebook_panel,)


@app.cell
def _(dist_form, gp, mo, pending, predict_point, undo_button, virtual_one_button):
    # The box shown for the experiment that is waiting on a measurement (in whichever phase it belongs to).
    if pending is None:
        pending_box = None
    else:
        _expect = ""
        if gp is not None:
            _mu, _sd = predict_point(gp, pending["projectile"], int(pending["draw_angle"]), int(pending["rubber_bands"]))
            _expect = f"  \n_The model predicts a distance of about **{_mu:.1f}** (± {_sd:.1f}). How close was it?_"
        pending_box = mo.callout(
            mo.vstack(
                [
                    mo.md(
                        f"### Experiment {int(pending['experiment'])} is waiting for data\n"
                        f"Set the catapult to **{pending['projectile']}**, **{int(pending['rubber_bands'])} rubber band(s)**, "
                        f"draw angle **{int(pending['draw_angle'])}°**. Launch it, measure the distance from the target, "
                        f"and enter it here." + _expect
                    ),
                    dist_form,
                    mo.accordion(
                        {"No catapult? Simulate it": virtual_one_button}
                        | (
                            {"Changed your mind? Remove this experiment from the plan": undo_button}
                            if pending["phase"] != "initial design"
                            else {}
                        )
                    ),
                ]
            ),
            kind="warn",
        )
    return (pending_box,)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: model-guided runs (training -> planning -> experimental design)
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
                    text=obs["experiment"].astype(str),
                    textposition="middle center",
                    marker=dict(size=22, color="white", line=dict(color="black", width=1.5)),
                    textfont=dict(size=11, color="black"),
                    customdata=obs["dist"],
                    hovertemplate="experiment %{text}<br>measured distance %{customdata}<extra></extra>",
                    name="completed experiment (numbered)",
                    showlegend=(i == 0),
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
                        marker=dict(symbol="diamond", size=16, color="black", line=dict(color="white", width=2)),
                        hovertemplate="proposed experiment<extra></extra>",
                        name="proposed next experiment",
                        showlegend=True,
                        cliponaxis=False,
                    ),
                    row=1,
                    col=i + 1,
                )
            fig.update_xaxes(title_text="draw angle (°)", range=[ANGLES[0] - 0.5, ANGLES[-1] + 0.5], row=1, col=i + 1)
        fig.update_yaxes(tickvals=BANDS, title_text="rubber bands", row=1, col=1)
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
        return fig, best

    if scores is None:
        heat_fig = None
        best_idx = None
    else:
        heat_fig, best_idx = _heatmap_figure()
    return best_idx, heat_fig


@app.cell
def _(factors, gp, plan_next_experiment, policy, predict_point):
    if gp is None:
        suggestion = None
    else:
        _X_new, _obj_val = plan_next_experiment(gp, factors, policy.value)
        _r = _X_new.iloc[0]
        suggestion = {
            "projectile": _r["projectile"],
            "rubber_bands": int(_r["rubber_bands"]),
            "draw_angle": int(_r["draw_angle"]),
            "score": _obj_val,
        }
        suggestion["mu"], suggestion["sd"] = predict_point(
            gp, suggestion["projectile"], suggestion["draw_angle"], suggestion["rubber_bands"]
        )
    return (suggestion,)


@app.cell
def _(BUDGET, POLICY_NAMES, PROJECTILES, append_experiments, mo, n_core, nb, pending, policy, suggestion):
    # Buttons to add the proposed experiment to the plan (or one the student picks by hand).
    _can_queue = nb is not None and pending is None and n_core < BUDGET and suggestion is not None

    queue_button = mo.ui.button(
        label="Add the proposed experiment to the plan",
        kind="success",
        disabled=not _can_queue,
        on_click=lambda _: append_experiments(
            suggestion["projectile"], suggestion["draw_angle"], suggestion["rubber_bands"], "model-guided", POLICY_NAMES[policy.value]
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
            submit_button_label="Add my own experiment to the plan",
            submit_button_disabled=not _can_queue,
            bordered=False,
            on_change=lambda v: append_experiments(v["projectile"], v["angle"], int(v["bands"]), "model-guided", "manual")
            if v
            else None,
        )
    )
    return custom_card, queue_button


@app.cell
def _(go, nb, np):
    # Progress of the search: processed data for every experiment, with the best distance so far.
    def _progress_figure():
        d = nb[nb["ok"]].sort_values("experiment").copy()
        fig = go.Figure()
        core = d[d["phase"] != "confirmation"]
        for kind, g in d.groupby("phase"):
            fig.add_trace(
                go.Scatter(
                    x=g["experiment"],
                    y=g["dist"],
                    mode="markers",
                    name=kind,
                    marker=dict(size=11),
                    customdata=np.stack([g["projectile"], g["draw_angle"], g["rubber_bands"], g["policy"]], axis=-1),
                    hovertemplate="experiment %{x}: %{y}<br>%{customdata[0]}, %{customdata[1]}°, %{customdata[2]} bands<br>%{customdata[3]}<extra></extra>",
                )
            )
        if len(core):
            fig.add_trace(
                go.Scatter(
                    x=core["experiment"],
                    y=core["dist"].cummin(),
                    mode="lines",
                    line=dict(shape="hv", color="black", dash="dot"),
                    name="best so far",
                )
            )
        fig.update_layout(
            height=340,
            xaxis_title="experiment",
            yaxis_title="distance from target",
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(dtick=1),
        )
        return fig

    progress_plot = None if (nb is None or not nb["ok"].any()) else _progress_figure()
    return (progress_plot,)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: confirmation runs (verifying the best experiment)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(factors, gp, plan_next_experiment):
    # The model's best guess: the setting with the lowest predicted distance.
    if gp is None:
        best_settings = None
    else:
        _X, _ = plan_next_experiment(gp, factors, "Exploitation")
        _r = _X.iloc[0]
        best_settings = (_r["projectile"], int(_r["draw_angle"]), int(_r["rubber_bands"]))
    return (best_settings,)


@app.cell
def _(N_CONFIRM, append_experiments, best_settings, core_done, mo, nb):
    _has_confirm = nb is not None and bool((nb["phase"] == "confirmation").any())
    confirm_button = mo.ui.button(
        label=f"Add {N_CONFIRM} confirmation runs of the best experiment to the plan",
        kind="success",
        disabled=not (core_done and best_settings is not None and not _has_confirm),
        on_click=lambda _: append_experiments(*best_settings, "confirmation", "final best", count=N_CONFIRM),
    )
    return (confirm_button,)


# ─────────────────────────────────────────────────────────────────────────────
# The page: header, status bar and the three phases
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(BUDGET, core_done, best_obs, init_done, mo, n_core, n_done, nb, pending):
    if nb is None:
        _hint = "Phase 1: choose and adopt the initial experimental design."
    elif not init_done:
        _left = int((nb["phase"] == "initial design").sum() - nb[nb["phase"] == "initial design"]["ok"].sum())
        _hint = f"Phase 1: execute the initial experiments and record their distances ({_left} left)."
    elif pending is not None:
        _hint = f"Experiment {int(pending['experiment'])} needs data (phase: {pending['phase']})."
    elif n_core < BUDGET:
        _hint = "Phase 2: choose a policy and add the proposed experiment to the plan."
    elif core_done and not (nb["phase"] == "confirmation").any():
        _hint = "Phase 3: verify the final best experiment with confirmation runs."
    else:
        _hint = "Phase 3: report the mean and standard deviation of the confirmation runs."
    status = mo.hstack(
        [
            mo.stat(f"{n_core} / {BUDGET}", label="experiments planned"),
            mo.stat(f"{n_done}", label="distances recorded"),
            mo.stat("n/a" if best_obs is None else f"{best_obs:.1f}", label="best distance so far"),
            mo.callout(mo.md(_hint), kind="info"),
        ],
        justify="start",
        align="center",
        gap=3,
    ).style({"min-height": "110px"})
    return (status,)


@app.cell
def _(mo):
    # The course's autonomous-science loop, for reference.
    _img = mo.notebook_location() / "public" / "automated_science_loop.webp"
    if type(_img).__name__ == "URLPath":  # running in the browser (WASM): the image is fetched by URL
        loop_figure = mo.Html(
            f'<img src="{_img}" width="620" style="max-width:100%" alt="The autonomous science loop, Levels 0 to 4">'
        )
    else:  # running on a local server: read the file
        loop_figure = mo.image(src=_img, alt="The autonomous science loop, Levels 0 to 4", width=620)
    return (loop_figure,)


# ─────────────────────────────────────────────────────────────────────────────
# The page. Every block below is its own cell, so changing one step redraws only that step
# and the rest of the page stays exactly where it is.
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(loop_figure, mo):
    mo.vstack(
        [
            mo.md(
                "# Catapult: Guided Experimentation\n"
                "This activity runs the **Level 2 loop**. A Level 2 agent trains a model on processed data, plans the next "
                "experiment, and hands the experimental design to a Level 1 system. **You are the Level 1 system**: you "
                "schedule, compile and run each experiment on the catapult, process the raw measurement into a distance from "
                "the target, and return that data to the agent. The goal is to find the best catapult settings in only "
                "**12 experiments**. The code for this activity is in the "
                "[PyAutoSci library on GitHub](https://github.com/pauljensen/PyAutoSci)."
            ),
            mo.accordion({"Where this sits in the autonomous science loop": loop_figure}),
        ]
    )
    return


@app.cell
def _(status):
    status
    return


@app.cell
def _(mo, nav, show_fn, show_py):
    mo.vstack([nav, mo.hstack([show_py, show_fn], justify="start", gap=2)], gap=1)
    return


# ── Phase 1: initializing ───────────────────────────────────────────────────


@app.cell
def _(PHASES, mo, nav):
    mo.md("### Initializing: defining the model") if nav.value == PHASES[0] else None
    return


@app.cell
def _(FACTORSET_SOURCE, PHASES, mo, nav, step_card):
    step_card(
        1,
        "Define the problem and the factors",
        [
            mo.md(
                "**Problem.** Choose the *projectile*, number of *rubber bands* and *draw angle* that make the ball "
                "land as close to the target as possible, using only 12 experiments.\n\n"
                "**Model.** A Gaussian process relates those three factors to the distance from the target. Before any "
                "data exist it is uninformative: every setting is equally uncertain. It has to be trained, and training "
                "needs data."
            )
        ],
        code="""
factors = FactorSet()
factors.add_categorical(name="projectile", levels=["pingpong", "whiffle"])
factors.add_continuous(name="draw_angle", minimum=20, maximum=120)
factors.add_ordinal(name="rubber_bands", levels=[1, 2, 3])
""",
        functions=(FACTORSET_SOURCE,),
    ) if nav.value == PHASES[0] else None
    return


@app.cell
def _(PHASES, create_design, design_tabs, latin_hypercube, make_designs, min_distance, mo, nav, seed, step_card, to_settings):
    step_card(
        2,
        "Create and compare initial designs",
        [
            mo.md(
                "With no trained model to plan from, the first 6 experiments are chosen to cover the factor space. "
                "The **minimum distance** of a design is the smallest distance between any two of its experiments "
                "(in the scaled factor space); a larger minimum distance means fewer near-duplicate experiments. "
                "Drag a plot to rotate it."
            ),
            seed,
            design_tabs,
        ],
        code=f"""
n = 6
X_LHS = create_design("LHS", factors, n, seed={seed.value})
X_maximin = create_design("Maximin", factors, n, seed={seed.value})
X_random = create_design("Random", factors, n, seed={seed.value})
""",
        functions=(create_design, make_designs, to_settings, latin_hypercube, min_distance),
    ) if nav.value == PHASES[0] else None
    return


@app.cell
def _(PHASES, adopt_button, chosen, choice, mo, nav, step_card):
    _var = {"LHS": "X_LHS", "Maximin": "X_maximin", "Random": "X_random"}[choice.value]
    step_card(
        3,
        "Choose a design",
        [
            choice,
            mo.md(f"**The 6 experiments of the {choice.value} design**"),
            mo.ui.table(chosen, selection=None, pagination=False),
            adopt_button,
            mo.callout(
                mo.md(
                    "Adopting a design **replaces** the lab notebook, so do this once. "
                    "Then run the experiments as the Level 1 system and record the data in Step 4."
                ),
                kind="warn",
            ),
        ],
        code=f"X = {_var}   # the design you chose\nX",
    ) if nav.value == PHASES[0] else None
    return


@app.cell
def _(PHASES, mo, nav, nb, pending, pending_box, step_card):
    if nav.value == PHASES[0]:
        _ys = []
        if nb is not None:
            _d = nb[nb["phase"] == "initial design"]
            _ys = [float(v) for v in _d.loc[_d["ok"], "dist"]]
        _box = pending_box if (pending is not None and pending["phase"] == "initial design") else mo.callout(
            mo.md(
                "Adopt a design in Step 3 first."
                if nb is None
                else "All 6 initial experiments are recorded. Every distance is in the **lab notebook** below, where you can edit it."
            ),
            kind="neutral",
        )
        _out = step_card(
            4,
            "Run the experiments and record the distances",
            [_box],
            code=f"""
# one distance from the target for each experiment of X, in order (from your lab notebook)
y = {_ys}   # {len(_ys)} of 6 recorded
""",
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, encode, fit_gp, init_done, mo, nav, nb, step_card, train_model):
    if nav.value == PHASES[0]:
        if nb is None or not init_done:
            _out = step_card(
                5,
                "Train the model",
                [mo.callout(mo.md("This step unlocks when all 6 initial distances are recorded."), kind="neutral")],
            )
        else:
            _d = nb[nb["phase"] == "initial design"]
            _out = step_card(
                5,
                "Train the model",
                [mo.md("All 6 distances are recorded, so the Level 2 agent can **train** the Gaussian Process on them.")],
                code=f"""
X = pd.DataFrame({{
    "projectile":   {list(_d["projectile"])},
    "draw_angle":   {[int(v) for v in _d["draw_angle"]]},
    "rubber_bands": {[int(v) for v in _d["rubber_bands"]]},
}})
y = {[float(v) for v in _d["dist"]]}

gp = train_model(X, y, factors)
""",
                functions=(train_model, fit_gp, encode),
            )
    else:
        _out = None
    _out
    return


# ── Phase 2: model-guided runs ──────────────────────────────────────────────


@app.cell
def _(PHASES, init_done, mo, nav, nb):
    if nav.value == PHASES[1]:
        _out = mo.vstack(
            [
                mo.md(
                    r"""
                    ### Model-guided runs: training, planning, experimental design

                    The Level 2 agent **trains** the model on all the processed data in the lab notebook, then **plans**: a policy
                    scores every possible experiment and the highest-scoring one becomes the next entry in the experimental design.
                    You execute it as the Level 1 system and return the data, and the loop repeats until the budget of
                    12 experiments is spent.
                    """
                ),
                mo.md("")
                if (nb is not None and init_done)
                else mo.callout(
                    mo.md("The model can be trained once all 6 initial experiments have recorded distances (see **1. Initializing**)."),
                    kind="neutral",
                ),
            ]
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(BUDGET, N_INITIAL, PHASES, core_done, init_done, mo, nav, nb, next_btn, pending):
    # Loop tracker: makes it explicit that Steps 1-4 repeat once per model-guided experiment, and says what to do after the last one.
    if nav.value == PHASES[1] and nb is not None and init_done:
        _total = BUDGET - N_INITIAL
        _done = int((nb["ok"] & (nb["phase"] == "model-guided")).sum())
        _stages = ["Step 1-2: train and plan", "Step 3: run and record", "Step 4: update model"]
        if core_done:
            _out = mo.callout(
                mo.vstack(
                    [
                        mo.md(
                            f"**The loop is finished: all {_total} model-guided experiments are recorded ({BUDGET} of {BUDGET} in the budget).** "
                            "There is nothing left to plan. Move on to the confirmation runs to verify the model's best experiment."
                        ),
                        mo.hstack([next_btn], justify="start"),
                    ]
                ),
                kind="success",
            )
        else:
            _has_pending = pending is not None and pending["phase"] == "model-guided"
            _now = _stages[1] if _has_pending else _stages[0]
            _chips = "  \u2192  ".join(f"**{x}**" if x == _now else x for x in _stages)
            _out = mo.callout(
                mo.md(
                    f"**Loop {_done + 1} of {_total}.** Steps 1-4 below repeat once for each of the {_total} model-guided experiments, "
                    f"so you will return to Step 1 after every recorded distance. After loop {_total} this page will tell you to continue to the confirmation runs.\n\n"
                    f"{_chips}\n\n"
                    f"You are here: **{_now}**."
                ),
                kind="info",
            )
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, encode, heat_fig, init_done, mo, nav, nb, policy, score_grid, step_card):
    _blurbs = {
        "Exploitation": "Proposes the setting the model *predicts* will land closest to the target. Effective once the model is good, but it can get stuck near what it already knows.",
        "Exploration": "Proposes the setting the model is *least certain about*. Effective for learning the whole factor space, but it does not try to hit the target.",
        "EI": "**Expected improvement** balances both: it favors settings that are predicted to beat the best distance so far, or that are uncertain enough that they might.",
    }
    if nav.value == PHASES[1] and nb is not None and init_done:
        _n = int((nb["ok"] & (nb["phase"] != "confirmation")).sum())
        _out = step_card(
            1,
            "Plot the heat maps",
            [
                mo.md(
                    "The trained model scores every possible experiment. White circles are completed experiments "
                    "(numbered); the black diamond is the policy's proposal. Choose a policy to see its map."
                ),
                policy,
                mo.callout(mo.md(_blurbs[policy.value]), kind="info"),
                mo.ui.plotly(heat_fig),
            ],
            code=f"""
# gp is trained on the {_n} experiments recorded so far
scores = score_grid(gp, y_best=min(y))
scores["Exploitation"]   # predicted distance for every setting (lower is better)
scores["Exploration"]    # the model's uncertainty (standard deviation)
scores["EI"]             # expected improvement over the best distance so far
""",
            functions=(score_grid, encode),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(
    BUDGET,
    PHASES,
    custom_card,
    init_done,
    mo,
    n_core,
    nav,
    nb,
    pending,
    plan_next_experiment,
    policy,
    queue_button,
    remaining,
    score_grid,
    step_card,
    suggestion,
):
    if nav.value == PHASES[1] and nb is not None and init_done:
        if pending is not None and pending["phase"] == "model-guided":
            _body = [mo.callout(mo.md(f"Experiment {int(pending['experiment'])} was planned. Run it and record its distance in Step 3."), kind="success")]
        elif pending is not None:
            _body = [mo.callout(mo.md(f"Experiment {int(pending['experiment'])} still needs data (see its phase tab or the lab notebook)."), kind="warn")]
        elif n_core >= BUDGET:
            _body = [mo.callout(mo.md("**The budget of 12 experiments is spent.** Continue with **3. Confirmation runs**."), kind="success")]
        else:
            _body = [
                mo.md(
                    f"**Proposed experiment {n_core + 1}:** {suggestion['projectile']}, **{suggestion['rubber_bands']}** "
                    f"rubber band(s), draw angle **{suggestion['draw_angle']}°**. The model predicts a distance of "
                    f"**{suggestion['mu']:.1f}** (± {suggestion['sd']:.1f}). {remaining} experiment(s) left in the budget."
                ),
                queue_button,
                mo.accordion({"Or override the policy and choose my own experiment": custom_card}),
            ]
        _out = step_card(
            2,
            "Select a policy and plan the next experiment",
            _body,
            code=f"""
# Iteration {max(n_core - 6, 0) + 1}
policy = "{policy.value}"   # "Exploitation", "Exploration" or "EI"
X_new, obj_val = plan_next_experiment(gp, factors, policy)
X_new     # -> {suggestion["projectile"]}, {suggestion["draw_angle"]} degrees, {suggestion["rubber_bands"]} rubber band(s)
obj_val   # -> {suggestion["score"]:.3f}
""",
            functions=(plan_next_experiment, score_grid),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, init_done, mo, nav, nb, pending, pending_box, step_card):
    if nav.value == PHASES[1] and nb is not None and init_done:
        _done = nb[nb["ok"] & (nb["phase"] == "model-guided")]
        if pending is not None and pending["phase"] == "model-guided":
            _body = [pending_box]
        else:
            _body = [mo.callout(mo.md("Add an experiment to the plan in Step 2, then run it on the catapult and record the distance here."), kind="neutral")]
        _last = (
            f"y_new = {float(_done['dist'].iloc[-1])}   # experiment {int(_done['experiment'].iloc[-1])}, from your lab notebook"
            if len(_done)
            else "y_new = ...   # the distance you measure"
        )
        _out = step_card(3, "Run it and record the distance", _body, code=f"# run X_new on the catapult and measure the distance from the target\n{_last}")
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, encode, fit_gp, init_done, mo, nav, nb, step_card, train_model, update_model):
    if nav.value == PHASES[1] and nb is not None and init_done:
        _out = step_card(
            4,
            "Update the model",
            [mo.md("Recording a distance retrains the model on every experiment so far, and the loop returns to Step 1.")],
            code="gp = update_model(gp, X_new, y_new, factors)",
            functions=(update_model, train_model, fit_gp, encode),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, init_done, mo, nav, nb, progress_plot):
    if nav.value == PHASES[1] and nb is not None and init_done and progress_plot is not None:
        _out = mo.vstack(
            [mo.md("#### Progress\nLower is better. The dotted line is the best distance found so far."), mo.ui.plotly(progress_plot)]
        )
    else:
        _out = None
    _out
    return


# ── Phase 3: confirmation runs ──────────────────────────────────────────────


@app.cell
def _(PHASES, best_settings, mo, nav, nb):
    if nav.value == PHASES[2]:
        _out = mo.vstack(
            [
                mo.md(
                    r"""
                    ### Confirmation runs: verifying

                    Once the budget is spent, we stop exploring and **exploit** the model: its best prediction is the **final best experiment**. A model can be wrong,
                    so we **verify** it: repeat that experiment several times and compare the processed data with what the model
                    predicted. The spread of the replicates also shows how repeatable the catapult is.
                    """
                ),
                mo.md("")
                if (nb is not None and best_settings is not None)
                else mo.callout(mo.md("Confirmation runs become available after the model-guided runs."), kind="neutral"),
            ]
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(BUDGET, PHASES, best_settings, core_done, n_core, nav, nb, plan_next_experiment, mo, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
        _p, _a, _b = best_settings
        _out = step_card(
            1,
            "Find the model's best experiment",
            [
                mo.md(
                    "During the model-guided runs the policy could also explore. Here we only **exploit**: the model scores every "
                    "possible experiment and we take the one with the **lowest predicted distance from the target**, with no "
                    "reward for exploring uncertain settings (the *Exploitation* policy)."
                ),
                mo.md(
                    ("**Final best experiment:** " if core_done else "**The model's current best experiment:** ")
                    + f"{_p}, **{_b}** rubber band(s), draw angle **{_a}°**. "
                    + ("" if core_done else f"_(Tentative: {BUDGET - n_core} experiment(s) are still left in the budget.)_")
                )
            ],
            code=f"""
policy = "Exploitation"
X_best, obj_val = plan_next_experiment(gp, factors, policy)
X_best   # -> {_p}, {_a} degrees, {_b} rubber band(s)
""",
            functions=(plan_next_experiment,),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(N_CONFIRM, PHASES, best_settings, confirm_button, core_done, mo, nav, nb, pending, pending_box, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
        _y = [float(v) for v in nb.loc[(nb["phase"] == "confirmation") & nb["ok"], "dist"]]
        if not core_done:
            _body = [mo.callout(mo.md("Confirmation runs unlock when all 12 experiments of the first two phases have recorded distances."), kind="neutral")]
        else:
            _body = [confirm_button]
            if pending is not None and pending["phase"] == "confirmation":
                _body.append(pending_box)
        _out = step_card(
            2,
            f"Perform the best experiment {N_CONFIRM} times and record the distances",
            _body,
            code=f"""
# run X_best {N_CONFIRM} times on the catapult and record each distance
y_best = {_y}   # {len(_y)} of {N_CONFIRM} recorded
""",
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(COLUMNS, N_CONFIRM, PHASES, best_settings, gp, mo, nav, nb, np, predict_point, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
        _p, _a, _b = best_settings
        _conf = nb[(nb["phase"] == "confirmation") & nb["ok"]]
        _y = [float(v) for v in _conf["dist"]]
        _body = [mo.callout(mo.md("Record the confirmation runs in Step 2 first."), kind="neutral")]
        if len(_conf):
            _m = float(_conf["dist"].mean())
            _s = float(_conf["dist"].std(ddof=1)) if len(_conf) > 1 else float("nan")
            _mu, _sd = predict_point(gp, _p, _a, _b)
            _verdict = (
                "within the model's uncertainty, so the model is verified"
                if abs(_m - _mu) <= 2 * max(_sd, 1e-9) + (_s if _s == _s else 0)
                else "outside the model's uncertainty, so the model has not been verified"
            )
            _report = (
                "# Catapult activity report\n\n"
                f"Final best experiment: {_p}, {_b} rubber band(s), draw angle {_a} degrees.\n\n"
                f"Model prediction: {_mu:.1f} (+/- {_sd:.1f})\n\n"
                f"Confirmation runs ({len(_conf)}): " + ", ".join(f"{v:.1f}" for v in _conf["dist"])
                + f"\n\nMean: {_m:.1f}"
                + (f"\n\nStandard deviation: {_s:.1f}" if len(_conf) > 1 else "")
                + "\n\n## Lab notebook (CSV)\n\n```\n"
                + nb[COLUMNS].to_csv(index=False)
                + "```\n"
            )
            _body = [
                mo.md(
                    f"**{len(_conf)} of {N_CONFIRM} confirmation runs recorded.**  \n"
                    f"Mean distance from the target: **{_m:.1f}**"
                    + (f", standard deviation: **{_s:.1f}**" if len(_conf) > 1 else "")
                    + f".  \nThe model predicted **{_mu:.1f}** (± {_sd:.1f}); the measured mean is {_verdict}."
                ),
                mo.download(data=_report.encode(), filename="catapult_report.md", mimetype="text/markdown", label="Download report (.md)"),
            ]
        _out = step_card(
            3,
            "Calculate the mean and standard deviation",
            _body,
            code=f"""
np.mean(y_best)          # -> {f"{float(np.mean(_y)):.1f}" if _y else "n/a"}
np.std(y_best, ddof=1)   # -> {f"{float(np.std(_y, ddof=1)):.1f}" if len(_y) > 1 else "n/a"}
""",
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(PHASES, mo, nav, nb, progress_plot):
    if nav.value == PHASES[2] and nb is not None and progress_plot is not None:
        _out = mo.vstack([mo.md("#### Progress\nLower is better."), mo.ui.plotly(progress_plot)])
    else:
        _out = None
    _out
    return


# ── Below every phase: the lab notebook, then Back / Next ──────────────────


@app.cell
def _(notebook_panel):
    notebook_panel
    return


@app.cell
def _(PHASES, back_btn, core_done, init_done, mo, nav, next_btn):
    # Back / Next buttons at the bottom of the page. Next unlocks when the current phase is complete.
    _i = PHASES.index(nav.value)
    _unlocked = [init_done, core_done, False][_i]
    _items = []
    if _i > 0:
        _items.append(back_btn)
    if _i < len(PHASES) - 1:
        if _unlocked:
            _items.append(next_btn)
        else:
            _items.append(
                mo.md(
                    f"**Next: {PHASES[_i + 1]}** is locked. "
                    + (
                        "Record all 6 initial distances to continue."
                        if _i == 0
                        else "Spend the 12-experiment budget and record every distance to continue."
                    )
                )
            )
    mo.vstack([mo.md("---"), mo.hstack(_items, justify="start", align="center", gap=2)])
    return


if __name__ == "__main__":
    app.run()
