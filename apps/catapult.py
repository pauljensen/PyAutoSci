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
    import itertools
    import json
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
        itertools,
        json,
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
    # What stays the same however the experiment is set up.
    N_CONFIRM = 3  # replicates of the final best experiment (not part of the budget)
    HEAD = ["experiment", "phase", "policy"]  # lab notebook columns before the factors
    TAIL = ["distance", "notes"]  # lab notebook columns after the factors
    POLICY_NAMES = {"Exploitation": "Exploitation", "Exploration": "Exploration", "EI": "Expected improvement"}
    return HEAD, N_CONFIRM, POLICY_NAMES, TAIL


@app.cell
def _():
    # Small helpers for showing settings.
    def native(v):
        return v.item() if hasattr(v, "item") else v

    def describe(settings, bold=True):
        """{'draw_angle': 120, ...} -> 'draw_angle: **120**, ...'"""
        return ", ".join(f"{k}: **{native(v)}**" if bold else f"{k}={native(v)}" for k, v in dict(settings).items())

    return describe, native


@app.cell
def _(json, pd):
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

    def default_factors():
        factors = FactorSet()
        factors.add_categorical(name="projectile", levels=["pingpong", "whiffle"])
        factors.add_continuous(name="draw_angle", minimum=20, maximum=120)
        factors.add_ordinal(name="rubber_bands", levels=[1, 2, 3])
        return factors

    # The editable table behind Step 1: one row per factor.
    DEFAULT_TABLE = pd.DataFrame(
        {
            "name": ["draw_angle", "projectile", "rubber_bands"],
            "type": ["Continuous", "Categorical", "Ordinal"],
            "min": [20.0, float("nan"), float("nan")],
            "max": [120.0, float("nan"), float("nan")],
            "levels": ["", "pingpong, whiffle", "1, 2, 3"],
        }
    )

    def parse_factors(table):
        """Turn the factor table into a FactorSet, or explain what is wrong with it."""
        kinds = {"continuous": "Continuous", "ordinal": "Ordinal", "categorical": "Categorical"}
        reserved = ["experiment", "phase", "policy", "distance", "notes", "dist", "ok", "bad"]
        factors, errors, seen = FactorSet(), [], set()

        def number(x):
            v = pd.to_numeric(x, errors="coerce")
            if pd.isna(v):
                return None
            return int(v) if float(v).is_integer() else float(v)

        for _, row in table.iterrows():
            name = "" if pd.isna(row["name"]) else str(row["name"]).strip().replace(" ", "_")
            if not name:
                continue  # blank rows are ignored
            kind = kinds.get(str(row["type"]).strip().lower())
            parts = [] if pd.isna(row["levels"]) else [p.strip() for p in str(row["levels"]).split(",") if p.strip()]
            if name in seen or name in reserved:
                errors.append(f"**{name}**: the name is already used. Pick another one.")
            elif kind is None:
                errors.append(f"**{name}**: type must be Continuous, Ordinal or Categorical.")
            elif kind == "Continuous":
                lo, hi = number(row["min"]), number(row["max"])
                if lo is None or hi is None or lo >= hi:
                    errors.append(f"**{name}**: a continuous factor needs numeric `min` below `max`.")
                else:
                    factors.add_continuous(name=name, minimum=lo, maximum=hi)
            elif kind == "Ordinal":
                nums = [number(p) for p in parts]
                if len(set(parts)) < 2 or None in nums:
                    errors.append(f"**{name}**: an ordinal factor needs at least 2 numeric `levels`, such as `1, 2, 3`.")
                else:
                    factors.add_ordinal(name=name, levels=sorted(set(nums)))
            else:
                if len(set(parts)) < 2:
                    errors.append(f"**{name}**: a categorical factor needs at least 2 `levels`, such as `pingpong, whiffle`.")
                else:
                    factors.add_categorical(name=name, levels=list(dict.fromkeys(parts)))
            seen.add(name)
        if not errors and not 2 <= len(factors.factors) <= 5:
            errors.append("Use between 2 and 5 factors.")
        return factors, errors

    def factors_code(factors):
        """The calls that rebuild `factors` (continuous factors were inserted last-to-first)."""
        cont = [f for f in factors.factors if f[2] == "Continuous"][::-1]
        rest = [f for f in factors.factors if f[2] != "Continuous"]
        lines = ["factors = FactorSet()"]
        for name, levels, kind in cont + rest:
            q = json.dumps(name)
            if kind == "Continuous":
                lines.append(f"factors.add_continuous(name={q}, minimum={levels[0]}, maximum={levels[1]})")
            else:
                lines.append(f"factors.add_{kind.lower()}(name={q}, levels={json.dumps(levels)})")
        return "\n".join(lines)

    return DEFAULT_TABLE, FACTORSET_SOURCE, FactorSet, default_factors, factors_code, parse_factors


@app.cell
def _(FactorSet, HEAD, TAIL, default_factors, factor_editor, get_setup, n_guided, n_initial, parse_factors):
    # The experiment being run: its factors and budget. Until a design is adopted this follows the controls in
    # Step 1. Afterwards it is fixed by the lab notebook (adopted here, or loaded from a saved file).
    _fixed = get_setup()
    locked = _fixed is not None
    errors = []
    if locked:
        factors = FactorSet()
        factors.factors = [[n, lv, k] for n, lv, k in _fixed["factors"]]
        N_INITIAL, N_GUIDED = _fixed["n_initial"], _fixed["n_guided"]
    else:
        factors, errors = parse_factors(factor_editor.value)
        N_INITIAL, N_GUIDED = n_initial.value, n_guided.value
        if errors:
            factors = default_factors()  # keeps the rest of the page working while the table is being fixed
    valid = not errors
    BUDGET = N_INITIAL + N_GUIDED
    fnames = [f[0] for f in factors.factors]
    COLUMNS = HEAD + fnames + TAIL
    setup_spec = {"factors": factors.factors, "n_initial": N_INITIAL, "n_guided": N_GUIDED}
    return BUDGET, COLUMNS, N_GUIDED, N_INITIAL, errors, factors, fnames, locked, setup_spec, valid


@app.cell
def _(np, pd):
    # ── Initial designs ──────────────────────────────────────────────────────
    # Each design is a set of points in the unit cube, then mapped to real settings.

    def resolution(lo, hi):
        """Decimals for a continuous factor: whole numbers when its range is wide, otherwise two decimals."""
        return 0 if (hi - lo >= 20 and float(lo).is_integer() and float(hi).is_integer()) else 2

    def to_settings(u, factors):
        """Unit-cube points (one column per factor) -> real catapult settings."""
        cols = {}
        for j, (name, levels, kind) in enumerate(factors.factors):
            if kind == "Continuous":
                v = np.round(levels[0] + u[:, j] * (levels[1] - levels[0]), resolution(*levels))
                cols[name] = v.astype(int) if resolution(*levels) == 0 else v
            else:
                cols[name] = [levels[min(int(x * len(levels)), len(levels) - 1)] for x in u[:, j]]
        return pd.DataFrame(cols)

    def latin_hypercube(rng, n, d):
        """One point in each of n strata per dimension, randomly paired across dimensions."""
        strata = np.column_stack([rng.permutation(n) for _ in range(d)])
        return (strata + rng.random((n, d))) / n

    def encode(df, factors):
        """Rescale every factor to [0, 1] so one length-scale per factor is comparable."""
        cols = []
        for name, levels, kind in factors.factors:
            if kind == "Continuous":
                cols.append((df[name].to_numpy(float) - levels[0]) / (levels[1] - levels[0]))
            else:
                cols.append(np.array([levels.index(v) for v in df[name]], float) / (len(levels) - 1))
        return np.column_stack(cols)

    def min_distance(df, factors):
        """Minimum pairwise distance between experiments in the scaled factor space (unit cube). Bigger = better coverage."""
        z = encode(df, factors)
        d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        return float(d[np.triu_indices(len(z), k=1)].min())

    def make_designs(seed, factors, n):
        d = len(factors.factors)
        rng = np.random.default_rng(seed)
        lhs = to_settings(latin_hypercube(rng, n, d), factors)
        random_ = to_settings(rng.random((n, d)), factors)
        # Maximin: draw many Latin hypercubes and keep the most spread-out one.
        candidates = [to_settings(latin_hypercube(rng, n, d), factors) for _ in range(500)]
        maximin = max(candidates, key=lambda c: min_distance(c, factors))
        return {"LHS": lhs, "Maximin": maximin, "Random": random_}

    def create_design(design, factors, n=6, seed=1):
        """An initial experimental design ("LHS", "Maximin" or "Random"): n experiments covering the factor space."""
        return make_designs(seed, factors, n)[design]

    return create_design, encode, latin_hypercube, make_designs, min_distance, resolution, to_settings


@app.cell
def _(ConstantKernel, GaussianProcessRegressor, RBF, encode, itertools, norm, np, pd, resolution, warnings):
    # ── The Gaussian Process model ───────────────────────────────────────────

    def fit_gp(X_df, y, factors):
        """Fit a GP (smooth RBF kernel, one length-scale per factor) to the experiments so far."""
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF([0.5] * len(factors.factors), (0.05, 10.0))
        gp = GaussianProcessRegressor(kernel, alpha=1e-4, normalize_y=True, n_restarts_optimizer=3, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(encode(X_df, factors), np.asarray(y, float))
        return gp

    def build_grid(factors, max_points=20000):
        """Every setting the catapult can take. Continuous factors are sampled on a fine grid."""
        n_cont = sum(kind == "Continuous" for _, _, kind in factors.factors)
        n_fixed = int(np.prod([len(lv) for _, lv, kind in factors.factors if kind != "Continuous"] or [1]))
        m = 101 if not n_cont else int(max(11, min(101, (max_points / n_fixed) ** (1 / n_cont))))
        axes = []
        for name, levels, kind in factors.factors:
            if kind == "Continuous":
                digits = resolution(*levels)
                a = np.unique(np.round(np.linspace(levels[0], levels[1], m), digits))
                axes.append([int(v) for v in a] if digits == 0 else [float(v) for v in a])
            else:
                axes.append(list(levels))
        grid = pd.DataFrame(list(itertools.product(*axes)), columns=[f[0] for f in factors.factors])
        return grid, axes

    def score_grid(gp, y_best):
        """Predicted distance (mean), uncertainty (std) and expected improvement for every setting."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = gp.predict(encode(gp.grid_, gp.factors_), return_std=True)
        sd = np.maximum(sd, 1e-9)
        gain = y_best - mu  # how much better than our best distance so far?
        z = gain / sd
        ei = gain * norm.cdf(z) + sd * norm.pdf(z)
        shape = tuple(len(a) for a in gp.axes_)
        return {
            "Exploitation": mu.reshape(shape),
            "Exploration": sd.reshape(shape),
            "EI": ei.reshape(shape),
            "mu": mu,
            "sd": sd,
            "ei": ei,
        }

    def predict_point(gp, settings):
        row = pd.DataFrame([dict(settings)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = gp.predict(encode(row, gp.factors_), return_std=True)
        return float(mu[0]), float(sd[0])

    def train_model(X, y, factors):
        """Train a Gaussian Process on the experiments X (decoded settings) and their measured distances y."""
        gp = fit_gp(X, y, factors)
        gp.X_df_, gp.y_ = X.reset_index(drop=True), np.asarray(y, float)  # remembered so the model can be updated
        gp.factors_ = factors
        gp.grid_, gp.axes_ = build_grid(factors)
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
        return gp.grid_.iloc[[k]].reset_index(drop=True), float(z.ravel()[k])

    return build_grid, fit_gp, plan_next_experiment, predict_point, score_grid, train_model, update_model


@app.cell
def _(np):
    # ── A virtual catapult (for practice, demos, or when the hardware is unavailable) ──
    # A made-up physics model with noise. The real catapult replaces this entirely.
    TARGET = 180  # cm
    VIRTUAL_DEFAULTS = {"projectile": "pingpong", "draw_angle": 70, "rubber_bands": 2, "release_angle": 45}  # used when a factor is not varied

    def virtual_catapult(settings, experiment):
        """Distance from the target for one experiment. Only these four factors affect the simulation."""
        s = VIRTUAL_DEFAULTS | {k: v for k, v in dict(settings).items() if k in VIRTUAL_DEFAULTS}
        speed = {"pingpong": 1.0, "whiffle": 0.75}.get(s["projectile"], 0.9)
        energy = float(s["rubber_bands"]) * float(s["draw_angle"]) / 100
        landing = speed * 120 * energy**0.8 * (1 - 0.25 * ((float(s["draw_angle"]) - 80) / 60) ** 2)
        landing *= np.sin(np.radians(2 * float(s["release_angle"])))  # range of a projectile launched at this angle (45 = longest)
        landing += np.random.default_rng(1000 + int(experiment)).normal(0, 6)  # measurement noise
        return round(abs(landing - TARGET), 1)  # distance from the target

    return TARGET, VIRTUAL_DEFAULTS, virtual_catapult



@app.cell
def _(mo):
    get_lab, set_lab = mo.state(None)  # the lab notebook (a DataFrame, or None before a design is adopted)
    get_setup, set_setup = mo.state(None)  # the factors and budget the notebook was made with (None before adoption)
    return get_lab, get_setup, set_lab, set_setup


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
def _(DEFAULT_TABLE, mo):
    factor_editor = mo.ui.data_editor(DEFAULT_TABLE, label="")
    n_initial = mo.ui.slider(3, 12, value=6, label="Space-filling design: initial experiments", show_value=True)
    n_guided = mo.ui.slider(1, 12, value=6, label="Model-guided experiments", show_value=True)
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
    confirm_reset = mo.ui.checkbox(label="confirm restart")
    # Two page-wide switches: the Python for every step, and the functions behind it. They stay put while the page updates.
    show_py = mo.ui.switch(label="Show the Python for each step")
    show_fn = mo.ui.switch(label="Include the functions each step calls")
    return choice, confirm_reset, factor_editor, n_guided, n_initial, policy, seed, show_fn, show_py


@app.cell
def _(mo):
    PHASES = ["1. Screening and initializing", "2. Model-guided runs", "3. Confirmation runs"]
    get_phase, set_phase = mo.state(PHASES[0])  # lets the Next / Back buttons change the phase tab
    get_jump, set_jump = mo.state(0)  # counts Back / Next clicks, so the page can scroll back to the top
    return PHASES, get_jump, get_phase, set_jump, set_phase


@app.cell
def _(PHASES, get_phase, mo, set_phase):
    # The phase selector only rebuilds when the phase itself changes, so it keeps its place while the page updates.
    nav = mo.ui.tabs({name: mo.md("") for name in PHASES}, value=get_phase(), on_change=set_phase)

    return (nav,)


@app.cell
def _(PHASES, get_phase, mo, set_jump, set_phase):
    # Stable Back / Next buttons, created once in their own cell (a state setter never reruns the cell that calls it).
    def _step(delta):
        def go(_):
            set_phase(PHASES[min(max(PHASES.index(get_phase()) + delta, 0), len(PHASES) - 1)])
            set_jump(lambda n: n + 1)

        return go

    back_btn = mo.ui.button(label="Back", on_click=_step(-1))
    next_btn = mo.ui.button(label="Next", kind="success", on_click=_step(1))
    return back_btn, next_btn


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: initializing (defining the model, choosing the initial experimental design)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(go, make_subplots, np):
    # ── Farplot: a factor-and-response plot (after jensenlab/pyfarplot) ──────
    # Each column is one treatment (a unique combination of factor settings). The response is plotted above, and
    # reading down a column shows the settings that produced it. Repeats of a treatment are stacked in one column.

    def farplot(df, factors, response=None, phase=None, title=""):
        """Plot designs (no response) or results (with a response column). Sorted best-first when there is a response."""
        names = [f[0] for f in factors.factors]
        d = df.reset_index(drop=True)
        key = d[names].astype(str).agg("|".join, axis=1)
        groups = {}
        for i, k in enumerate(key):
            groups.setdefault(k, []).append(i)
        cols = list(groups.values())
        if response is not None:
            cols.sort(key=lambda idx: float(np.mean(d.loc[idx, response])))
        n = len(cols)
        z, text, hover = [], [], []
        for name, levels, kind in factors.factors:
            if kind == "Continuous":
                unit = (d[name].astype(float) - levels[0]) / (levels[1] - levels[0])
            else:
                unit = d[name].map({v: j / (len(levels) - 1) for j, v in enumerate(levels)})
            z.append([float(unit[idx[0]]) for idx in cols])
            vals = [d.loc[idx[0], name] for idx in cols]
            text.append([f"{v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v) for v in vals])
            hover.append(
                [f"{name}: {t}<br>experiment {', '.join(str(int(d.loc[i, 'experiment'])) for i in idx)}" for t, idx in zip(text[-1], cols)]
            )
        rows = 2 if response is not None else 1
        fig = make_subplots(
            rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
            row_heights=[0.4, 0.6] if rows == 2 else [1.0],
        )
        grid_row = rows
        if response is not None:
            col_of = {i: c for c, idx in enumerate(cols) for i in idx}
            phases = d[phase] if phase is not None else ["experiment"] * len(d)
            for ph in dict.fromkeys(phases):
                sel = [i for i in range(len(d)) if phases[i] == ph]
                fig.add_trace(
                    go.Scatter(
                        x=[col_of[i] for i in sel], y=d.loc[sel, response], mode="markers", name=str(ph), marker=dict(size=10),
                        customdata=[int(d.loc[i, "experiment"]) for i in sel],
                        hovertemplate="experiment %{customdata}: %{y}<extra></extra>",
                    ),
                    row=1, col=1,
                )
            if any(len(idx) > 1 for idx in cols):  # a tick marks the mean of repeated treatments
                reps = [(c, float(np.mean(d.loc[idx, response]))) for c, idx in enumerate(cols) if len(idx) > 1]
                fig.add_trace(
                    go.Scatter(
                        x=[c for c, _ in reps], y=[m for _, m in reps], mode="markers", name="mean of repeats",
                        marker=dict(symbol="line-ew", size=18, line=dict(color="black", width=2)),
                        hovertemplate="mean %{y:.1f}<extra></extra>",
                    ),
                    row=1, col=1,
                )
            fig.update_yaxes(title_text="distance from target", row=1, col=1)
        fig.add_trace(
            go.Heatmap(
                z=z, x=list(range(n)), y=names, text=text if n <= 24 else None, texttemplate="%{text}" if n <= 24 else None,
                hovertext=hover, hoverinfo="text", colorscale="Blues", zmin=0, zmax=1.6, showscale=False, xgap=2, ygap=2,
            ),
            row=grid_row, col=1,
        )
        labels = [", ".join(str(int(d.loc[i, "experiment"])) for i in idx) for idx in cols]
        fig.update_yaxes(autorange="reversed", row=grid_row, col=1)
        fig.update_xaxes(tickvals=list(range(n)), ticktext=labels if n <= 24 else None, title_text="experiment (one column per treatment)", row=grid_row, col=1)
        if response is not None:
            fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_layout(
            height=(300 if response is not None else 120) + 38 * len(names), margin=dict(l=10, r=10, t=40 if title else 10, b=10),
            title=title or None, legend=dict(orientation="h", y=1.12),
        )
        return fig

    return (farplot,)


@app.cell
def _(N_INITIAL, choice, factors, farplot, fnames, go, make_designs, min_distance, mo, np, pd, seed, valid):
    designs = chosen = design_tabs = None

    def _plot(name, df):
        n = len(df)
        labels = [str(i + 1) for i in range(n)]
        d = len(fnames)
        if d == 2:
            fig = go.Figure(
                go.Scatter(
                    x=df[fnames[0]], y=df[fnames[1]], mode="markers+text", text=labels, textposition="top center",
                    marker=dict(size=10, color="#2563eb"),
                    hovertemplate="experiment %{text}<br>" + fnames[0] + " %{x}<br>" + fnames[1] + " %{y}<extra></extra>",
                )
            )
            fig.update_layout(xaxis_title=fnames[0], yaxis_title=fnames[1])
        elif d == 3:
            fig = go.Figure(
                go.Scatter3d(
                    x=df[fnames[0]], y=df[fnames[1]], z=df[fnames[2]], mode="markers+text", text=labels,
                    textposition="top center", marker=dict(size=7, color="#2563eb"),
                    hovertemplate="experiment %{text}<br>" + "<br>".join(f"{c} %{{{a}}}" for c, a in zip(fnames, "xyz")) + "<extra></extra>",
                )
            )
            fig.update_layout(scene=dict(xaxis_title=fnames[0], yaxis_title=fnames[1], zaxis_title=fnames[2]))
        else:  # more than three factors: a farplot, one column per experiment
            return mo.ui.plotly(farplot(df.assign(experiment=range(1, n + 1)), factors, title=f"{name} design · minimum distance {min_distance(df, factors):.2f}"))
        fig.update_layout(height=420, margin=dict(l=30, r=30, t=40, b=10), title=f"{name} design · minimum distance {min_distance(df, factors):.2f}")
        return mo.ui.plotly(fig)

    if valid:
        designs = make_designs(seed.value, factors, N_INITIAL)
        design_tabs = mo.ui.tabs({name: _plot(name, df) for name, df in designs.items()})
        _head = pd.DataFrame(
            {"experiment": range(1, N_INITIAL + 1), "phase": "initial design", "policy": f"{choice.value} design"}
        )
        _tail = pd.DataFrame({"distance": float("nan"), "notes": ""}, index=range(N_INITIAL))
        chosen = pd.concat([_head, designs[choice.value].reset_index(drop=True), _tail], axis=1)
    return chosen, design_tabs, designs


@app.cell
def _(chosen, choice, mo, set_lab, set_setup, setup_spec, valid):
    adopt_button = mo.ui.button(
        label=f"Use the {choice.value} design and start the lab notebook",
        kind="success",
        disabled=not valid,
        on_click=lambda _, spec=setup_spec, table=chosen: (set_setup(spec), set_lab(table)),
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
def _(BUDGET, HEAD, TAIL, editor, pd):
    # Turn whatever is in the table into clean numbers, and flag anything invalid.
    if editor is None:
        nb = None
    else:
        _raw = editor.value.reset_index(drop=True)
        # The table widget lets students add blank rows; those are not experiments, so ignore them.
        _first_factor = [c for c in _raw.columns if c not in HEAD + TAIL][0]
        _raw = _raw[_raw["experiment"].notna() & _raw[_first_factor].notna()].reset_index(drop=True)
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
def _(factors, fnames, init_done, nb, score_grid, train_model):
    # Training: fit the Gaussian Process to every experiment with a recorded distance.
    if nb is None or not init_done:
        gp = None
        scores = None
    else:
        # Confirmation runs verify the model, so they are not used to train it.
        _train = nb[nb["ok"] & (nb["phase"] != "confirmation")]
        gp = train_model(_train[fnames], _train["dist"], factors)
        scores = score_grid(gp, float(_train["dist"].min()))
    return gp, scores


# ─────────────────────────────────────────────────────────────────────────────
# Actions: everything that edits the notebook
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(HEAD, TAIL, editor, factors, fnames, native, pd, resolution, set_lab, virtual_catapult):
    def current_table():
        df = editor.value.reset_index(drop=True)
        return df[df["experiment"].notna() & df[fnames[0]].notna()].reset_index(drop=True)

    def record(experiment, value):
        """Write a measured distance into the notebook."""
        df = current_table()
        df.loc[df["experiment"] == experiment, "distance"] = float(value)
        set_lab(df)

    def append_experiments(settings, phase, policy_name, count=1):
        """Add `count` pending rows (blank distance) in a single notebook update."""
        clean = {}
        for name, levels, kind in factors.factors:
            v = native(settings[name])
            if kind == "Continuous":
                v = int(round(v)) if resolution(*levels) == 0 else round(float(v), 2)
            clean[name] = v
        df = current_table()
        first = int(df["experiment"].max()) + 1 if len(df) else 1
        rows = [
            {"experiment": first + k, "phase": phase, "policy": policy_name, **clean, "distance": float("nan"), "notes": ""}
            for k in range(count)
        ]
        set_lab(pd.concat([df, pd.DataFrame(rows)], ignore_index=True))

    def fill_virtual(only=None):
        """Measure pending experiments with the virtual catapult."""
        df = current_table()
        d = pd.to_numeric(df["distance"], errors="coerce")
        for i in df.index[d.isna()]:
            if only is None or df.loc[i, "experiment"] == only:
                df.loc[i, "distance"] = virtual_catapult(df.loc[i, fnames], df.loc[i, "experiment"])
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
def _(confirm_reset, default_factors, io, json, mo, pd, set_lab, set_setup):
    def _on_upload(files):
        if not files:
            return
        text = files[0].contents.decode("utf-8-sig")
        spec = None
        if text.startswith("# catapult-setup:"):  # notebooks saved by this app carry their factors and budget
            first, sep, text = text.partition("\n")
            spec = json.loads(first.split(":", 1)[1])
        df = pd.read_csv(io.StringIO(text))
        if "run" in df and "experiment" not in df:  # notebooks saved by an earlier version
            df = df.rename(columns={"run": "experiment"})
        if spec is None:  # saved before the factors were editable: the original catapult setup
            n0 = int((df["phase"] == "initial design").sum()) if "phase" in df else 6
            n1 = int((df["phase"] == "model-guided").sum()) if "phase" in df else 0
            spec = {"factors": default_factors().factors, "n_initial": n0, "n_guided": max(12 - n0, n1, 1)}
        if any(f[0] not in df for f in spec["factors"]):
            return  # not a notebook for this activity
        df["notes"] = df["notes"].fillna("") if "notes" in df else ""
        df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
        set_setup(spec)
        set_lab(df)

    upload = mo.ui.file(filetypes=[".csv"], kind="button", label="Upload a saved notebook (.csv)", on_change=_on_upload)
    reset_button = mo.ui.button(
        label="Restart",
        kind="danger",
        disabled=not confirm_reset.value,
        on_click=lambda _: (set_lab(None), set_setup(None)),
    )
    return reset_button, upload


@app.cell
def _(
    BUDGET,
    COLUMNS,
    best_obs,
    confirm_reset,
    editor,
    json,
    mo,
    n_core,
    n_done,
    nb,
    reset_button,
    setup_spec,
    upload,
    virtual_all_button,
):
    # The lab notebook panel. The same panel is shown in all three phases.
    if editor is None:
        _body = mo.callout(
            mo.md("The lab notebook is empty. Adopt an initial experimental design in **1. Screening and initializing** to fill it in."),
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
            data=("# catapult-setup: " + json.dumps(setup_spec) + "\n" + nb[COLUMNS].to_csv(index=False)).encode() if nb is not None else b"",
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
                }
            ),
        ]
    )
    return (notebook_panel,)


@app.cell
def _(describe, dist_form, fnames, gp, mo, pending, predict_point, undo_button, virtual_one_button):
    # The box shown for the experiment that is waiting on a measurement (in whichever phase it belongs to).
    if pending is None:
        pending_box = None
    else:
        _settings = pending[fnames].to_dict()
        _expect = ""
        if gp is not None:
            _mu, _sd = predict_point(gp, _settings)
            _expect = f"  \n_The model predicts a distance of about **{_mu:.1f}** (± {_sd:.1f}). How close was it?_"
        pending_box = mo.callout(
            mo.vstack(
                [
                    mo.md(
                        f"### Experiment {int(pending['experiment'])} is waiting for data\n"
                        f"Set the catapult to {describe(_settings)}. Launch it, measure the distance from the target, "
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
def _(go, gp, make_subplots, nb, np, policy, scores):
    # Interactive heat maps for the chosen policy. The first two factors are the axes, a third factor with few
    # levels gets one panel per level, and any other factors are held at the proposed experiment's values.
    def _heatmap_figure():
        key = policy.value
        z_all = scores[key]
        axes, factors, names = gp.axes_, gp.factors_, [f[0] for f in gp.factors_.factors]
        kinds = [f[2] for f in factors.factors]
        pos = np.unravel_index(np.argmin(z_all) if key == "Exploitation" else np.argmax(z_all), z_all.shape)
        label, colorscale = {
            "Exploitation": ("predicted distance (lower is better)", "RdYlGn_r"),
            "Exploration": ("uncertainty (std)", "Purples"),
            "EI": ("expected improvement", "Blues"),
        }[key]
        order = sorted(range(len(axes)), key=lambda j: ["Continuous", "Ordinal", "Categorical"].index(kinds[j]))
        ix, iy, rest = order[0], order[1], order[2:]
        panel = next((j for j in rest if len(axes[j]) <= 4), None)
        held = [j for j in rest if j != panel]
        levels = range(len(axes[panel])) if panel is not None else [None]
        titles = [f"{names[panel]} = {axes[panel][p]}" for p in levels] if panel is not None else [""]
        fig = make_subplots(rows=1, cols=len(levels), subplot_titles=titles, shared_yaxes=True, horizontal_spacing=0.04)
        zmin, zmax = float(z_all.min()), float(z_all.max())
        done = nb[nb["ok"]]
        for c, p in enumerate(levels):
            index = list(pos)
            index[ix] = index[iy] = slice(None)
            if panel is not None:
                index[panel] = p
            sub = z_all[tuple(index)]
            fig.add_trace(
                go.Heatmap(
                    z=sub.T if ix < iy else sub, x=axes[ix], y=axes[iy], zmin=zmin, zmax=zmax, colorscale=colorscale,
                    showscale=(c == len(levels) - 1), colorbar=dict(title=label, len=0.9),
                    hovertemplate=f"{names[ix]} %{{x}}<br>{names[iy]} %{{y}}<br>{label}: %{{z:.2f}}<extra></extra>",
                ),
                row=1,
                col=c + 1,
            )
            obs = done if panel is None else done[done[names[panel]] == axes[panel][p]]
            fig.add_trace(
                go.Scatter(
                    x=obs[names[ix]], y=obs[names[iy]], mode="markers+text", text=obs["experiment"].astype(str),
                    textposition="middle center", marker=dict(size=22, color="white", line=dict(color="black", width=1.5)),
                    textfont=dict(size=11, color="black"), customdata=obs["dist"],
                    hovertemplate="experiment %{text}<br>measured distance %{customdata}<extra></extra>",
                    name="completed experiment (numbered)", showlegend=(c == 0),
                ),
                row=1,
                col=c + 1,
            )
            if panel is None or pos[panel] == p:
                fig.add_trace(
                    go.Scatter(
                        x=[axes[ix][pos[ix]]], y=[axes[iy][pos[iy]]], mode="markers",
                        marker=dict(symbol="diamond", size=16, color="black", line=dict(color="white", width=2)),
                        hovertemplate="proposed experiment<extra></extra>", name="proposed next experiment",
                        showlegend=True, cliponaxis=False,
                    ),
                    row=1,
                    col=c + 1,
                )
            fig.update_xaxes(title_text=names[ix], row=1, col=c + 1)
            if kinds[ix] == "Ordinal":
                fig.update_xaxes(tickvals=axes[ix], row=1, col=c + 1)
        fig.update_yaxes(title_text=names[iy], row=1, col=1)
        if kinds[iy] == "Ordinal":
            fig.update_yaxes(tickvals=axes[iy], row=1, col=1)
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
        note = ", ".join(f"{names[j]} = {axes[j][pos[j]]}" for j in held)
        return fig, note

    if scores is None:
        heat_fig, heat_note = None, ""
    else:
        heat_fig, heat_note = _heatmap_figure()
    return heat_fig, heat_note


@app.cell
def _(factors, fnames, gp, native, plan_next_experiment, policy, predict_point):
    if gp is None:
        suggestion = None
    else:
        _X_new, _obj_val = plan_next_experiment(gp, factors, policy.value)
        _settings = {name: native(_X_new.iloc[0][name]) for name in fnames}
        suggestion = {"settings": _settings, "score": _obj_val}
        suggestion["mu"], suggestion["sd"] = predict_point(gp, _settings)
    return (suggestion,)


@app.cell
def _(BUDGET, POLICY_NAMES, append_experiments, factors, mo, n_core, native, nb, pending, policy, resolution, suggestion):
    # Buttons to add the proposed experiment to the plan (or one the student picks by hand).
    _can_queue = nb is not None and pending is None and n_core < BUDGET and suggestion is not None

    queue_button = mo.ui.button(
        label="Add the proposed experiment to the plan",
        kind="success",
        disabled=not _can_queue,
        on_click=lambda _: append_experiments(suggestion["settings"], "model-guided", POLICY_NAMES[policy.value]),
    )
    _controls = {}
    for _name, _levels, _kind in factors.factors:
        if _kind == "Continuous":
            _whole = resolution(*_levels) == 0
            _mid = (_levels[0] + _levels[1]) / 2
            _controls[_name] = mo.ui.slider(
                _levels[0], _levels[1], step=1 if _whole else 0.01, value=round(_mid) if _whole else _mid,
                label=_name, show_value=True, full_width=True,
            )
        else:
            _controls[_name] = mo.ui.dropdown({str(v): v for v in _levels}, value=str(_levels[0]), label=_name)
    custom_card = mo.ui.dictionary(_controls).form(
        submit_button_label="Add my own experiment to the plan",
        submit_button_disabled=not _can_queue,
        bordered=False,
        on_change=lambda v: append_experiments(dict(v), "model-guided", "manual") if v else None,
    )
    return custom_card, queue_button


@app.cell
def _(fnames, go, nb, np):
    # Progress of the search: processed data for every experiment, with the best distance so far.
    def _progress_figure():
        d = nb[nb["ok"]].sort_values("experiment").copy()
        d["setting"] = [", ".join(f"{c}: {v}" for c, v in zip(fnames, row)) for row in d[fnames].to_numpy()]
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
                    customdata=np.stack([g["setting"], g["policy"]], axis=-1),
                    hovertemplate="experiment %{x}: %{y}<br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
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


@app.cell
def _(factors, farplot, nb):
    # With more than three factors the results are also shown as a farplot (best experiments on the left).
    results_farplot = None
    if nb is not None and nb["ok"].any() and len(factors.factors) > 3:
        results_farplot = farplot(nb[nb["ok"]], factors, response="dist", phase="phase")
    return (results_farplot,)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: confirmation runs (verifying the best experiment)
# ─────────────────────────────────────────────────────────────────────────────


@app.cell
def _(factors, fnames, gp, native, plan_next_experiment):
    # The model's best guess: the setting with the lowest predicted distance.
    if gp is None:
        best_settings = None
    else:
        _X, _ = plan_next_experiment(gp, factors, "Exploitation")
        best_settings = {name: native(_X.iloc[0][name]) for name in fnames}
    return (best_settings,)


@app.cell
def _(N_CONFIRM, append_experiments, best_settings, core_done, mo, nb):
    _has_confirm = nb is not None and bool((nb["phase"] == "confirmation").any())
    confirm_button = mo.ui.button(
        label=f"Add {N_CONFIRM} confirmation runs of the best experiment to the plan",
        kind="success",
        disabled=not (core_done and best_settings is not None and not _has_confirm),
        on_click=lambda _: append_experiments(best_settings, "confirmation", "final best", count=N_CONFIRM),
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
def _(get_jump, mo):
    # After Back / Next, return to the top of the page (not after choosing a phase tab, which keeps your place).
    _n = get_jump()
    mo.Html(
        "<iframe style='display:none' srcdoc=\"&lt;script&gt;setTimeout(function(){try{var a=parent.document.getElementById('App');if(a)a.scrollTo(0,0);parent.scrollTo(0,0)}catch(e){}},250)&lt;/script&gt;\"></iframe>"
        f"<!--{_n}-->"
    ) if _n else None
    return


@app.cell
def _(confirm_reset, json, mo, nb, reset_button, setup_spec, COLUMNS):
    # Always at the top: save your work, or erase it and start over (tick the box first so it cannot happen by accident).
    _download = (
        mo.download(
            data=("# catapult-setup: " + json.dumps(setup_spec) + "\n" + nb[COLUMNS].to_csv(index=False)).encode(),
            filename="catapult_lab_notebook.csv",
            mimetype="text/csv",
            label="Download notebook (.csv)",
        )
        if nb is not None
        else mo.md("<small>The notebook can be downloaded once a design is adopted.</small>")
    )
    mo.hstack([_download, mo.md("&nbsp;"), confirm_reset, reset_button], justify="end", align="center", gap=1)
    return


@app.cell
def _(BUDGET, loop_figure, mo):
    mo.vstack(
        [
            mo.md(
                "# Catapult: Guided Experimentation\n"
                "This activity runs the **Level 2 loop**. A Level 2 agent trains a model on processed data, plans the next "
                "experiment, and hands the experimental design to a Level 1 system. **You are the Level 1 system**: you "
                "schedule, compile and run each experiment on the catapult, process the raw measurement into a distance from "
                "the target, and return that data to the agent. The goal is to find the best catapult settings in only "
                f"**{BUDGET} experiments**. The code for this activity is in the "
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
    mo.md("### Screening and initializing: defining the model") if nav.value == PHASES[0] else None
    return


@app.cell
def _(
    BUDGET,
    FACTORSET_SOURCE,
    N_GUIDED,
    N_INITIAL,
    PHASES,
    VIRTUAL_DEFAULTS,
    errors,
    factor_editor,
    factors,
    factors_code,
    fnames,
    locked,
    mo,
    n_guided,
    n_initial,
    nav,
    pd,
    step_card,
):
    if nav.value == PHASES[0]:
        _known = list(VIRTUAL_DEFAULTS)
        _extra = [n for n in fnames if n not in _known]
        _gone = [n for n in _known if n not in fnames and n != "release_angle"]  # release_angle is optional
        _virtual = (
            mo.callout(
                mo.md(
                    "**Virtual catapult.** It only responds to `projectile`, `draw_angle`, `rubber_bands` and `release_angle`. "
                    + (f"Added factors ({', '.join(_extra)}) have no effect on it. " if _extra else "")
                    + (f"Removed factors are held fixed ({', '.join(f'{n} = {VIRTUAL_DEFAULTS[n]}' for n in _gone)}). " if _gone else "")
                    + "A real catapult responds to every factor you set."
                ),
                kind="neutral",
            )
            if (_extra or _gone)
            else mo.md("")
        )
        if locked:
            _table = pd.DataFrame(
                [
                    {"factor": n, "type": k, "values": f"{lv[0]} to {lv[1]}" if k == "Continuous" else ", ".join(map(str, lv))}
                    for n, lv, k in factors.factors
                ]
            )
            _controls = [
                mo.ui.table(_table, selection=None, pagination=False),
                mo.md(f"**Budget: {BUDGET} experiments** = {N_INITIAL} space-filling + {N_GUIDED} model-guided."),
                mo.callout(
                    mo.md("The factors and the budget are fixed once a design is adopted. To change them, use **Start over** in the lab notebook."),
                    kind="neutral",
                ),
            ]
        else:
            _controls = [
                mo.md(
                    "**Screening: which factors are worth varying?** Each row is a factor. Edit a row, add one with **New row**, "
                    "or delete one. Fewer factors make a smaller space to search; a removed factor is simply held fixed.  \n"
                    "`type` is *Continuous* (give `min` and `max`), *Ordinal* (numeric `levels`, such as `1, 2, 3`) or "
                    "*Categorical* (named `levels`, such as `pingpong, whiffle`).  \n"
                    "To study the **release angle**, add a row: `release_angle`, *Ordinal*, levels `0, 15, 30, 45, 60, 75`."
                ),
                factor_editor,
                mo.callout(mo.md("  \n".join(errors)), kind="danger") if errors else mo.md(""),
                n_initial,
                n_guided,
                mo.md(f"**Total budget: {BUDGET} experiments** = {N_INITIAL} space-filling + {N_GUIDED} model-guided (+ confirmation runs after)."),
                mo.callout(
                    mo.md(
                        f"With {len(fnames)} factors, fewer than {len(fnames) + 1} initial experiments leaves the model little to learn from."
                    ),
                    kind="warn",
                )
                if N_INITIAL < len(fnames) + 1
                else mo.md(""),
            ]
        _out = step_card(
            1,
            "Screen the factors and set the budget",
            [
                mo.md(
                    f"**Problem.** Choose the settings of {', '.join(f'*{n}*' for n in fnames)} that make the ball land as close "
                    f"to the target as possible, using only {BUDGET} experiments.\n\n"
                    f"**Model.** A Gaussian process relates those {len(fnames)} factors to the distance from the target. Before any "
                    "data exist it is uninformative: every setting is equally uncertain. It has to be trained, and training "
                    "needs data."
                ),
                *_controls,
                _virtual,
            ],
            code=f"""
{factors_code(factors)}

n_initial = {N_INITIAL}   # space-filling experiments, before there is a model
n_guided = {N_GUIDED}    # experiments planned by the model
budget = n_initial + n_guided   # {BUDGET}
""",
            functions=(FACTORSET_SOURCE,),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(
    N_INITIAL,
    PHASES,
    create_design,
    design_tabs,
    latin_hypercube,
    make_designs,
    min_distance,
    mo,
    nav,
    resolution,
    seed,
    step_card,
    to_settings,
    valid,
):
    if nav.value == PHASES[0]:
        _out = step_card(
            2,
            "Create and compare initial designs",
            [
                mo.md(
                    f"With no trained model to plan from, the first {N_INITIAL} experiments are chosen to cover the factor space. "
                    "The **minimum distance** of a design is the smallest distance between any two of its experiments "
                    "(in the scaled factor space); a larger minimum distance means fewer near-duplicate experiments. "
                    "Hover over a plot for each experiment's settings."
                ),
                seed,
                design_tabs if valid else mo.callout(mo.md("Fix the factor table in Step 1 to see the designs."), kind="danger"),
            ],
            code=f"""
n = {N_INITIAL}
X_LHS = create_design("LHS", factors, n, seed={seed.value})
X_maximin = create_design("Maximin", factors, n, seed={seed.value})
X_random = create_design("Random", factors, n, seed={seed.value})
""",
            functions=(create_design, make_designs, to_settings, resolution, latin_hypercube, min_distance),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(N_INITIAL, PHASES, adopt_button, chosen, choice, mo, nav, step_card, valid):
    if nav.value == PHASES[0]:
        _var = {"LHS": "X_LHS", "Maximin": "X_maximin", "Random": "X_random"}[choice.value]
        _out = step_card(
            3,
            "Choose a design",
            [
                choice,
                mo.md(f"**The {N_INITIAL} experiments of the {choice.value} design**"),
                mo.ui.table(chosen, selection=None, pagination=False) if valid else mo.md("_Fix the factor table in Step 1 first._"),
                adopt_button,
                mo.callout(
                    mo.md(
                        "Adopting a design **replaces** the lab notebook and fixes the factors and budget, so do this once. "
                        "Then run the experiments as the Level 1 system and record the data in Step 4."
                    ),
                    kind="warn",
                ),
            ],
            code=f"X = {_var}   # the design you chose\nX",
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(N_INITIAL, PHASES, mo, nav, nb, pending, pending_box, step_card):
    if nav.value == PHASES[0]:
        _ys = []
        if nb is not None:
            _d = nb[nb["phase"] == "initial design"]
            _ys = [float(v) for v in _d.loc[_d["ok"], "dist"]]
        _box = pending_box if (pending is not None and pending["phase"] == "initial design") else mo.callout(
            mo.md(
                "Adopt a design in Step 3 first."
                if nb is None
                else f"All {N_INITIAL} initial experiments are recorded. Every distance is in the **lab notebook** below, where you can edit it."
            ),
            kind="neutral",
        )
        _out = step_card(
            4,
            "Run the experiments and record the distances",
            [_box],
            code=f"""
# one distance from the target for each experiment of X, in order (from your lab notebook)
y = {_ys}   # {len(_ys)} of {N_INITIAL} recorded
""",
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(N_INITIAL, PHASES, build_grid, encode, factors, fit_gp, fnames, init_done, mo, nav, nb, step_card, train_model):
    if nav.value == PHASES[0]:
        if nb is None or not init_done:
            _out = step_card(
                5,
                "Train the model",
                [mo.callout(mo.md(f"This step unlocks when all {N_INITIAL} initial distances are recorded."), kind="neutral")],
            )
        else:
            _d = nb[nb["phase"] == "initial design"]
            _cols = "\n".join(f"    {n!r}: {[v.item() if hasattr(v, 'item') else v for v in _d[n]]}," for n in fnames)
            _out = step_card(
                5,
                "Train the model",
                [mo.md(f"All {N_INITIAL} distances are recorded, so the Level 2 agent can **train** the Gaussian Process on them.")],
                code=f"""
X = pd.DataFrame({{
{_cols}
}})
y = {[float(v) for v in _d["dist"]]}

gp = train_model(X, y, factors)
""",
                functions=(train_model, fit_gp, build_grid, encode),
            )
    else:
        _out = None
    _out
    return


# ── Phase 2: model-guided runs ──────────────────────────────────────────────


@app.cell
def _(N_INITIAL, PHASES, init_done, mo, nav, nb):
    if nav.value == PHASES[1]:
        _out = mo.vstack(
            [
                mo.md(
                    r"""
                    ### Model-guided runs: training, planning, experimental design

                    The Level 2 agent **trains** the model on all the processed data in the lab notebook, then **plans**: a policy
                    scores every possible experiment and the highest-scoring one becomes the next entry in the experimental design.
                    You execute it as the Level 1 system and return the data, and the loop repeats until the budget is spent.
                    """
                ),
                mo.md("")
                if (nb is not None and init_done)
                else mo.callout(
                    mo.md(f"The model can be trained once all {N_INITIAL} initial experiments have recorded distances (see **{PHASES[0]}**)."),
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
def _(PHASES, encode, heat_fig, heat_note, init_done, mo, nav, nb, policy, score_grid, step_card):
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
                mo.md(f"_Factors not shown on the axes are held at the proposal's values: {heat_note}._") if heat_note else mo.md(""),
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
    N_INITIAL,
    PHASES,
    custom_card,
    describe,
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
            _body = [mo.callout(mo.md(f"**The budget of {BUDGET} experiments is spent.** Continue with **{PHASES[2]}**."), kind="success")]
        else:
            _body = [
                mo.md(
                    f"**Proposed experiment {n_core + 1}:** {describe(suggestion['settings'])}. The model predicts a distance of "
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
# Iteration {max(n_core - N_INITIAL, 0) + 1}
policy = "{policy.value}"   # "Exploitation", "Exploration" or "EI"
X_new, obj_val = plan_next_experiment(gp, factors, policy)
X_new     # -> {describe(suggestion["settings"], bold=False)}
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
def _(PHASES, init_done, mo, nav, nb, progress_plot, results_farplot):
    if nav.value == PHASES[1] and nb is not None and init_done and progress_plot is not None:
        _out = mo.vstack(
            [mo.md("#### Progress\nLower is better. The dotted line is the best distance found so far."), mo.ui.plotly(progress_plot)]
            + (
                [mo.md("#### Results by factor settings (farplot)\nEach column is one treatment, best on the left. Read down a column for its settings."), mo.ui.plotly(results_farplot)]
                if results_farplot is not None
                else []
            )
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
def _(BUDGET, PHASES, best_settings, core_done, describe, n_core, nav, nb, plan_next_experiment, mo, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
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
                    + f"{describe(best_settings)}. "
                    + ("" if core_done else f"_(Tentative: {BUDGET - n_core} experiment(s) are still left in the budget.)_")
                )
            ],
            code=f"""
policy = "Exploitation"
X_best, obj_val = plan_next_experiment(gp, factors, policy)
X_best   # -> {describe(best_settings, bold=False)}
""",
            functions=(plan_next_experiment,),
        )
    else:
        _out = None
    _out
    return


@app.cell
def _(BUDGET, N_CONFIRM, PHASES, best_settings, confirm_button, core_done, mo, nav, nb, pending, pending_box, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
        _y = [float(v) for v in nb.loc[(nb["phase"] == "confirmation") & nb["ok"], "dist"]]
        if not core_done:
            _body = [mo.callout(mo.md(f"Confirmation runs unlock when all {BUDGET} experiments of the first two phases have recorded distances."), kind="neutral")]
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
def _(COLUMNS, N_CONFIRM, PHASES, best_settings, describe, gp, mo, nav, nb, np, predict_point, step_card):
    if nav.value == PHASES[2] and nb is not None and best_settings is not None:
        _conf = nb[(nb["phase"] == "confirmation") & nb["ok"]]
        _y = [float(v) for v in _conf["dist"]]
        _body = [mo.callout(mo.md("Record the confirmation runs in Step 2 first."), kind="neutral")]
        if len(_conf):
            _m = float(_conf["dist"].mean())
            _s = float(_conf["dist"].std(ddof=1)) if len(_conf) > 1 else float("nan")
            _mu, _sd = predict_point(gp, best_settings)
            _verdict = (
                "within the model's uncertainty, so the model is verified"
                if abs(_m - _mu) <= 2 * max(_sd, 1e-9) + (_s if _s == _s else 0)
                else "outside the model's uncertainty, so the model has not been verified"
            )
            _report = (
                "# Catapult activity report\n\n"
                f"Final best experiment: {describe(best_settings, bold=False)}.\n\n"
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
def _(PHASES, mo, nav, nb, progress_plot, results_farplot):
    if nav.value == PHASES[2] and nb is not None and progress_plot is not None:
        _out = mo.vstack(
            [mo.md("#### Progress\nLower is better."), mo.ui.plotly(progress_plot)]
            + (
                [mo.md("#### Results by factor settings (farplot)\nEach column is one treatment, best on the left; repeats are stacked, with a tick at their mean."), mo.ui.plotly(results_farplot)]
                if results_farplot is not None
                else []
            )
        )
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
def _(BUDGET, N_INITIAL, PHASES, back_btn, core_done, init_done, mo, nav, next_btn):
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
                        f"Record all {N_INITIAL} initial distances to continue."
                        if _i == 0
                        else f"Spend the {BUDGET}-experiment budget and record every distance to continue."
                    )
                )
            )
    mo.vstack([mo.md("---"), mo.hstack(_items, justify="start", align="center", gap=2)])
    return


if __name__ == "__main__":
    app.run()
