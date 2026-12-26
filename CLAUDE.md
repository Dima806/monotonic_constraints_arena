# Project: monotonic_constraints_arena

## Identity
Educational "101" portfolio project. An ARENA built on a PLANTED-MONOTONE truth.
6 notebooks (01-06) + 1 Streamlit app + a `src/` library, all on 2-CPU / 8 GB, CPU only, keyless.

Hook: "Monotonic Constraints 101: your model learned that paying more makes you less risky."

Build-up (each notebook serves the next):
the relationship everyone knows -> THE WIGGLE in the sparse region (showpiece) -> the one-line fix ->
what it costs and where it helps -> regulated + extrapolation -> what to actually do.

## Thesis (every notebook, test, figure, and app tab must serve this)
An unconstrained GBM, judged by ACCURACY, looks fine but learns a NON-MONOTONE, locally REVERSED
response in sparse/noisy regions (e.g. "more income -> more risk" over some income band), not because
that is true but because it is fitting noise where the data is thin. A MONOTONIC CONSTRAINT (one line in
XGBoost / LightGBM / CatBoost) removes the reversals, keeps the direction the world actually imposes,
costs ~0 accuracy on genuinely monotone data, and HELPS in the sparse/extrapolation regions.
The planted truth is what every claim is measured against. If a claim cannot be measured against the
planted truth, it is not a claim this project makes.

## Environment & stack
- Python 3.11+. Package manager: `uv` ONLY (no pip, no poetry, no conda in any instruction, Makefile, or doc).
- Runtime budget: 2 CPU cores, 8 GB RAM, NO GPU. Every notebook runs in < 4 minutes. Fits/arena run in seconds.
- Core: numpy, scipy, pandas, scikit-learn, xgboost, lightgbm, catboost, matplotlib, plotly, streamlit,
  pydantic, pydantic-settings, pyyaml. Optional: shap (extra `shap`). Dev extra: pytest, ruff, ty, vulture,
  jupyter, ipykernel, nbconvert, nbclient.
- Data: synthetic-primary (planted-monotone truth); ONE optional keyless open dataset (e.g. a public housing
  table, price increasing in living area). No scraping, no API keys, no registration, nothing that phones home.

## Commands (prefer these over ad-hoc calls)
- `make setup`      First-time setup: install uv if missing, `uv sync --all-extras`, register the ipykernel.
- `make sync`       `uv sync --all-extras`.
- `make lint`       format + check + typecheck (ruff format, ruff check --fix, ty).
- `make guardrails`  deadcode + conventions (the mechanical gate).
- `make test`       pytest (the behaviour-vs-planted-truth suite).
- `make arena`      Fit constrained + unconstrained across the three libraries and run the comparison.
- `make notebooks`  Execute 01-06 headless (nbconvert, 240 s timeout each).
- `make run`        Streamlit app on :8501.   `make lab` JupyterLab on :8888.
- `make ci`         sync + lint + guardrails + test (what CI runs).   `make dev` fast loop (lint + test).
Run any one-off through uv: `uv run python -m src.evaluation.comparison`, `uv run pytest tests/test_x.py`.

## Structure (what each module owns; keep responsibilities here)
- `config/settings.yaml` monotone features + per-feature direction, noise level, sparsity regions, seeds.
- `src/config.py` pydantic-settings model that loads `config/settings.yaml`. All knobs live here, not inline.
- `src/data/generate.py` the PLANTED-monotone generator: target monotone in chosen features BY CONSTRUCTION
  (direction set per feature), tunable noise, deliberately SPARSE/thin input regions, plus non-monotone
  controls. Emits regression AND classification targets. Seeded and reproducible.
- `src/models/unconstrained.py` ordinary GBM (xgboost / lightgbm / catboost), no constraints.
- `src/models/constrained.py` the SAME model + monotone constraints on the known-monotone features only.
- `src/models/interactions.py` optional interaction constraints (XGBoost / LightGBM support; CatBoost does not).
- `src/diagnostics/monotonicity.py` dense-grid violation check: IS THE FIT MONOTONE? Returns the reversed
  fraction of the range. This is the project's load-bearing measurement.
- `src/diagnostics/pdp_ice.py` partial-dependence + individual-conditional-expectation curves: SEE the shape.
- `src/diagnostics/regions.py` error broken out by data density (sparse vs dense vs extrapolation edges).
- `src/evaluation/tradeoff.py` accuracy cost vs monotonicity gain, always vs the planted truth.
- `src/evaluation/comparison.py` the arena harness (the thing `make arena` runs). Prints/saves the table.
- `src/visualisation.py` shared plotting + persistence: `save_fig` (PNG) and `save_json`. Output paths resolve
  from the project root, so notebooks (whose kernel cwd is `notebooks/`) still write to the repo-root `outputs/`.
- `app/streamlit_app.py` shape viewer, sparsity dial, cost meter, library compare.
- `tools/check_conventions.py` house + project convention checks. `tools/vulture_whitelist.py` hand-checked.
- `outputs/figures/` holds the committed PNG figures; `outputs/data/` the JSON. These are tracked, not
  gitignored. KEEP the total figures <= 19 (currently 14: 13 notebook figures + the arena figure).

## Key concepts (the lessons the code must demonstrate, not assert)
- Monotone relationships are domain CONSTRAINTS, not hypotheses to discover. A violation is wrong regardless
  of the accuracy number. Accuracy is explicitly NOT the question in notebooks 01-03.
- Unconstrained GBMs REVERSE direction in sparse/noisy regions because a few noisy points pull a split and
  nothing stops it. Reversals hide in low-density regions, so they are invisible on aggregate error.
- LOOK AT THE SHAPE (dense-grid check, PDP, ICE), not just the error. Teach the reader to look at the shape.
- The fix is ONE argument. Sign convention: +1 non-decreasing, -1 non-increasing, 0 unconstrained, aligned to
  the TARGET's direction (for a default/risk target, income is -1; for a safety/non-default target, +1).
  - XGBoost: `monotone_constraints` (dict or tuple); `interaction_constraints`.
  - LightGBM: `monotone_constraints` (list), `monotone_constraints_method`; `interaction_constraints`.
  - CatBoost: `monotone_constraints` (list/dict/string). No interaction-constraint equivalent.
  - scikit-learn HistGradientBoosting uses `monotonic_cst` (same idea); the factory wires the three libs above.
- Cost: ~0 accuracy on genuinely monotone data (the constraint only forbids reversals the data did not truly
  support). It HELPS in sparse/extrapolation regions, measured as RESPONSE-CURVE error vs the planted truth
  (not point-RMSE, which the other features dominate); the gain grows as the data thins. CatBoost is the honest
  exception: it reverses less and can show a small negative shape-gain, so the behaviour tests use xgboost.
- Counter-case (first-class result): constraining a GENUINELY NON-monotone feature DOES cost accuracy.
  Lesson: constrain what you KNOW, not everything. A measurable cost is a signal the prior was wrong.
- Regulated settings (credit, insurance, pricing, risk): monotonicity is REQUIRED. An adverse-action
  explanation that says "higher income raised your risk" is not odd, it is non-compliant.
- Monotonicity is necessary, not sufficient, for fairness/compliance. Do not overclaim it as a guarantee.

## House conventions (NON-NEGOTIABLE; `make conventions` enforces them, zero findings)
- NO EM DASHES anywhere (code, comments, markdown, notebooks, docstrings, this file). Use "-", ":", "(...)",
  or rewrite. En dashes too: plain hyphen-minus only.
- uv ONLY. No `pip install`, `poetry`, `conda`, or `python -m venv` in any file, cell, or instruction.
- Notebooks are exactly 01-06 with the PRD names. No stray/renumbered notebooks.
- MONOTONICITY-CHECKED: the constrained model's monotonicity is VERIFIED on a dense grid in a test, never
  merely read off the config flag. `check_conventions.py` enforces that this verification exists.
- Keyless/offline/CPU: no network calls in library code, no GPU params, no secrets.

## Coding conventions
- All tunables (features, directions, noise, sparsity, seeds) come from `config/settings.yaml` via
  `src/config.py` (pydantic-settings). Never hard-code a knob inside a model, diagnostic, or notebook.
- SEED everything. Data generation, splits, and fits are reproducible so every asserted result is stable.
- `src` is a plain package run from the repo root (`python -m src...`); the project is NOT pip-installed
  (`[tool.uv] package = false`). Import as `from src.data.generate import ...`.
- Style: ruff (line-length 99, E/F/W/I/UP/N/B/A/SIM/PTH, E501 ignored). Prefer `pathlib` over `os.path`.
  Type-annotate public functions; `make typecheck` (ty) must pass on `src/`.
- Figures: `viz.save_fig(fig, name)` -> `outputs/figures/<name>.png`; numbers via `viz.save_json` -> `outputs/data/`.
  Deterministic filenames, titled against the planted truth. Keep the total figure count <= 19.
- Keep notebooks thin: they call `src/`, they do not reimplement it. Logic lives in `src/`, prose in notebooks.

## Diagnostics contract (get these right; everything downstream depends on them)
- Dense-grid monotonicity check: sweep one feature across a dense grid, hold/average the others (PDP-style),
  predict, and measure adjacent steps. "Monotone" = no step moves against the declared direction beyond a
  small numeric tolerance. The check REPORTS the reversed fraction of the range (0 for a clean constrained fit).
- PDP/ICE reveal the same wiggle per-sample and on average; they are the visual half of the grid check.
- Region error splits held-out error by data density so sparse/extrapolation gains show where they occur
  instead of being averaged away.

## Testing & acceptance
Tests verify REQUIRED BEHAVIOUR against the planted truth, not that a function was called a certain way:
- `test_generate.py`            the planted response is monotone in the chosen features by construction.
- `test_unconstrained_violates.py` the unconstrained fit reverses direction somewhere (asserted).
- `test_constrained_monotone.py`   the constrained fit is monotone on a DENSE GRID (asserted, not from the flag).
- `test_accuracy_cost.py`          the held-out accuracy cost of the constraint is small on monotone data.
- `test_sparse_region_help.py`     constraints reduce RESPONSE-CURVE error vs truth in sparse/extrapolation
                                   (on xgboost; catboost can be negative). `pytest` needs `pythonpath=["."]`.
WITHHOLD rule: if monotonicity cannot be verified on the dense grid, the constrained-model claim FAILS rather
than passes. An unverified monotonicity claim is never acceptable. Keep tests fast (seconds, small data).

## Guardrails (mechanical, not prose)
- `make lint` = ruff format + ruff check --fix + ty.
- `make deadcode` = vulture (min-confidence 60). BLOCKING in CI (exits non-zero on any finding) and it flags
  unused ARGS at 100%: prefix intentionally-unused args with `_`. Public API used only by notebooks/tests (not
  scanned) and framework attrs (pydantic `model_config`) go in `tools/vulture_whitelist.py`, hand-checked.
- `make conventions` = `tools/check_conventions.py` (no em dashes, uv-only, notebooks 01-06, monotonicity-checked).
- `make guardrails` = deadcode + conventions. `make ci` = sync + lint + guardrails + test. All must be green.

## Notebooks (01-06, each < 4 min, thin wrappers over `src/`)
01 The Relationship Everyone Knows  plant a monotone response, state the direction, fit a model that scores well.
02 The Wiggle in the Sparse Region  (SHOWPIECE) dense-grid + PDP/ICE reveal the reversal; quantify reversed range.
03 The One-Line Fix                 set the constraint, retrain, reversals gone; same one-liner in all 3 libraries.
04 What It Costs and Where It Helps  measure ~0 cost, split error by density, add the non-monotone counter-case.
05 Regulated and Extrapolation      adverse-action problem + extrapolation edges; monotonicity as a requirement.
06 What to Actually Do              the honest framework; ship generator/models/diagnostics; cross-link siblings.
`make notebooks` executes 01-06 in place (`--inplace`, embeds outputs) and writes PNG+JSON to `outputs/`.

## Streamlit app (app/streamlit_app.py)
Shape viewer (unconstrained vs constrained vs planted truth), sparsity dial (watch the wiggle grow),
cost meter (held-out accuracy overall and in the sparse region), library compare (XGB / LGBM / CatBoost).

## Success criteria (thresholds `make ci` and the notebooks must hold)
Planted truth monotone; unconstrained reverses; constrained monotone on dense grid; small accuracy cost;
sparse-region gain; counter-case costs accuracy; one-liner works in all three libraries; PDP/ICE show the
reversal and repair; `make lint`, `make guardrails`, `make test` all green; open-source, CPU, keyless, < 4 min/nb.

## Cross-links (sibling Dima806 projects; full list with blurbs in README)
boosting_arena (the three libraries on accuracy/speed; this owns the constraint they share),
causal_inference_101 (encoding direction the data will not give), prediction_intervals_arena (trust beyond the
average), feature_engineering_arena (sparse regions produce spurious shapes), calibration_arena (the next step
once the score is monotone), explainability_arena (the attribution side of looking at the shape).

## Token rules
Caveman mode: ON. Code-first, terse, high-signal. Logic in `src/`, not prose. `/compact` at notebook boundaries.
