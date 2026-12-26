# monotonic_constraints_arena

**Monotonic Constraints 101: your model learned that paying more makes you less risky.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![CPU only](https://img.shields.io/badge/hardware-2--CPU%20%2F%208%20GB-lightgrey)
![uv](https://img.shields.io/badge/packaging-uv-purple)

A hands-on arena that plants a response you *know* is monotone (more income lowers default
risk, more tenure lowers churn, a higher dose raises the effect), then measures, against that
planted truth, what an ordinary gradient-boosted model actually learns. The answer is
uncomfortable: judged by accuracy the model looks fine, but its response shape reverses a
known-monotone relationship across whole stretches of the input, because it is fitting noise
where the data is thin. A monotonic constraint, one argument in XGBoost, LightGBM and CatBoost,
removes the reversals, costs almost nothing in accuracy, and generalizes better exactly where
the free model embarrassed you.

Everything runs on two CPU cores with free, open-source tools. No GPU, no API keys, no scraping.

---

## The one-paragraph version

Train a model on data that is monotone by construction. Its held-out accuracy is fine. Then
look at the *shape* instead of the score:

![The wiggle in the sparse region](outputs/figures/fig03_pdp_ice_reversal.png)

Over the thin band (amber) and past the edge of the data (grey), the free model turns the
relationship the wrong way: it has concluded that over some income range, earning more makes
you riskier. Set one argument and retrain:

![The one-line fix](outputs/figures/fig06_shape_fixed.png)

The reversals are gone, the response points the way the world works across the whole range, and
the accuracy barely moves. Where the data was thinnest, the constrained model is actually
*closer* to the truth.

---

## What the arena measures

Run `make arena` (planted-monotone regression, seed fixed):

| library  | RMSE free | RMSE constrained | accuracy cost | range reversed (free) | reversed (constrained) |
|----------|-----------|------------------|---------------|-----------------------|------------------------|
| xgboost  | 1.570     | 1.571            | +0.07%        | 0.32                  | 0.00                   |
| lightgbm | 1.578     | 1.561            | -1.07%        | 0.35                  | 0.00                   |
| catboost | 1.549     | 1.549            | -0.01%        | 0.10                  | 0.00                   |

Three results, each asserted in a test against the planted truth:

1. **The cost is almost nothing.** On genuinely monotone data the constraint only forbids
   reversals the data never truly supported.
2. **The gain grows where the data is thin.** Measured as response-curve error against the
   planted truth, the constraint helps most in the sparse band and at the extrapolation edges.
3. **A wrong constraint is not free.** Constraining a genuinely non-monotone feature
   (`utilization`, a U-shape) costs about 6% RMSE. The lesson is to constrain what you know,
   not everything; a measurable cost is itself a signal that the prior was wrong.

![Where the constraint helps](outputs/figures/fig09_region_gain.png)
![The same one-liner, three libraries](outputs/figures/fig07_library_oneliner.png)

CatBoost is a deliberate, honest exception: it regularizes harder, reverses less to begin with,
and so has less shape to gain back. The arena shows it rather than hiding it.

---

## Quickstart

```bash
make setup      # install uv if needed, uv sync --all-extras, register the kernel
make arena      # fit constrained and unconstrained across the three libraries
make notebooks  # execute notebooks 01-06 (each runs in under 4 minutes)
make run        # launch the Streamlit app
make ci         # sync + lint + guardrails + tests (what CI runs)
```

Run `make help` for every target. The project uses `uv` only (no pip, no conda).

---

## The notebooks

| # | Notebook | What it shows |
|---|----------|---------------|
| 01 | The relationship everyone knows | Plant a monotone target, fit a model that scores well. |
| 02 | The wiggle in the sparse region | The showpiece: PDP and ICE reveal the reversal, quantified against the truth. |
| 03 | The one-line fix | Set the constraint, verify monotonicity on a dense grid, in all three libraries. |
| 04 | What it costs and where it helps | Near-zero cost, gain by region, and the non-monotone counter-case. |
| 05 | Regulated and extrapolation | The adverse-action contradiction and the extrapolation edges. |
| 06 | What to actually do | The honest framework, plus the arena in one view. |

The regulated case in one figure, a single customer whose free-model risk rises with income:

![Adverse action](outputs/figures/fig12_adverse_action.png)

---

## How it works

The library lives in `src/` and is called from thin notebooks:

- `src/data/generate.py` plants a target that is an additive sum of per-feature contributions,
  so it is monotone in each chosen feature by construction, with tunable noise, a deliberately
  thinned band, and non-monotone controls.
- `src/models/` builds the same gradient-boosted model unconstrained, constrained, or with
  interaction constraints, differing by one argument.
- `src/diagnostics/` holds the dense-grid monotonicity check (the fitted response, not the
  flag), the PDP and ICE curves, and error by data density.
- `src/evaluation/` fits both ways, measures the tradeoff against the planted truth, and runs
  the arena across libraries.
- `config/settings.yaml` is the single source of truth for every knob.

All figures are written to `outputs/figures/` as PNG and all numbers to `outputs/data/` as JSON.

## Project rules

- Monotonicity is **verified on a dense grid in a test**, never read off the config flag. An
  unverified monotonicity claim fails rather than passes.
- `make guardrails` runs a dead-code inventory (vulture) and `tools/check_conventions.py`
  (no em dashes, uv-only, notebooks 01-06, monotonicity-checked). `make ci` must be green.

---

## Related projects

Part of a set of hands-on data-science arenas and 101s. The most relevant here:

- [boosting_arena](https://github.com/Dima806/boosting_arena) - XGBoost, LightGBM and CatBoost head to head across planted data regimes. This arena owns the monotone-constraint feature all three share.
- [causal_inference_101](https://github.com/Dima806/causal_inference_101) - why the most accurate model still cannot answer "what happens if we change this." A monotone prior is domain knowledge the data alone will not give you.
- [feature_engineering_arena](https://github.com/Dima806/feature_engineering_arena) - feature transforms on data where the signal is planted in a form the raw feature hides, and where sparse regions produce spurious shapes.
- [prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena) - five ways to put an honest uncertainty range on a prediction, judged by whether the 90% interval really covers 90%. Trust is more than average error.
- [calibration_arena](https://github.com/Dima806/calibration_arena) - probability-calibration methods compared; the natural next step once the score is monotone.
- [explainability_arena](https://github.com/Dima806/explainability_arena) - SHAP, LIME and permutation importance where the ground-truth importances are known; the attribution side of looking at the shape.

More at [github.com/Dima806](https://github.com/Dima806).

---

## License

[Apache-2.0](LICENSE).
