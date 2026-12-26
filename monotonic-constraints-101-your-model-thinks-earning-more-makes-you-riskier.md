# Monotonic Constraints 101: When Earning More Raises Risk

I planted a rule: risk only falls as income rises. An accurate model reversed it across a third of the range. One setting put the direction back.

You have shipped a model like this. Gradient-boosted trees on tabular data (many small decision trees, each a chain of yes/no splits, each tree correcting the one before). A held-out score, measured on rows kept aside for testing, that nobody argued with. And somewhere inside, a band of incomes where the model predicts that earning more makes a customer riskier. It will score new customers that way, and if someone asks why a loan was refused, it will put the reason in writing.

Disclosure: I used AI assistance to draft and edit this piece; the code, synthetic data and figures are my own work.

A monotone relationship moves one way only: more income should never raise default risk (the chance a borrower fails to repay); in medicine, a higher drug dose should never lower its response. You do not learn these directions from the data; they are fixed before you collect a row. A free model, one left to find its own shape, does not know them, so where the training rows are thin or noisy it bends the curve the wrong way.

**An accurate model can reverse a direction you already know, and it hides the reversal in the regions where the data is thinnest.**

I built this from scratch. The table has five columns: income, tenure (time as a customer), dose (the rising, plus-one example), utilization (share of a credit line in use), and pure noise. The target (the value the model predicts, here risk) falls as income rises by construction; I added noise and thinned one income band, as real tables often are. Because I set the truth, I can measure every reversal and repair against it, and every number comes from a seeded notebook and the repo's tests.

![fig01_planted_relationship.png](outputs/figures/fig01_planted_relationship.png)

The dashed line is the rule I planted: risk falls as income rises, no exceptions. The grey cloud is what the model sees, that line plus noise, with a visible gap between incomes of 6 and 8.5 where I left the band thin. An ordinary model fits this about as well as the noise allows. On the held-out rows its typical error (RMSE) is 1.57, and it explains 43 percent of the variation (an R-squared of 0.43), held down by the noise I planted. The usual diagnostic plots look unremarkable. A good score does not mean the shape is right.

## The shape the score hides

Now read the shape. Take one row, slide income across its range while holding that customer's other columns at their real values, and the trace is an ICE curve. Average the ICE curves over the data and you get the partial dependence curve (PDP): the model's response to income after averaging over the other features.

![fig03_pdp_ice_reversal.png](outputs/figures/fig03_pdp_ice_reversal.png)

The planted truth only falls. The free model's average curve climbs back up through the thin band (amber) and turns the wrong way again at the edge of the data, then holds that wrong level flat beyond it (grey). About a third of the income range runs backwards, and every ICE curve, one per customer, reverses somewhere. A few noisy points in the thin band tipped one of the tree's income splits the wrong way, and nothing pulled it back.

## Every library does this

The three boosting libraries that win most tabular problems all do it. I fit the same data with XGBoost, LightGBM and CatBoost and measured how much of the income range each reverses.

![fig04_reversed_fraction.png](outputs/figures/fig04_reversed_fraction.png)

XGBoost reverses about 32 percent of the averaged curve, LightGBM about 35, CatBoost about 10. Yet every customer's own curve reverses somewhere, in all three; averaging just cancels most of them. CatBoost reins itself in more, chasing the noise less.

## The damage sits where the data is thin

The reversal is not spread evenly. Tenure is monotone the same way income is, but I sampled it densely across its whole range, with no gap.

![fig05_dense_feature_ok.png](outputs/figures/fig05_dense_feature_ok.png)

The tenure curve hugs the planted line, with the small stair-steps every tree model shows but no sustained turn against the truth, because enough rows always pinned the shape down. Same model, same run: the only difference is that tenure had rows everywhere and income did not. **The free model's aggregate error looks fine; the reversal sits where the data is thin or past the training edge, the places a wrong call is hardest to catch.**

## The one-line fix, and what it costs

Every major boosting library accepts a monotone constraint: one sign per feature, plus one for non-decreasing, minus one for non-increasing, zero to leave it free. It then rejects any split that would break the direction. For the columns income, tenure, dose, utilization, noise, the signs are minus one, minus one, plus one, zero, zero. The exact type differs by library, but you pass the same signs.

```python
# xgboost
XGBRegressor(monotone_constraints=(-1, -1, 1, 0, 0))
# lightgbm
LGBMRegressor(monotone_constraints=[-1, -1, 1, 0, 0])
# catboost
CatBoostRegressor(monotone_constraints=[-1, -1, 1, 0, 0])
```

![fig06_shape_fixed.png](outputs/figures/fig06_shape_fixed.png)

In blue, the constrained curve falls cleanly through the thin band and across the data, with no reversal. Past the training range it flattens, as any tree model does. I did not take the library at its word. On a dense grid of closely spaced incomes, not one step in any of the three goes the wrong way: zero percent of the range reversed. **Monotonicity is a property of the fitted curve: sweep the curve and count the wrong steps, because passing the setting does not prove the model obeyed it.**

![fig07_library_oneliner.png](outputs/figures/fig07_library_oneliner.png)

And it barely touches accuracy. Free and constrained held-out error sit on top of each other in every library, while the reversed fraction drops to zero, from about a third in XGBoost and LightGBM and a tenth in CatBoost. Held-out error comes out a hair worse in XGBoost, flat in CatBoost, a percent better in LightGBM; gaps under a percent from one seeded run are not worth reading as real. A true constraint costs about nothing, and by blocking noise-fitting reversals it can even help.

## Where it pays off

The constraint also helps. Measure the fitted shape against the planted truth region by region, as curve distance rather than the point RMSE above.

![fig09_region_gain.png](outputs/figures/fig09_region_gain.png)

The reversal sits in the thin band and past the edge, but the fix recovers error across the whole range: the constraint also cleans up the free curve's smaller wiggles where data is plentiful. The gain is largest past the data's edge (about 0.10), where the free model points the wrong way, farthest from the truth. In range it is a little larger across the well-sampled incomes (about 0.07) than in the thin band (about 0.02), where too few rows remain to pin the level. CatBoost reverses so little there is almost no shape to recover, so its constrained fit can sit a hair worse in the band.

## Beyond the edge of the data

At the edges, the highest incomes and the longest tenures, the free model has no data and just holds its last value, and those cases can matter more than their number suggests.

![fig11_extrapolation.png](outputs/figures/fig11_extrapolation.png)

A tree ensemble cannot extend a trend past its last training value; both curves go flat outside the dotted lines. The free model froze the upward turn it made near the edge and holds there, too high; the constrained model held its fall and sits lower, closer to the truth. The gap stays wide across the out-of-range region, so any case past the training data inherits that frozen, too-high value.

## The explanation a regulator reads

In credit, insurance and pricing, the teams that review models expect a defensible, one-directional link between income and the risk the model assigns. Here is the single customer whose free curve reverses most.

![fig12_adverse_action.png](outputs/figures/fig12_adverse_action.png)

In orange, the free model raises this customer's predicted risk as income climbs through the top of the range, the opposite of the truth. In blue, the constrained model never does. An adverse-action notice, the letter a lender must send when it denies an application, must name a reason; if that reason turns on income, only the constrained curve survives review. Monotonicity is necessary here but not sufficient: it removes an indefensible reason, yet a monotone model can still be biased or poorly calibrated (its scores not matching real outcomes).

## Constrain what you know, not everything

A constraint is a claim about direction. If the claim is false, you pay for it. Not every feature is monotone: utilization here is U-shaped, very low and very high are both risky, and forcing it one way cannot fit that.

![fig10_counter_case.png](outputs/figures/fig10_counter_case.png)

Constraining the one genuinely non-monotone feature raises RMSE by about 6 percent. **If a constraint raises your error, the direction you assumed was probably not there.** So constrain only the directions you actually know, and read a measurable cost as a useful warning.

## What I would take away

- Accuracy cannot see a reversed relationship. Reversals sit in low-density regions that barely move the aggregate error, so a model can score well and still run backwards in places. Judge the response shape with partial dependence and ICE, rather than the error alone; with correlated features lean on ICE, since a PDP can average over combinations that never occur.
- The fix is one argument in XGBoost, LightGBM and CatBoost. On genuinely monotone data it costs almost nothing, and it helps most past the edge.
- Confirm the direction on a dense grid: the setting alone does not prove the curve obeys it.
- Constrain only the directions you genuinely know. Read a measurable accuracy cost as the warning that the data did not hold the direction you assumed.
- These numbers come from my setup; the mechanism is general. A correct direction only blocks reversals the data never supported, so it barely costs anything. Pick a wrong direction and you see it in the error.

Code, notebooks, the data generator, the dense-grid check and a small app:

https://github.com/Dima806/monotonic_constraints_arena

The same three libraries compared on accuracy, speed and footprint:

https://github.com/Dima806/boosting_arena

Encoding a direction the data alone will not give you:

https://github.com/Dima806/causal_inference_101

Keeping probability calibration monotone in the score, the step after this one:

https://github.com/Dima806/calibration_arena

Tags: Machine Learning, Data Science, Gradient Boosting, Model Interpretability, XGBoost

## References

1. Friedman, Greedy Function Approximation: A Gradient Boosting Machine (2001), Annals of Statistics
2. Chen and Guestrin, XGBoost: A Scalable Tree Boosting System (2016), KDD
3. Ke and colleagues, LightGBM: A Highly Efficient Gradient Boosting Decision Tree (2017), NeurIPS
4. Prokhorenkova and colleagues, CatBoost: Unbiased Boosting with Categorical Features (2018), NeurIPS
5. Potharst and Feelders, Classification Trees for Problems with Monotonicity Constraints (2002), ACM SIGKDD Explorations
