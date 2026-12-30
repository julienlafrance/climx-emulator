# Method

The calculation in its order, with the equations and the options of [`recipes/final.toml`](../recipes/final.toml) that
control each step. The [README](../README.md) says what each part is for and what the main ones bring. Modules are
under `src/climx_emulator/`.

Notation: one grid cell; *t* a target year from 2015 to 2100; *G* the forced warming level in K; *y* an annual index.
The 15 indices are FD, SU, ID, TR (days below 0 °C at night, above 25 °C, below 0 °C all day, nights above 20 °C), GSL
(growing season length), TXx, TNn (warmest day, coldest night), WSDI, CSDI (days in warm and cold spells), Rx5day,
CDD, CWD, R95p, SDII, R10mm (rain: wettest 5 days, longest dry and wet runs, total above the 95th percentile, mean of
wet days, days above 10 mm).

Training data: 1850-2014 and 2015-2100 under SSP1-2.6, SSP3-7.0 and SSP5-8.5, one simulation each, 423 years in all.

## 1. Warming level

`inputs/forced_warming.py` fits, by least squares over the 423 years, the annual global mean temperature on a
constant, log CO₂, CH₄, N₂O, the sum of two halocarbons, sulphur emissions and carbonaceous emissions of the same
year. R² is 0.9735. *G* is the fitted value, for the training years as well, so that the weather of a year enters its
own *G* only through the 7 coefficients.

`inputs/warming_correction.py` fits a smaller regression (log CO₂, sulphur, carbon) on the historical years since a
start year and the three scenarios. The start is chosen among 1850 and seven years from 1945 to 2005: each scenario is
held out in turn, and the error is taken against its global temperature smoothed over 10 years.

| Start | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | Mean error (K) |
|---|---|---|---|---|
| 1850 | 0.111 | 0.101 | 0.095 | 0.102 |
| **1945** | 0.083 | 0.129 | 0.073 | **0.095** |
| 1955 | 0.152 | 0.161 | 0.125 | 0.146 |

The five later starts are worse still. The difference with the first regression, −0.031 K on average, is added to *G*
for SSP2-4.5 (`--warming_correction`).

The score is sensitive to this path. The same chain, with 16 members and one pass, was submitted with several of them:

| Warming path of SSP2-4.5 | Leaderboard |
|---|---|
| First regression, plus the smoothed departure common to the training scenarios | 0.10554 |
| First regression alone | 0.10582 |
| Regression on log CO₂ and sulphur since 1945, applied relative to the training years at the same *G* | 0.10696 |
| **Regression restarted in 1945** (used by the recipe) | 0.10753 |
| Offset and polynomial of degree 12 fitted to earlier leaderboard scores (`G_corr_o6c12.csv`, −0.0573 K) | 0.11024 |
| The same with one more degree | 0.11072 |

`G_corr_o6c12.csv` still acts on three earlier steps, evaluated along that path: the rain analogues (4.4) and the
`window` and `pooling` target changes (4.5). The effect of this on the final score is not measured. The step that
prepares the TabICL quantiles also takes it, without effect: there it could only widen the grid of *G*, and the
training years already set both ends.

## 2. Template year

`training.py`. Monthly means of each variable are fitted as quadratics in *G* over all training years, and
interpolated between the middles of the months. A template is a training year reduced to its daily departures from its
own monthly means: a difference for temperature, a ratio for rain. Moved to a new *G*, it is added to (or multiplies)
the monthly means expected there.

For the group {tas, tasmax, tasmin} and for rain separately, the 12 years with the smallest sum of squared
standardised residuals of the indices are tried in each cell (`--candidates`). Each is moved to the *G* of one
training year in six, the indices are computed, and the candidate with the highest sum of cell scores is kept.

## 3. Transport of training years

`transport.py`, `quantile_mapping.py`. Donors are the 258 projected training years. For each month and cell:

1. empirical quantiles of the daily values of each donor year (17 levels for temperature, 103 for rain);
2. local linear regression of each quantile on *G* with a Gaussian kernel, which gives *Q(p, G)*; a running maximum
   over *p* keeps the order;
3. a day *x* of a donor year with warming level *G_d* moves to the target level *G*. Temperature: *x + Q(p, G) − Q(p,
   G_d)*, with *p* the level of *x* in *Q(·, G_d)*. Rain: *Q(p, G)*, scaled beyond the last level.

The indices are computed on every moved year and averaged over donors, for 25 values of *G* (`--grid`), then
interpolated. The grid spans the donors and the target scenario. Beyond the last donor the local regression continues
its line; nothing in the code caps it. For SSP2-4.5 this does not happen: its levels go from 287.42 to 288.94 K, those
of the donors from 287.41 to 290.88 K. Outside the range the method is not validated. With SSP5-8.5 held out, giving
TabICL 3/4 of the weight for rain instead of 1/2 changed the score by −15 × 10⁻⁴ over all years and +0.1 × 10⁻⁴ over
the years in range.

**Bandwidth.** 0.65 K up to 0.45 K above the lowest *G*, 1.5 K from 0.75 K above it, linear in between
(`--quantile_bandwidth`, `--quantile_bandwidth_high`, `--quantile_ramp`). In temperate, mountain and boreal cells
(`inputs/regime_weights.py`, from latitude, dry-spell length and frost days) the result is averaged with one obtained
with a constant 1 K (`--regime_map`, `--quantile_bandwidth_regime`).

**Dry days.** A dry day has no rank of its own: all are zero. If a share *s* of the month is dry, its dry days get the
ranks from 0 to *s* in decreasing order of distance to the nearest wet day. When *Q(p, G)* becomes positive for *p*
just below *s*, the days that become wet touch existing wet days.

**Historical donors.** For TXx and GSL, and for the half of TNn that does not come from TabICL, years since 1980 are
added to the donors (`--history_from`, `--history_indices`, `--history_indices_partial`).

**TabICL quantiles.** `inputs/finetune_tabicl.py` draws tasks: a land cell, a variable, a month. The context is 2,048
days of half of the years with their *G*; the loss is the pinball loss of 999 quantiles at the *G* of 256 days of the
other half. 2,000 steps of 16 tasks, learning rate 10⁻⁵, one land cell in eight, 80 % of them for training. Rain is
learnt as a cube root. On the validation cells, continuous ranked probability score (CRPS, lower is better), days of
odd years given even years:

| | Before fine-tuning | After | Kernel mixture of the same days |
|---|---|---|---|
| Temperature (K) | 1.0576 | 1.0145 | 1.0214 |
| Rain (mm/day) | 0.67297 | 0.63998 | 0.64010 |

`inputs/tabicl_quantiles.py` predicts each half of the donor years from the other half. The transport is then repeated
with these quantiles, and averaged with the first one: SU, TR, TNn, CSDI (`--tabicl_indices`, `--tabicl_weight 0.5`)
and rain (`--tabicl_weight_rain 0.5`).

## 4. Targets

`targets.py`. The target of an index in year *t* is built in this order.

**4.1 Regressions.** Local linear regression on *G* over the projected years, bandwidth 0.65 K (`--bandwidth`). For
FD, ID, GSL, TXx, TNn and CSDI (`--averaged`), the mean of three estimates: this one (0.5 K for GSL), the same with 1
K, and a two-step fit where the four seasonal mean temperatures are quadratic in *G* and the index is a ridge
regression on them and their squares. The second step uses the expected square of a season, its squared mean plus its
variance.

**4.2 Mixture with the moved years** (`--transport_weights`): 1 for SU, TR and WSDI; 0.75 for TNn; 0.5 for TXx, GSL
and CSDI; 0 for FD and ID. In the cells of the regime map, 2/3 for GSL and TXx.

**4.3 Memory of 2014.** All scenarios continue the same historical run. The mean departure of the three training
scenarios from their expected indices is added to the targets with weights 0.5, 0.25 and 0.125 in 2015, 2016 and 2017
(`--memory`, `--memory_indices`).

**4.4 Rain.** Quadratic in *G* over the 423 years, mixed at 25 % with the response of analogue cells
(`inputs/rain_analogues.py`, `--rain_analogues_weight`): the 50 cells more than 2,000 km away whose 15 standardised
responses to *G* are closest. The result is mixed at 50 % with the moved years (`--transport_weight_rain`).

**4.5 Target changes** (`inputs/target_changes.py`, `--target_changes`), three steps that add up:

- `window`: for rain from 2035 on, 3/4 of the gap between local regressions with bandwidths of 1 K and 0.65 K;
- `pooling`: relative slope and curvature of the rain response shrunk half-way to an empirical Bayes estimate, with a
  prior fitted on each of the land regions of the score;
- `memory`: in 2015, a quarter of the common departure for WSDI, CSDI, CWD, R95p, SDII and R10mm.

**4.6 Correction for the score.** In a cell, with *y* the truth,

    R² = 1 − Σ(ŷ_t − y_t)² / D,   D = Σ(y_t − ȳ)²,   score = R² / (2 − R²)

*D* is random too. Minimising the expected ratio Σ(ŷ_t − y_t)² / D gives ŷ_t = E[y_t / D] / E[1 / D]. Let m_t be the
target so far, ε_t = y_t − m_t, and σ²_t and κ_t the second and third central moments of ε_t. To first order:

    ŷ_t = m_t − [ 2 s (m_t − m̄) σ²_t + λ κ_t ] / D̃,   D̃ = Σ(m_t − m̄)² + Σ σ²_t,   s = λ = 1

The recipe uses λ = 2 (`--score_correction`) and *s* = 0.5 (`--score_shrinkage`), chosen on held-out scenarios and not
derived. The moments come from the training residuals, weighted by a Gaussian kernel in *G*. A test checks on skewed
noise, with *s* = λ = 1, that the corrected target scores better on average than the true expectation.

## 5. Daily fields

**5.1 Smooth adjustment** (`adjust.py`), shared by all members. 150 Adam steps on daily shifts of tasmax and tasmin.
Thresholds are replaced by sigmoids whose width goes from 0.6 to 0.15 K and extremes by soft maxima; the loss is the
squared gap to the targets, in residual standard deviations, plus a penalty on the shifts (`--temperature_steps`,
`--temperature_penalty`). A cell keeps the result only if its exact indices come closer. For rain, the longest dry and
wet runs are set first, then 120 steps on the logarithm of the amounts of wet days (`--rain_steps`, `--rain_penalty`).

**5.2 Repairs** (`repair/`), member by member, in this order:

1. *Extremes and counts.* The annual maximum and minimum are set, then the days closest to a threshold are moved 0.05
   K across it until the count is right. If an index is at 365 days in at least 90 % of the projected training years
   of a cell, 2100 excluded, it covers the whole year (`--full_year_share`).
2. *Spells.* At each iteration one day per year and cell crosses the percentile: the one that leaves the smallest gap
   to the target given the runs it extends, merges or splits, then the cheapest. If none helps and 6 days or more are
   missing, the cheapest run of 6 days is created. A move is refused if it changes FD, SU, ID, TR or an annual
   extreme, or breaks tasmin ≤ tas ≤ tasmax. Years not exact after 80 iterations get up to 400 more
   (`--spell_iterations`); a day moves by 20 K at most (`--spell_change`).
3. *Growing season.* One end is moved, by the cheapest of four options. If that is not exact, all 181 starts before 1
   July are tried at once: cumulative sums give the cost of each, including the warm or cold runs to break so that the
   season does not start or end too soon. `--season_change` limits the change of a day. Only tas changes here, and it
   is not kept between tasmin and tasmax.
4. *Rain.* Longest dry and wet runs, number of days above 10 mm, then amounts. The wet days are split into those of
   the wettest 5-day window, the others above the 95th percentile, and the rest. One factor per set, found by
   bisection, brings Rx5day, R95p and SDII to their targets in turn, twice (`--rain_rounds`, `--rain_bisections`). If
   one of them is still off by more than 3 % (`--rain_tolerance`), the year keeps the amounts it had.

How often the targets are reached, on the demonstration grid with the 64 members of the recipe (18,576 cell-years per
index; arrays `pred_holdout` and `tgt_*_holdout` written by `make demo-emulator OPTIONS=`):

| Mean of the members | Share of the cell-years |
|---|---|
| Within 1/128 day of the target | FD 99.0 %, SU 98.3 %, ID 99.8 %, TR 98.4 %, GSL 98.2 %, WSDI 92.7 %, CSDI 92.8 %, CDD 94.9 %, CWD 100.0 %, R10mm 100.0 % |
| Within 0.01 K | TXx 99.8 %, TNn 98.9 % |
| Within 3 % (of 1 when the target is smaller) | Rx5day 95.6 %, R95p 94.6 %, SDII 95.7 % |

**5.3 Members** (`--members 64`). Member *m* of *K* aims at floor(target + (m + ½)/K). For WSDI, CSDI and GSL below 6
days, the first members get runs whose lengths add up to round(*K* × target). Two kinds of contradiction are resolved
across members: a target of some frost days with TNn above 0 °C, or of some summer days with TXx below 25 °C, and,
with `--cool_nights`, nights at or below 20 °C with TNn above. The members on one side of the threshold hold their
extreme there, and the others compensate, by 3 K at most.

## 6. Two passes

The recipe runs the chain twice. `inputs/compensation.py` takes the output of the first pass minus its targets for
WSDI, Rx5day, R95p and SDII, and subtracts it from the target changes read by the second. The second also has
`--cool_nights`. On 7 blocks of three held-out scenarios, the compensation improves WSDI in two of them, Rx5day and
SDII in all three, and degrades R95p in all three.

## 7. Computation

Each block holds 4 rows of 288 cells and all daily values of 423 years; only its rows are read. Everything but the
ranking of dry days runs on the GPU. On an RTX 4090 the two blocks measured took 440 to 512 s and 695 to 745 s in the
second pass; a whole pass was not timed with this code. On these blocks, two runs on the same card give the same bits.
Between an RTX 3090 and an RTX 4090 they are identical too, but one cell of another block was seen to differ by 7 ×
10⁻⁷ (relative) during the competition. On CPU, results depend on the least-squares driver, which is therefore fixed
(`fit_quadratic` in `indices.py`).

## 8. Smaller settings and their measured effect

Same conventions as in the README table: gains in 10⁻⁴ of score on held-out SSP3-7.0 / SSP1-2.6 / SSP5-8.5, and pairs
of submissions.

| Setting | Held out | Leaderboard |
|---|---|---|
| Rain analogues at 25 % | not measured in the chain | 0.10840 → 0.10849 |
| Wider quantile bandwidth away from the lowest *G*: 1 K | +1.6 / +0.5 / +3.1 | 0.10989 → 0.10996 |
| The same: 1.5 K instead of 1 K | +0.4 / +0.2 / +2.1 | 0.10996 → 0.11000 |
| Regime map | about +1 on two scenarios | 0.10969 → 0.10972 |
| Historical donors for TXx and GSL | +0.7 / +0.4 / +0.7 | 0.10981 → 0.10985 |
| Historical donors for TNn | +0.2 / 0.0 / +0.2 | 0.10985 → 0.10985 |
| Rain window after 2035 | +0.4 / +1.2 / +0.6 | 0.10985 → 0.10989 |
| Weight 0.5 instead of 0.25 of the moved years, TXx, TNn, GSL, CSDI | +0.6 / +1.2 / +3.0 | 0.11000 → 0.11010 |
| Regional shrinkage of the rain response | +1.4 / +4.5 / +3.0 | 0.11010 → 0.11012 ¹ |
| Memory of 2015 for six more indices | +1.0 / +1.5 / +2.2 | 0.11012 → 0.11024 |
| Counts and extremes made consistent across members | +4.4 / +2.2 / +3.7 (4 blocks of 48) | not measured alone |
| `--cool_nights` | +0.8 / +0.4 / +1.6 (4 blocks where it acts) | not measured alone |
| 400 more spell iterations | +0.4 / +0.6 / +0.3 (7 blocks) | not measured alone |

¹ Submitted together with the weight 0.75 for TNn.

Three settings of the recipe were set or confirmed by comparing submissions. The weight of the moved years was too
(0.25: 0.10840, 0.5: 0.10838, 0.75: 0.10824), before validation led to the values of 4.2:

| Setting | Values and scores |
|---|---|
| `--bandwidth` | 0.35: 0.10835, 0.5: 0.10836, **0.65: 0.10838** |
| `--memory` | 0.25: 0.10816, **0.5: 0.10840**, 0.75: 0.10838 |
| `--full_year_share` | 0.8: 0.10830, **0.9: 0.10840**, 0.95: 0.10837 |

## 9. What did not help

Differences of score in 10⁻⁴, held-out scenarios at full resolution. "Index space" compares targets, without daily
fields.

| Attempt | Result | Measured on |
|---|---|---|
| Smoothing the targets between neighbouring cells, 100 to 1,200 km | +1 to −136 (SSP3-7.0), −2 to −196 (SSP1-2.6) | index space |
| Analogue cells for the temperature indices | +0.5 at best | index space |
| Filtering the response maps by signal-to-noise ratio of their principal components | −6 to −390 | index space |
| Linear dynamical model in a reduced space | −800 to −2,700 | index space |
| Pre-trained time-series model (Timestral) forecasting the indices, with *G* as covariate | −210 and −270 at best | index space, 400 cells |
| TabICL on annual indices, without fine-tuning | −41 and −52 | index space, 400 cells |
| TabICL quantiles replaced by a kernel estimate, temperature | −22 and −16 | chain |
| TabICL quantiles replaced by gradient-boosted trees, temperature | −2.3 and −2.9 | chain |
| TabICL quantiles for frost days | +1.6, +0.2 and −16 | chain, three scenarios |
| Correction of Arctic targets by aerosol emissions | +1.6 and +1.3, but 0.10979 → 0.10974 on the leaderboard | chain |
| Rain targets linear in *G* | +8 in projection, but 0.10622 → 0.10608 on the leaderboard | chain |

The last two show the limit of this validation: gains around 10⁻⁴ on held-out scenarios do not always carry over to
the target scenario.
