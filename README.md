# climx-emulator

Given only the greenhouse-gas and aerosol forcings of a climate scenario, this program builds daily temperature and
rain fields for 2015-2100 and computes 15 annual indices of climate extremes on them (frost days, heat waves, heaviest
5-day rain...). It emulates one climate model, NorESM2-MM, and was written for the Kaggle competition
[ClimX](https://www.kaggle.com/competitions/climx-main-track).

**Score: 0.11072, shown 4th of 475 teams by Kaggle on 30 December 2026; 0.10804 for the recipe published here.** The
target scenario, SSP2-4.5, was hidden.

| Submission | Score | What it is |
|---|---|---|
| 2 December 2026 | **0.11072** | best score, the one Kaggle ranks; its warming path was fitted to leaderboard scores |
| 15 December 2026 | **0.10804** | final submission, described by [`recipes/final.toml`](recipes/final.toml) |

[What separates them](#what-leaderboard-feedback-is-worth) is measured below. Which submission the organisers retain,
and the result of their checks, are not known. First team 0.12458, median 0.09491.

![15 indices on a held-out scenario: truth, emulator, quadratic regression](docs/lite_emulator.png)

*Output of `make demo-emulator` then `make figures`: SSP3-7.0 emulated without its daily fields on the public 12 x 18
grid. A quadratic regression of each index on the warming level scores almost as well there, 0.236 against 0.240.*

**The idea.** Two problems, solved one after the other. *Estimation*: what value should each index have, in each grid
cell, at the warming level of the year? The later gains came mostly from there. *Inversion*: which daily series has
these indices? The program takes a real simulated year and changes it, by the cheapest moves found, until the indices
computed on it reach the values. A day count is an integer and its expected value is not, so 64 slightly different
series are built, whose mean index is the prediction.

## Try it

Linux, [uv](https://docs.astral.sh/uv/), no GPU. Data are downloaded from the organisers.

```bash
make install
make demo             # the 15 indices in torch against the organisers' xclim code: ends with "RESULT: same indices ..."
make demo-emulator    # emulates SSP3-7.0 on CPU and scores it: 9 to 13 min on 4 threads, 4 GB of memory
make figures          # the figure above, in build/lite/results/
make check-daily      # emulates again, then recomputes the official indices on the emulated daily fields
make test lint
```

`make check-daily` compares 278,640 index values with the official code; none differs beyond float32 rounding.

## What the score is made of

The rules ask for daily fields. The metric looks at something else: in each cell, R² over 86 annual values of an
index, turned into R² / (2 − R²), then averaged over land regions and the 15 indices. 1 is perfect, 0 is the true mean
of the cell. The truth is one simulation, whose weather in a given year cannot be predicted from the forcings. The
best aim is therefore the expected value of each index, and scores stay low. All figures here were measured on
training scenarios held out at full resolution, not on SSP2-4.5.

| Held-out score | SSP3-7.0 | without 2100 | SSP1-2.6 | without 2100 |
|---|---|---|---|---|
| Quadratic regression of the indices on the warming level | 0.1245 | 0.1250 | −0.0115 | −0.0116 |
| This chain, 4 November version | 0.1792 | 0.1300 | 0.0416 | −0.0084 |

- **About 0.05 comes from the calendar.** The data stop on 30 December 2100. A cell that counts 365 days every year
  varies only by that missing day, which daily fields on the right calendar reproduce exactly.
- **Most of the rest comes from the warming level.** Without 2100, the chain is ahead of the regression by 0.005 and
  0.003. On SSP1-2.6, which warms least, neither beats the true mean.
- **Each further method brings about 0.0001 to 0.001**, and validation predicts the leaderboard loosely: across the
  table below, the share of a gain found again there goes from about a tenth to all of it.
- **The margin left looked small.** With a perfectly known forced response, the competition notebook projects about
  0.113 for SSP2-4.5, against 0.1064 for the chain of that time. The first figure is a rough estimate whose raw output
  is lost, and not a bound: two teams scored above it.

In these runs the warming level came from a regression that had seen the global temperature of the held-out scenario;
the CPU demonstration refits it without.

## The methods

Start reading at [`chain.py`](src/climx_emulator/chain.py), then
[`repair/__init__.py`](src/climx_emulator/repair/__init__.py); [`test_repairs.py`](tests/test_repairs.py) states what
the repairs guarantee. Equations and options are in [docs/method.md](docs/method.md).

### Estimation: the expected value of each index

**1. One explanatory variable: the forced warming level G**
([`forced_warming.py`](src/climx_emulator/inputs/forced_warming.py),
[`warming_correction.py`](src/climx_emulator/inputs/warming_correction.py)). The global mean temperature of the
training years is regressed on the gases and aerosols of the same year. Evaluated on the forcings of a new scenario,
the regression gives a smooth G per year, without weather noise. Everything below is a function of G. For SSP2-4.5 a
second regression, started in 1945, corrects it; the start year is the one with the smallest error on training
scenarios held out in turn.

**2. Targets: regressions and moved years** ([`targets.py`](src/climx_emulator/targets.py)). The expected value of an
index at a given G comes from regressions of the index on G, mixed with the mean index of the training years moved to
that G (method 3). The share of each depends on the index: summer days, tropical nights and warm spells use only the
moved years; frost days and ice days only the regressions. In 2015-2017 the targets also receive part of what the
training scenarios have in common, since all start from the same state.

**3. Transport of daily distributions** ([`transport.py`](src/climx_emulator/transport.py)). Every training year of
the 21st century is moved: a day keeps its rank in the distribution expected, for its month and cell, at the G of its
own year, and takes the value of that rank at the new G. The distributions are quantiles regressed on G, with a
bandwidth that widens from 0.65 K at the lowest G to 1.5 K. Dry days all have the same value, so they are ranked by
their distance to the nearest wet day: when rain becomes more frequent, new wet days appear next to existing ones
instead of cutting dry spells. In temperate, mountain and boreal cells a wider bandwidth takes half of the weight.

**4. A tabular foundation model as a second estimate of these distributions**
([`finetune_tabicl.py`](src/climx_emulator/inputs/finetune_tabicl.py),
[`tabicl_quantiles.py`](src/climx_emulator/inputs/tabicl_quantiles.py)).
[TabICL](https://github.com/soda-inria/tabicl) is fine-tuned with the pinball loss to predict 999 quantiles of the
daily values of a cell and month at a given G. The queried years are never in its context: as distributed, it follows
the years it has just read instead of the effect of G. Its quantiles get half of the weight for four temperature
indices and for rain.

**5. Targets corrected for the score** (`correct_for_score` in [`targets.py`](src/climx_emulator/targets.py)). The
score divides the error by the variance of the truth, and the truth is itself one noisy draw. The best prediction is
therefore not the expected value: it is shifted against the skewness of the noise and pulled towards the mean of the
period. The shift is computed from the second and third moments of the training residuals, after the analysis of the
Nash-Sutcliffe loss by [Tyralis and Papacharalampous](https://arxiv.org/abs/2603.00968).

### Inversion: daily fields that have these indices

**Why start from a simulated year.** Rebuilding whole years of daily weather would require interactions between
variables and days that we do not know. It is safer to take a similar simulated year and adjust it at the margin.
Three general reasons support this choice; they are not results of this project.

- To first order, local statistics in a climate model depend on the global warming level reached, and little on the
  scenario that leads there. This is the global-warming-level approach used in IPCC AR6.
- Only the forced response can be predicted from the forcings. The weather of a given year is internal variability:
  the best aim is the expected value at that level, given by a mean over members, and the weather itself can be
  borrowed from another year.
- A simulated year has, by construction, a coherent succession of days, on which spells and 5-day totals depend. A
  generator would have to learn it.

The principle has limits. At equal warming, scenarios still differ by aerosols and inertia. This project does not
correct that: all its targets are functions of the warming level, and the attempts to add aerosols did not help.
Choosing the year cell by cell also gives up the spatial structure of the simulation.

**6. One real year per cell** ([`training.py`](src/climx_emulator/training.py)). In each cell one training year is
chosen for temperature and one for rain. Its daily departures from the monthly means are kept, and the monthly means
are replaced by those expected at the new G. Twelve candidate years are tried per cell; the one whose moved copies
best reproduce the indices of the training years, by the competition metric, is kept.

**7. Exact repairs of the daily fields** ([`adjust.py`](src/climx_emulator/adjust.py),
[`repair/`](src/climx_emulator/repair)). Gradient steps on softened indices bring the fields close to the targets.
Then direct constructions make the indices exact where the targets can be met:

- counts of days: the days closest to the threshold cross it;
- warm and cold spells: the single day whose move helps most, merged and split runs included, or the cheapest new
  6-day run;
- growing season: one end moved, or else the cheapest of all starts before 1 July;
- rain: longest dry and wet runs first, then three factors on separate sets of wet days for the amounts, each day
  staying on its side of 1 mm, 10 mm and the 95th percentile. A year that still misses an amount by more than 3 %
  keeps its previous amounts.

Each repair leaves alone the indices set by the previous ones.

**8. 64 members that differ by rounding** ([`repair/__init__.py`](src/climx_emulator/repair/__init__.py)). Member *m*
of 64 aims at floor(target + (*m* + 1/2)/64), so the mean count is within 1/128 day of the target. A spell index is 0
or at least 6 days: a target of 2 days gives a spell to some members only. When targets contradict each other, such as
half a frost day with a coldest night of 1 °C, the members share the conflict and both means stay on target. The
members are not independent weather draws: they share the same template year.

**9. Two passes** ([`compensation.py`](src/climx_emulator/inputs/compensation.py)). For warm spells and rain amounts
the repairs sometimes miss. What the first pass missed is subtracted from the targets of the second.

### Computation

**10. By blocks, with repeatable results** ([`data.py`](src/climx_emulator/data.py)). The 137 GB of daily fields are
memory-mapped and processed in 48 blocks of 4 latitude rows, with 20.1 GB of GPU memory. Two blocks were run again on
an RTX 4090: both passes give the same bits as the December runs, also where those ran on an RTX 3090.

### Measured effect

Gains in units of 10⁻⁴ of score. "Held out" emulates a training scenario from the two others, at full resolution.
"Leaderboard" gives the scores of two submissions that differ by this method.

| Method | Held out: SSP3-7.0 / SSP1-2.6 / SSP5-8.5 ¹ | Leaderboard |
|---|---|---|
| 1. Regression restarted in 1945 | error on G: 0.102 → 0.095 K | 0.10582 → 0.10753 |
| 3. Quantile transport of temperature and rain, instead of a monthly shift and scaling of temperature | +7 / +6 / not measured | 0.10918 → 0.10964 |
| 4. TabICL quantiles, temperature | +1.5 / +1.5 / +1.4 | 0.10972 → 0.10979 |
| 4. TabICL quantiles, rain | +1.4 / +1.9 / +3.5 | 0.10979 → 0.10981 |
| 5. Correction for the score | +9 / +6 / not measured | 0.10840 → 0.10918 |
| 6. Template year alone, without targets | not measured | 0.03726 |
| 2 and 7. First version of the targets and repairs | not measured | 0.03726 → 0.09329 |
| 7. Exact rain amounts | +2 / +2 / not measured | 0.10622 → 0.10643 |
| 8. 64 members instead of 16 | +0.9 / +0.9 / +0.6 (2 blocks of 48) | not measured alone |
| 9. Second pass | +1.9 / +2.7 / +3.1 (7 blocks of 48) | not measured alone |
| 8, 9 and the last repairs of 7, together | not measured | 0.10753 → 0.10804 |

¹ Years whose G stays in the range of the two other scenarios.

These come from the competition logs, produced by the code before its rewrite and not published. Each gain is measured
against the version of that day: they do not add up. Methods were chosen on the same held-out scenarios, so the gains
are optimistic. Smaller settings and failed attempts are in
[docs/method.md](docs/method.md#8-smaller-settings-and-their-measured-effect).

## What leaderboard feedback is worth

| Date | Score | Warming path of SSP2-4.5 |
|---|---|---|
| 2 December | 0.11072 | regression, plus an offset and a polynomial of degree 13 fitted to leaderboard scores |
| 3 December | 0.10554 | regression, plus the smoothed departure from it common to the three training scenarios; all else unchanged |
| 15 December | 0.10804 | regression restarted in 1945 (method 1); 64 members and two passes instead of 16 and one |

Changing only this path cost 0.0052 overnight, more than any method above brought after the first version. In
validation on index targets, giving the chain the true global temperature of the held-out scenario, smoothed over 10
years, is worth +0.0003 on SSP3-7.0, +0.0021 on SSP1-2.6 and +0.0043 on SSP5-8.5. The correction built from the
training scenarios alone was worth +0.0008, +0.0009 and +0.0020 there, but on SSP2-4.5 it scored below no correction
at all (0.10582). The probes did not improve the emulator: they told where the global temperature of the test
simulation departs from the regression, by its own slow fluctuations, which the forcings do not determine, and by the
error of the regression. The two parts were not separated.

The final recipe reads `G_corr_dep1945_final.csv`, computed from the training data, in both passes.
`G_corr_o6c12.csv`, fitted by the probes, still enters the tables of rain analogues and of target changes; its effect
on the final score is not measured.

## Relation to other entries

Three other participants have published analogue emulators
([1](https://github.com/blowmuffin/climx-template-emulator),
[2](https://github.com/anisturki03/climx-analog-emulator),
[3](https://github.com/prathamesh-chavan-22/climx-analog-emulator)), with announced scores from 0.094 to 0.105: they
average the indices of many simulated years moved to the warming level of the target year. The moved years of method 3
follow the same idea, but here their mean index is a target, corrected for the score, and the submitted indices come
from daily fields repaired to reach it. The distributions of method 3 are functions of the warming level, not a stock
of years, so they can be evaluated at any level; that does not make them right outside the training range (see
Limits).

## Competition rule

The rules ask for daily fields first, forbid fitted transforms of index maps, and allow one operation on computed
indices: aggregation over realisations of the same emulator. Here every fitted step acts on the targets or on the
daily fields, before the final indices exist. Targets are built in index space, by regression, transport, correction
and compensation; the daily fields are changed until they reach them; the indices are computed on the daily fields of
each member; their unweighted mean is submitted (`mean_indices` in [`members.py`](src/climx_emulator/members.py)).

## What can be rerun, and what cannot

- **On a CPU**: everything under "Try it". The index code agrees with the official one except for days exactly on a
  threshold (9 values of 278,640 in `make demo`).
- **With a 24 GB GPU**: `recipes/final.toml` lists each step, option and input file with its SHA-256. It needs the
  full-resolution data and about 1 GB of weights and tables that are not in this repository. From these files and the
  stored TabICL quantiles, 2 of the 48 blocks were recomputed and are identical, bit for bit, to those of the final
  submission; the 46 others were not rerun with this code.
- **Not from the data**: five settings were fitted to, or compared on, leaderboard scores: the offset (−0.0573 K) and
  polynomial of the warming level (`G_corr_o6c12.csv`), which are inputs of the recipe and cannot be recomputed from
  the data; the regression bandwidth (0.65 K), the memory of the initial state (0.5) and the share of full years
  (0.9), which the recipe keeps; and the weight of the moved years, whose value of that time (0.25) was later replaced
  after validation. `G_corr_dep1945_final.csv` is regenerated exactly by `warming_correction.py`.
- **Not bit for bit**: the fine-tuning of TabICL; two runs give different weights.

## Limits

- An emulator imitates a climate model, here NorESM2-MM, for other scenarios at a much lower cost. It adds no physics
  and cannot be more accurate than the model it imitates.
- One climate model, one simulation per scenario, one test scenario. Nothing here says how the method does on another
  model.
- SSP2-4.5 stays inside the range of warming levels of the training years. Outside it the method is not validated:
  when SSP5-8.5 was held out, choices were made on its 65 years in range, up to 2079. Over all its years, giving
  TabICL 3/4 of the weight for rain instead of 1/2 lost 0.0015, against no change in range; the competition notebook
  concludes that the fine-tuned model extrapolates badly.
- Rain is close to unpredictable here: the six rain indices score between −0.007 and 0.044 in the demonstration.
- The emulated fields are built cell by cell, for these 15 indices. Their spatial coherence was not checked. The
  repairs also break the order tasmin ≤ tas ≤ tasmax at times: in the demonstration, tas is outside for 0.2 % of the
  daily values and tasmin exceeds tasmax for 0.04 %; the largest inversion is 6.6 K. The training data have no such
  day.

## About

I wrote this as a personal project for the ClimX competition (September to December 2026), with 68 submissions. In
December 2026 the code was reworked for publication with AI coding agents, under my direction: the competition scripts
became one tested package of 3,700 lines with CPU demonstrations, and its outputs were checked bit for bit against the
original code on the two blocks above.

MIT licence. The ClimX data and the organisers' code are downloaded from
[their](https://huggingface.co/datasets/isp-uv-es/ClimX) [repositories](https://github.com/IPL-UV/ClimX) and keep
their own licences.
