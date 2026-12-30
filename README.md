# climx-emulator

[![CI](https://github.com/julienlafrance/climx-emulator/actions/workflows/ci.yml/badge.svg)](https://github.com/julienlafrance/climx-emulator/actions/workflows/ci.yml)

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
and the result of their checks, are not known. First team 0.12458, median 0.09491; 0.10804 alone would rank 13th.

![15 indices on a held-out scenario: truth, emulator, quadratic regression](docs/lite_emulator.png)

*Output of `make demo-emulator` then `make figures`: SSP3-7.0 emulated without its daily fields on the public 12 x 18
grid. This is a lighter chain than the recipe: 4 members, no TabICL, no second pass. A quadratic regression of each
index on the warming level, which knows the length of each year, scores almost as well, 0.236 against 0.240, and
better for cold spells (CSDI).*

**The idea.** Two problems, solved one after the other. *Estimation*: what value should each index have, in each grid
cell, at the warming level of the year? The later gains came mostly from there. *Inversion*: which daily series has
these indices? The program takes a real simulated year and changes it, by the cheapest moves found, until the indices
computed on it reach the values. A day count is an integer and its expected value is not, so 64 slightly different
series are built, whose mean index is the prediction.

## Try it

Linux, [uv](https://docs.astral.sh/uv/), no GPU. The demonstrations download 270 MB, then 708 MB in all, from the
organisers.

```bash
make install
make demo             # the 15 indices in torch against the organisers' xclim code
make demo-emulator    # emulates SSP3-7.0 on CPU and scores it: 8 to 14 min on 4 to 8 threads, 4 GB of memory
make figures          # the figure above, in build/lite/results/
make check-daily      # emulates again, then recomputes the official indices on the emulated daily fields
make test lint
```

`make demo` ends with "RESULT: same indices as the official code": 9 values of 278,640 differ, each in a year with a
day exactly on a threshold, which the check accepts. `make check-daily` compares as many values, and none differs
beyond float32 rounding. `make demo-emulator` runs without the files that exist only at full resolution, listed in
[`lite_holdout.toml`](recipes/lite_holdout.toml), with `--members 4 --spell_iterations 0`; `OPTIONS=` restores the 64
members and scores 0.241 in about an hour.

## What the score is made of

The rules ask for daily fields. The metric looks at something else: in each cell, R² over 86 annual values of an
index, turned into R² / (2 − R²), then averaged over land regions and the 15 indices. 1 is perfect, 0 is the true mean
of the cell. The truth is one simulation, whose weather in a given year cannot be predicted from the forcings. The
best aim is therefore the expected value of each index, and scores stay low. The level depends on the scenario and the
grid: 0.24 on the small grid above, 0.18 and 0.04 below, 0.11 on the leaderboard. The figures of this section were
measured on training scenarios held out at full resolution, not on SSP2-4.5.

| Held-out score | SSP3-7.0 | without 2100 | SSP1-2.6 | without 2100 |
|---|---|---|---|---|
| Quadratic regression of the indices on the warming level | 0.1245 | 0.1250 | −0.0115 | −0.0116 |
| This chain, 4 November version | 0.1792 | 0.1300 | 0.0416 | −0.0084 |

- **About 0.05 comes from the calendar.** The data stop on 30 December 2100. A cell that counts 365 days every year
  varies only by that missing day. Anything that knows the calendar reproduces it, daily fields or not; the regression
  of this table does not know it.
- **Most of the rest comes from the warming level.** Without 2100, the chain is ahead of the regression by 0.005 and
  0.003. On SSP1-2.6, which warms least, neither beats the true mean.
- **Most later methods bring 0.0001 to 0.001 each.** Validation predicts the leaderboard loosely: from about a tenth
  to all of a gain is found again there.
- **The margin left looked small.** With a perfectly known forced response, my working notes (not published) project
  about 0.113 for SSP2-4.5, against 0.1064 for the chain of that time. This is a rough estimate whose raw output is
  lost, and not a bound: two teams scored above it.

In these runs the warming level came from a regression that had seen the global temperature of the held-out scenario;
the CPU demonstration refits it without.

## The methods

Start reading at [`chain.py`](src/climx_emulator/chain.py), then
[`repair/__init__.py`](src/climx_emulator/repair/__init__.py); [`test_repairs.py`](tests/test_repairs.py) checks what
the repairs deliver. Equations and options are in [docs/method.md](docs/method.md).

### Estimation: the expected value of each index

**1. One explanatory variable: the forced warming level G**
([`forced_warming.py`](src/climx_emulator/inputs/forced_warming.py),
[`warming_correction.py`](src/climx_emulator/inputs/warming_correction.py)). The global mean temperature of the
training years is regressed on log CO₂, sulphur and carbon emissions of the same year. Evaluated on the forcings of a
new scenario, the regression gives a smooth G per year, without weather noise. Everything below is a function of G.
For SSP2-4.5 the regression is restarted in 1945, the start with the smallest mean error on training scenarios held
out in turn (0.095 K, against 0.102 K from 1850); the training years keep the first one.

**2. Targets: regressions and moved years** ([`targets.py`](src/climx_emulator/targets.py)). The expected value of an
index at a given G comes from regressions of the index on G, mixed with the mean index of the training years moved to
that G (method 3). The share of each depends on the index: summer days, tropical nights and warm spells use only the
moved years; frost days and ice days only the regressions.

**3. Transport of daily distributions** ([`transport.py`](src/climx_emulator/transport.py)). Every training year of
the 21st century is moved: a day keeps its rank in the distribution expected, for its month and cell, at the G of its
own year, and takes the value of that rank at the new G. The distributions are quantiles regressed on G. Dry days are
ranked by their distance to the nearest wet day, so that new wet days appear next to existing ones instead of cutting
dry spells.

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
period. The shift is computed from the second and third moments of the training residuals, with weights chosen in
validation (2 and 0.5 where the theory gives 1 and 1), after the analysis of the Nash-Sutcliffe loss by [Tyralis and
Papacharalampous](https://arxiv.org/abs/2603.00968).

### Inversion: daily fields that have these indices

**Why start from a simulated year.** Rebuilding whole years of daily weather would require interactions that are not
known; it is safer to take a simulated year and adjust it at the margin. Its days follow each other coherently, which
spells and 5-day totals depend on, and which a generator would have to learn. Nothing better can be known of the
weather itself: only the forced response can be predicted from the forcings, and to first order it depends on the
global warming level reached, not on the scenario that leads there (the approach by global warming levels, used in the
IPCC's sixth assessment report). What this gives up is listed under [Limits](#limits).

**6. One real year per cell** ([`training.py`](src/climx_emulator/training.py)). In each cell one training year is
chosen for temperature and one for rain. Its daily departures from the monthly means are kept, and the monthly means
are replaced by those expected at the new G. Of twelve candidates, the year whose moved copies best reproduce the
indices of the training years is kept.

**7. Exact repairs of the daily fields** ([`adjust.py`](src/climx_emulator/adjust.py),
[`repair/`](src/climx_emulator/repair)). Gradient steps on softened indices bring the fields close to the targets.
Then direct constructions make the indices exact where the targets can be met:

- counts: the days closest to the threshold cross it;
- spells: the single day whose move helps most, or the cheapest new 6-day run;
- growing season: one end moved, or else the cheapest of all starts before 1 July;
- rain: longest dry and wet runs, then three factors on separate sets of wet days. A year that still misses an amount
  by more than 3 % keeps its previous amounts.

Each repair leaves alone the indices set by the previous ones.

**8. 64 members that differ by rounding** ([`repair/__init__.py`](src/climx_emulator/repair/__init__.py)). Member *m*
of 64 aims at floor(target + (*m* + 1/2)/64), so the mean count is within 1/128 day of the target. A spell index is 0
or at least 6 days: a target of 2 days gives a spell to some members only. When targets contradict each other, such as
half a frost day with a coldest night of 1 °C, the members share the conflict and both means stay on target. The
members are not independent weather draws: they share the same template year.

**9. Two passes** ([`compensation.py`](src/climx_emulator/inputs/compensation.py)). For warm spells and rain amounts
the repairs sometimes miss. What the first pass missed is subtracted from the targets of the second. In validation
this helps Rx5day and SDII, and degrades R95p.

### Computation

**10. By blocks, with repeatable results** ([`data.py`](src/climx_emulator/data.py)). The 137 GB of daily fields are
memory-mapped and processed in 48 blocks of 4 latitude rows, with 20.1 GB of GPU memory. Two blocks were run again on
an RTX 4090: both passes give the same bits as the December runs, also where those ran on an RTX 3090. This is not
general: a cell of another block once differed by 7 × 10⁻⁷ between two cards.

### Measured effect

- The first targets and repairs took the leaderboard score from 0.03726 to 0.09329; more exact repairs, the 2015
  memory, moved years and 16 members took it to 0.10372.
- After that, the largest gains came from the warming path (+0.0017 without leaderboard feedback), the correction for
  the score (+0.0008) and the transport by quantiles (+0.0005). TabICL brought +0.0001 for about 70 GB of precomputed
  quantiles.
- 64 members, the second pass and the last repairs brought +0.0005 together.

The noise of these gains was not estimated, and the smallest ones are not established. The full table, with validation
scores, is in [docs/method.md](docs/method.md#8-measured-effects).

## What leaderboard feedback is worth

| Date | Score | Warming path of SSP2-4.5 |
|---|---|---|
| 2 December | 0.11072 | regression, plus an offset and a polynomial of degree 13 fitted to leaderboard scores |
| 3 December | 0.10554 | regression, plus the smoothed departure from it common to the three training scenarios; all else unchanged |
| 15 December | 0.10804 | regression restarted in 1945 (method 1); 64 members and two passes instead of 16 and one |

From 2 to 3 December only this path changed. On the final path, the chain of early December scored 0.10753, against
0.11024 with the polynomial of degree 12: about 0.003 for the same chain. In validation, on index targets, knowing the
true global temperature of the held-out scenario, smoothed over 10 years, is worth +0.0003 (SSP3-7.0), +0.0021
(SSP1-2.6) and +0.0043 (SSP5-8.5); the correction of 3 December, built from the training scenarios alone, +0.0008,
+0.0009 and +0.0020. The probes did not change the emulator, only its input. They probably captured where the global
temperature of the test simulation departs from the regression, through slow fluctuations that the forcings do not
determine and through the error of the regression. This is not established: their gain over no correction (0.0049)
exceeds that of the true temperature in all three validations, so part of it may be a fit to the score itself.

The final recipe reads `G_corr_dep1945_final.csv`, computed from the training data, in both passes.
`G_corr_o6c12.csv`, fitted by the probes (degree 12; the path of degree 13 is not in this repository), still enters
the tables of rain analogues and of target changes; its effect on the final score is not measured.

## Relation to other entries

Three other participants have published analogue emulators
([1](https://github.com/blowmuffin/climx-template-emulator),
[2](https://github.com/anisturki03/climx-analog-emulator),
[3](https://github.com/prathamesh-chavan-22/climx-analog-emulator)), with announced scores from 0.094 to 0.105: they
average the indices of many simulated years moved to the warming level of the target year. The moved years of method 3
follow the same idea, but here their mean index is a target, corrected for the score, and the submitted indices come
from daily fields repaired to reach it.

## Competition rule

The rules ask for daily fields first, forbid fitted transforms of index maps, and allow one operation on computed
indices: aggregation over realisations of the same emulator. Here targets are built in index space, by regression,
transport and correction. The compensation between passes is computed from the output indices of the first pass, and
applied to the targets of the second; the daily fields are changed until they reach them; the indices are computed on
the daily fields of each member; their unweighted mean is submitted, without any later transform (`mean_indices` in
[`members.py`](src/climx_emulator/members.py)). The 64 realisations are not independent: they share template and
adjustment, and are built together so that their mean falls on the target. Compliance has not been confirmed by the
organisers. The rule is stated in [their repository](https://github.com/IPL-UV/ClimX).

## What can be rerun, and what cannot

- **On a CPU**: everything under "Try it". Tests cover the indices, repairs, transport, score correction and recipes;
  the template choice, smooth adjustment and assembly of members are only exercised by `make demo-emulator`, which CI
  does not run.
- **With a 24 GB GPU**: `recipes/final.toml` lists each step and option, and the SHA-256 of the weights and tables (no
  program checks them). It needs a CUDA build of torch, the `tabicl` extra, the full-resolution data, about 1 GB of
  weights and tables that are not published, and 71 GB of TabICL quantiles that two of its steps write. The scripts
  that prepare these inputs have no tests. From these files and the stored TabICL quantiles, 2 of the 48 blocks were
  recomputed and are identical, bit for bit, to those of the final submission; the 46 others were not rerun with this
  code.
- **Not from the data**: the offset (−0.0573 K) and polynomial of `G_corr_o6c12.csv` were fitted to leaderboard scores
  and are inputs of the recipe. Other choices were compared there: the regression bandwidth, the weight of the moved
  years, the memory of the initial state and the share of full years; the warming path of the recipe, the best of four
  built from the data; and most methods, six of whose variants were dropped after a lower score. The [complete
  list](docs/method.md#10-what-was-fitted-to-or-compared-on-the-leaderboard) is in `method.md`.
  `G_corr_dep1945_final.csv` is regenerated exactly by `warming_correction.py`.
- **Not bit for bit**: the fine-tuning of TabICL; two runs give different weights.

## Limits

- An emulator imitates a climate model, here NorESM2-MM, for other scenarios at a much lower cost. It adds no physics
  and cannot be more accurate than the model it imitates.
- One climate model, one simulation per scenario, one test scenario. Nothing here says how the method does on another
  model.
- SSP2-4.5 stays inside the range of warming levels of the training years. Outside it the method is not validated:
  when SSP5-8.5 was held out, choices were made on its 65 years in range, up to 2079. The code can be evaluated
  outside, but the fine-tuned TabICL extrapolates badly ([method.md](docs/method.md#3-transport-of-training-years)).
- Rain is close to unpredictable here: the six rain indices score between −0.007 and 0.044 in the demonstration.
- The emulated fields are made for these 15 indices. Each cell has its own template year, so the spatial structure of
  the simulation is lost. Temperature and rain come from two different years, so their link is lost too, and the same
  sequence of days serves for the 86 predicted years.
- At equal warming, scenarios still differ by aerosols and inertia. This is not corrected.
- The repairs break the order tasmin ≤ tas ≤ tasmax at times: in the demonstration, tas is outside for 0.2 % of the
  daily values and tasmin exceeds tasmax for 0.04 %; the largest inversion is 6.6 K (`make check-daily` prints this).

## About

This is a personal project for the ClimX competition (September to December 2026), with 68 submissions. I worked with
AI coding agents throughout, under my direction: during the competition, and again in December 2026 to rework the code
for publication. In that rework the competition scripts became one package of 3,700 lines with tests and CPU
demonstrations, and its outputs were checked bit for bit against the original code on the two blocks above.

MIT licence. The ClimX data and the organisers' code are downloaded from
[their](https://huggingface.co/datasets/isp-uv-es/ClimX) [repositories](https://github.com/IPL-UV/ClimX) and keep
their own licences.
