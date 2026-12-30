# climx-emulator

An emulator of 15 annual climate-extreme indices: given only the greenhouse-gas and aerosol forcings of a scenario, it builds
daily temperature and rain fields and computes the indices on them. Written for the ClimX competition (model NorESM2-MM,
scenario SSP2-4.5, 2015-2100). This README is provisional.

## Try it

Python 3.12 and [uv](https://docs.astral.sh/uv/); no GPU needed. Data come from the organisers' public 12 x 18 grid.

    make install
    make demo             # the 15 indices, compared with the organisers' xclim code (downloads 270 MB)
    make demo-emulator    # ssp370 emulated without its daily fields, then scored (downloads 708 MB, about 10 min on 4 cores)
    make check-daily      # the same, then the official indices recomputed on the emulated daily fields
    make figures          # curves of the last emulation, for the 15 indices
    make test lint

On this small grid, the official score of the emulator is 0.240 on ssp370. A quadratic regression of each index on the warming
level scores 0.236: most of the score comes from the warming level. The regression gives no daily fields.

## How it works

1. `inputs/forced_warming.py` turns the forcings of each year into a warming level G.
2. `training.py` picks, in each cell, a real training year whose daily weather is moved to another G.
3. `targets.py` sets the value each index should have: regressions on G, mixed with training years moved to the same G
   (`transport.py`), then corrected for the way the competition scores.
4. `adjust.py` and `repair/` change the daily fields as little as possible until the indices computed on them reach these
   values, in 64 members whose mean is the prediction.

Start reading at `src/climx_emulator/chain.py`, then `repair/__init__.py`, and `tests/test_repairs.py` for what the repairs
guarantee.

`recipes/final.toml` holds the steps, options and input files of the submission. Running it needs a GPU with 24 GB, the
full-resolution data (137 GB once converted) and weights and tables that are not in this repository.

## Licence

MIT. The ClimX data and the organisers' code are downloaded from their own repositories and keep their licences.
