# climx-emulator

Provisional README: the documentation is written in a later phase.

Emulator of 15 annual climate-extreme indices of NorESM2-MM under SSP2-4.5, from the forcings, through daily fields.

    make install          # CPU environment (uv)
    make demo             # the 15 indices on CPU, checked against the organisers' code (downloads 270 MB)
    make demo-emulator    # emulate ssp370 without its daily fields, on the public 12 x 18 grid (downloads 708 MB, about 20 min)
    make check-daily      # the same, then the official indices recomputed on the emulated daily fields
    make test lint

`recipes/final.toml` holds the options, steps and input files of the final submission. It needs a GPU, the full-resolution data
and weights that are not in this repository.
