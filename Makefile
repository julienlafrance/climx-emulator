# Common targets (same names in every repository): install, demo, test, lint, clean.
.DEFAULT_GOAL := help

ROOT ?= build/lite
CLIMX_OFFICIAL ?= $(CURDIR)/build/ClimX
# Lighter than the recipe (64 members, 400 extra repair iterations). `make demo-emulator OPTIONS=` runs the recipe values.
OPTIONS ?= --members 4 --spell_iterations 0
OFFICIAL_URL ?= https://github.com/IPL-UV/ClimX.git
OFFICIAL_COMMIT := 11fe7f123ac02c99e889465fb7f6e96424a25748
export CLIMX_OFFICIAL
# More threads than free cores slow the torch code down a lot: raise this only on an idle machine.
export OMP_NUM_THREADS ?= 4

.PHONY: help install official data-indices data-emulator demo demo-emulator check-daily figures test lint clean

help:          ## List the targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:       ## Create the environment (CPU) and install the project
	uv sync

official: $(CLIMX_OFFICIAL)/rnNSE.py  ## Fetch the organisers' code (indices, score) at a fixed commit

$(CLIMX_OFFICIAL)/rnNSE.py:
	mkdir -p $(CLIMX_OFFICIAL)
	git -C $(CLIMX_OFFICIAL) init -q
	git -C $(CLIMX_OFFICIAL) fetch -q --depth 1 $(OFFICIAL_URL) $(OFFICIAL_COMMIT)
	git -C $(CLIMX_OFFICIAL) checkout -q FETCH_HEAD

data-indices:  ## Get the two public files of `make demo` (270 MB); CLIMX_LITE_DIR=folder reuses local copies
	uv run python -m climx_emulator.lite $(ROOT) hist_train_1932_2014 train_ssp370

data-emulator: ## Get the seven public files of `make demo-emulator` (708 MB)
	uv run python -m climx_emulator.lite $(ROOT)

demo: official data-indices  ## The 15 indices on CPU, checked against the official code
	uv run python examples/lite_indices.py $(ROOT)

demo-emulator: official data-emulator  ## Emulate ssp370 without its daily fields and score it (CPU)
	uv run python examples/lite_emulator.py $(ROOT) $(OPTIONS)

check-daily:   ## Emulate with 4 members, then compute the official indices on their daily fields (writes 430 MB)
	$(MAKE) demo-emulator OPTIONS="--members 4 --spell_iterations 0 --save_daily"
	uv run python examples/check_daily.py $(ROOT) 4

figures:       ## Draw build/lite/results/lite_emulator.png from the last `make demo-emulator`
	uv run python examples/plot_lite_emulator.py $(ROOT) $(ROOT)/results/lite_emulator.png

test: official ## Run the tests
	uv run pytest

lint:          ## Static checks
	uv run ruff check .
	uv run ruff format --check .

clean:         ## Remove the demo results (keeps downloads); delete build/ to remove everything
	rm -rf $(ROOT)/results $(ROOT)/data/full_np $(ROOT)/data/derived
