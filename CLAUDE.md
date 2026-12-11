# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## What this is

Coreopsis is the **federated** component of a three-library modeling ecosystem
for training generative event models (GEMs) on tokenized electronic health
records (EHRs):

- ☕️ [cocoa](https://github.com/bbj-lab/cocoa) — configurable collation &
  tokenization
- 🦜 [cotorra](https://github.com/bbj-lab/cotorra) — configurable (non-federated)
  training & inference
- 🌼 coreopsis — _this library_, federated training via
  [Flower](https://flower.ai)

Coreopsis is thin: it wires cotorra's `Trainer` into Flower's client/server apps
and defers all model, collation, tokenization, and scoring logic to cocoa and
cotorra. When debugging model behavior, the code you need is usually in the
sibling `../cotorra` / `../cocoa` checkouts, not here.

Differential privacy (`TrainerDP`, server-side fixed clipping) was supported
through commit `042f7d2` and removed in `363e5f7`; `cotorra.trainer_dp` still
exists upstream but coreopsis no longer touches it.

## Environment

- `.venv` in the repo root holds the virtualenv, made by `uv sync` from
  `uv.lock`, with the package installed **editable**. Activate with
  `. .venv/bin/activate`. The venv is uv-made and has no `pip` of its own, so a
  bare `pip` after activating falls through to whatever `pip` is on `PATH`.
- `cocoa-tokenizer` and `cotorra` come from the sibling checkouts `../cocoa` and
  `../cotorra`, installed editable via `[tool.uv.sources]` in `pyproject.toml`,
  so the three repos must sit side by side. Only uv reads that table; plain
  `pip install -e .` ignores it and pulls the PyPI releases, whose `typer>=0.26`
  conflicts with Flower 1.18's `typer<0.13`. That same `typer<0.13`, with
  `click<8.2`, holds `huggingface_hub` at 1.13 and so `transformers` at 5.17,
  which still clears cotorra's `>=5.5.4`. `clifpy` is pinned to `2.1.0`. The
  local `.venv` can drift from all of this — check `uv pip list` before chalking
  odd behavior up to a code change.
- `uv sync` installs the lock exactly. On Linux its torch 2.15.0 is PyPI's CUDA
  13.2 build, which needs an NVIDIA driver ≥ 580. The fallback,
  `uv pip install -e . --torch-backend cu128`, resolves outside the lock and
  stops at torch 2.11.0, the newest cu128 build. On a login node, name the
  backend: `auto` finds no GPU there and picks CPU builds.
- The lock records each sibling's whole `requires-dist`, extras included. Any
  change to `../cocoa`'s or `../cotorra`'s dependencies, even to an extra
  coreopsis never installs, makes `uv sync --locked` fail, and plain `uv sync`
  rewrite `uv.lock`, until `uv lock` is rerun and committed. uv 0.13 catches
  this; 0.9.5 (randi's) doesn't.

## Common commands

```bash
# format + lint (ruff, line-length 88, rules E/F/I, E731 ignored)
ruff format .
ruff check . --fix

# run federated training (the primary entrypoint; wraps `flwr run`)
coreopsis run .                    # default federation ("standard")
coreopsis run . local              # named federation; cpu-only, for smoke tests
coreopsis run . standard --stream \
  --run-config "'num-server-rounds'=10 'datasets'='[\"mimic-icu-3.0.0\"]'" \
  --federation-config "options.num-supernodes=1"   # one supernode per dataset
```

Nothing is printed while a run proceeds unless `--stream` is passed.

There is no test suite. `coreopsis` is a passthrough wrapper around the Flower
CLI (`build`, `install`, `log`, `ls`, `run`, `stop`, …) with a custom help
string; all subcommands are Flower's.

## Configuration lives in two places

1. **`pyproject.toml`** `[tool.flwr.app.config]` — top-level federated run
   parameters: `datasets` (JSON array, one client partition per entry),
   `fed-strategy` (`FedAvg`/`FedAvgM`/`FedAdam`), `num-server-rounds`, and the
   `processed-data-dir` / `output-home` / `training-config` paths. Federations
   (`local`/`minimal`/`standard`) under `[tool.flwr.federations]` set supernode
   count and CPU/GPU resources (`minimal` and `standard` are currently identical;
   `local` is the cpu-only one). Override any of these at the CLI with
   `--run-config` / `--federation-config`. RUNME does not read the `datasets`
   table: it globs `data-raw/*-icu-3.0.0` and passes that list (and a matching
   `num-supernodes`) through `run_federated.sh`, so the table only governs runs
   launched by hand. Two things that bite: `options.num-supernodes` must equal
   `len(datasets)`, and nothing checks it — clients index into that list by
   `partition-id`, so too few supernodes silently drops the trailing datasets and
   too many raises `IndexError`; and the server initializes from the **last**
   entry, while RUNME learns the tokenizer from `ref` (`mimic-icu-3.0.0`).
   `server_app.py` also reads `fraction-fit` / `fraction-evaluate` from the run
   config, but neither is declared in the table, so both stay at their `1.0`
   default until you add them there.
2. **`src/coreopsis/config/*.yaml`** — the cotorra/cocoa configs (`collation`,
   `tokenization`, `winnowing`, `training`, `extraction`, `scoring`). There is a
   single training config, `training.yaml`, used both by the per-dataset
   `cotorra train` runs and by federated runs (it is the `pyproject.toml`
   default, and `run_federated.sh` passes it explicitly). It defines a small
   Llama-3.2-1B–derived model (hidden size 1024, 9 layers, 8 heads,
   `max_seq_len` 4096) plus HF `training_args`, and sets `custom_loss: false`.
   - `n_epochs: 10` is cotorra's, not hf's: the `Loader` repeats the training
     split that many times before shuffling and packing it, while hf's
     `num_train_epochs` stays 1. One `train()` call is therefore ten passes.
   - It evaluates every 1/10th of training but saves no checkpoints
     (`save_strategy: "no"`, quoted because OmegaConf reads YAML 1.1, where a
     bare `no` is false). hf allows `load_best_model_at_end` only with
     checkpoints, so it is off: `cotorra train`/`tune` save the final weights as
     `mdl-cotorra`, and federated clients return their final weights. Optuna
     scores a trial by its **last** evaluation either way, since hf overwrites
     the objective at each one. Until 2026-12-11 it saved every 1/10th and loaded
     the best checkpoint by `eval_loss`; federated clients then wrote their
     `checkpoint-<step>` dirs into the shared `output-home`, where concurrent
     clients' could collide.
   - Under transformers 5, `from_config` takes its dtype from the base
     `meta-llama/Llama-3.2-1B` config, so the model is built and trained in
     **bf16** (weights and optimizer state; `bf16` mixed precision stays
     commented out), whereas transformers 4.45 built it in fp32. Runs from before
     the bump are not numerically like-for-like; `dtype: float32` under
     `model_args` restores fp32.

   In cotorra, `time_based_rope` is toggled by the mere **presence** of the key
   (see `Trainer.collate_fn` / `Extractor.collate_fn`). `training.yaml` and
   `extraction.yaml` both set it, with the same `sec_per_pos_id: 300`, so current
   models train and extract with matching time-derived position ids. It entered
   `training.yaml` in `d3e3a30`; models trained before that used plain sequential
   ids, so extracting them with this `extraction.yaml` is a train/extract
   mismatch worth confirming before interpreting a result.

## Architecture

Flower runs a simulation with one **server** and N **clients** (one per dataset
in `datasets`).

- [src/coreopsis/server_app.py](src/coreopsis/server_app.py) — `server_fn` builds
  the initial model via cotorra's `Trainer.model_init()` (on the **last** dataset
  in `datasets`) and selects a `Save*` strategy by name. `FedAvgM` additionally
  gets a hardcoded `server_learning_rate=1.0` / `server_momentum=0.5`.
- [src/coreopsis/client_app.py](src/coreopsis/client_app.py) — `FlowerClient`
  wraps a cotorra `Trainer`; the client picks its dataset by indexing `datasets`
  with `node_config["partition-id"]`. **A fresh client is created every round.**
  Each round applies a cosine-decayed learning rate and trains on a single
  **shard** of the (`n_epochs`-fold repeated) training set
  (`num_shards = num-server-rounds`, `index = round-1`), so the loader's passes
  over the data are spread across all rounds. Because the `Trainer` is rebuilt
  each round, the decay multiplies the config's `learning_rate` rather than
  compounding. Both `fit` and `evaluate` end in a `finally: self._release()`,
  which is **load-bearing**, not hygiene. cotorra hands hf's `Trainer` its own
  bound `collate_fn`/`model_init` as `data_collator`/`model_init`, so the two
  objects hold each other and refcounting alone never frees the model hf put on
  the GPU; the GPU fills up within a round or two if that cycle survives. With
  accelerate < 1.5 there was a second retainer: `GradientState` keeps
  `_shared_state` on the **class**, and `train()` left this round's dataloader
  (whose collate_fn is that same bound method) in its `dataloader_references`, so
  a process-global pinned weights, grads, and optimizer state, ~1.3 GB per
  client. From 1.5 on (now the floor) those references are weakrefs and
  `active_dataloader` is a read-only property derived from them. Assigning to it
  raises, and because `_release` runs in a `finally`, the exception replaces the
  round's result — the old `gs.active_dataloader = None` did exactly that until
  it was removed. `_release` still calls `accelerator.free_memory()` and resets
  `dataloader_references`, which now only drops dead weakrefs.

  One `ClientAppActor` serves **every** client whenever
  `client-resources.num-gpus` is the whole device (Ray can then schedule only one
  actor), so all datasets × both fit and evaluate share one process and one
  allocator. `_release` logs `released <id> (pid=N), X.XX GiB still allocated`;
  that number should stay flat near zero, and a climbing one means a new
  retainer. Verified by driving several trainers back to back on CPU and counting
  live `LlamaForCausalLM` objects after each (re-checked on accelerate 1.16 /
  transformers 5.17, where the count stays at zero even without the
  `GradientState` reset) — the reference graph is device-independent, so this is
  testable without a GPU. `server_fn` breaks the same cycle after `model_init()`.

- [src/coreopsis/save_model_strategy.py](src/coreopsis/save_model_strategy.py) —
  `SaveModelMixin` composes with any Flower strategy to snapshot the aggregated
  model after each round, yielding `SaveFedAvg`/`SaveFedAvgM`/`SaveFedAdam`
  (looked up as `Save{fed-strategy}` in the server). Snapshots land in
  `output-home/coreopsis-round-<N>` as HF `save_pretrained` dirs; that name is
  what RUNME's (currently commented-out) scoring loop consumes as `--model-home`.
- [src/coreopsis/task.py](src/coreopsis/task.py) — weight (de)serialization
  to/from numpy (`get_weights`/`set_weights`; weights travel as float32, since
  numpy has no bf16) and `unpack_context` (resolves config/data/output paths from
  the Flower `Context`).

## End-to-end pipeline

[RUNME.sh](RUNME.sh) is the full driver run on the cluster (SLURM, plus GNU
`parallel`); it is the source of truth for how data flows through the ecosystem.
It is a transcript, not an idempotent script — the `sbatch` steps fan out
asynchronously, so the later stages assume the earlier jobs have finished. The
live steps are:

1. `recipes/preprocessing.py` carves the ICU cohort out of `data-raw/<h>-3.0.0`
   for `mimic`, `ucmc`, `nu`, `rush`, and `eicu`: each patient's first
   hospitalization at age ≥18, ≥24h long, with an ICU stay starting in the first
   24h. NU and eICU are split by the hospital of that first ICU stay, keeping
   hospitals with ≥1000 patients, into `data-raw/<hospital>-icu-3.0.0`
   (`nu_<hosp>`, `eicu-<id>`); the others go to `data-raw/<h>-icu-3.0.0`.
2. RUNME globs `data-raw/*-icu-3.0.0` for its dataset list, then `cocoa collate`
   → `cocoa tokenize` (tokenizer learned on `ref=mimic-icu-3.0.0`, applied to the
   rest) → `cocoa winnow` → `cocoa combine-datasets` (builds
   `processed/all-icu-3.0.0`). `winnowing.yaml` sets a 24h `threshold` and a 24h
   `horizon_after_threshold_s`, so the task is "from the first day, predict what
   happens in the next"; the `*_past` / `*_future` columns in
   `*_for_inference.parquet` are that split.
3. `cotorra train` on each dataset plus `all-icu-3.0.0` (SLURM,
   [recipes/run_training.sh](recipes/run_training.sh), `training.yaml` →
   `output/<dataset>/`).
4. One federated run over all the globbed datasets, FedAvg for 30 rounds (SLURM,
   [recipes/run_federated.sh](recipes/run_federated.sh): 4 GPUs, one per client,
   `num-supernodes` = number of datasets → `output/c-fedavg30/`).
5. `recipes/demographics.py`, which reads the dataset list from `dsets_csv` in
   the environment.

Everything after that is commented out: the round and strategy ablations, the
`cotorra extract` → `cotorra rep-based-score --estimator logistic-CV` loop, and
`baselines` → `postprocessing` → `tokenwise` → `plotting` → `analyze-site-data`.
Those still target the earlier three-site experiment (`mimic-icu`, `ucmc-icu`,
`nu-icu`), and expect models the current RUNME does not produce: `c-<ds>`,
`c-<ds>-NNN` data-fraction sweeps, `cxxx-<ds>-005` (`GEM-*`) runs,
`c-fedavg{1,5,10,50}`, `c-fed{avgm,adam}10`, and the leave-one-site-out
`c-fedavg10-{mc,mn,cn}`. `demographics.py` also still uses the pre-v3 names `all`
and `ucmc-icu`, which have no `processed/` dirs under v3 naming, so it needs
updating before it can finish.

`postprocessing.py` writes one bootstrap-CI table per experiment as
`{exp}-{roc,pr}.csv`, where `{exp}` is `tkwz` (per-token), `xfer` (cross-site
transfer), `mthd` (fed strategy), `rnds` (round sweep), or `frac` (data-fraction
sweep plus the leave-one-site-out fed models), and prints LaTeX versions; the CI
cells are numpy `[lo hi]` strings, and the point estimates in the tables and
figures are CI midpoints. `baselines.py` writes the LR/LGBM baselines over token
presence/counts as `bl-*.csv`, `tokenwise.py` combines those with `tkwz` into
`{metric}-by-token.csv`, and `plotting.py` makes plotly PDFs. The evaluated
outcomes are the tokenizer-vocabulary tokens matching `tokens_of_interest` in
`scoring.yaml` (12 patterns: `RESP//imv`, `DSCG//expired`, and ten
`LABEL//*_init`).

`recipes/` scripts are one-off analysis/plotting utilities, not part of the
installed package. All of them read and write the cluster share directly
(`/gpfs/data` on `cri*` nodes, else `/mnt`, + `bbj-lab/users/burkh4rt`), not the
repo's symlinks, except `time-of-outcome.py`, which works out of `~/Downloads`
and isn't referenced by RUNME. `baselines.py`, `postprocessing.py`, and
`demographics.py` take their dataset list from the `dsets_csv` environment
variable RUNME exports.

## Conventions

- Data directories (`data-raw/`, `processed/`, `output/`, `logs/`, `wandb/`) are
  typically symlinks to shared cluster storage; create `logs/` before running.
  `.gitignore` covers `processed/`, `output/`, and `wandb/` but **not**
  `data-raw/` or `logs/` (only `*.log`, so the SLURM `*.stdout` files are
  untracked-but-visible).
- Weights & Biases logging is currently **off**: `training.yaml` sets
  `report_to: none`. Both SLURM scripts carry an `export WANDB_MODE=offline`, but
  commented out. The project name to use when re-enabling it is `coreopsis`
  (already set under `wandb:` in `training.yaml`).
- Both SLURM scripts also have `export HF_HUB_OFFLINE=1` commented out, so
  compute nodes fetch the `meta-llama/Llama-3.2-1B` config the model derives from
  from the Hub unless it is cached. That repo is gated, so a node needs either an
  HF token or a cached copy; on nodes without network access, uncomment the
  export and make sure the config is in the local HF cache.
- yaml/markdown formatting via prettier (`.prettierrc.toml`; prose wraps at 81
  columns, `proseWrap = "always"`, but yaml at 100), and toml via tombi's VS Code
  extension (`[tool.tombi]` in `pyproject.toml`; `tombi format`, on PyPI, does
  the same in the repo). tombi sorts keys only where a schema asks, and
  `[tool.tombi.schema]` turns schemas off, so keep a table's keys alphabetical by
  hand. Editor defaults live in `.vscode/settings.json`.
