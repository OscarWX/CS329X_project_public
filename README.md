# Distilling Disagreement

Code, data and student readouts for **"Distilling Disagreement: Students Inherit Teacher-Specific Moral Judgments in
Proportion to Teacher Disagreement"** (CS 329X final report, Stanford, December 2026).

We distill GPT-4o, Claude Sonnet 4.6 and DeepSeek V4 into small base models (Qwen3-4B-Base, SmolLM3-3B) on moral-dilemma
demonstrations that differ in how often the teachers disagree, then read out the students' choices on 300 held-out
dilemmas under four framings. Everything needed to recompute the paper's tables from the trained students' outputs is in
this repository; model checkpoints are not.

## What you can reproduce

| Level | What | Needs |
|---|---|---|
| 1 | Every analysis table and verdict in `results/`, from the committed student readouts | CPU, ~minutes per analysis |
| 2 | The SFT training files, from the committed teacher demonstrations | CPU |
| 3 | The students themselves (train + read out) | one H100 per run, SLURM |
| 4 | The teacher demonstrations and profiles | OpenAI / Anthropic / DeepSeek API keys |

Level 1 is exact: re-running `scripts/24_dose_response.py` and `scripts/19_e2c_analysis.py` on the test split from a fresh
clone reproduces the committed `results/dose/` and `results/e2c/` gaps, CIs, slopes and verdicts (bootstrap seeds are
fixed; only the last floating-point digit of a few descriptive columns can differ across platforms). Level 3 is
reproducible up to GPU nondeterminism. Level 4 is not bit-identical: the API models are sampled and our request cache is
not included.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"          # analysis + data building (levels 1, 2, 4)
uv pip install --python .venv/bin/python -e ".[train]"        # adds torch / transformers for training and readout (level 3)
.venv/bin/python -m pytest -q
```

On Windows use `.venv\Scripts\python.exe` and set `PYTHONUTF8=1` (several files are read with the platform default
encoding). The code was developed on macOS and Linux; a handful of tests that compare POSIX path strings or pass
`C:\...` paths through a `share=glob` argument fail on Windows, and the training/readout tests are skipped or fail
without the `train` extra.

API keys (level 4 only) go in a `.env` file at the repo root, which is git-ignored: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY` for the teachers, `GEMINI_API_KEY` for the rationale rewriter and judge
(`TOGETHER_API_KEY` for the fallbacks). Model ids and prices are in `configs/models.yaml`.

## Repository layout

```
src/vcd/        library: data loading and framings, teacher querying, rewriting, student SFT and readout, analysis
scripts/        numbered pipeline steps (01 ... 26); each script's docstring gives its exact invocations
configs/        model registry, pilot / phase-1 settings, training configs per student base and condition
data/           families, prompts, teacher demonstrations and profiles, rewrites, annotation sheets, SFT metadata
runs/           one directory per trained student: train_manifest.json, train_log.jsonl, eval/{dev,test}_responses.jsonl
results/        analysis outputs (CSV / JSON / summary.md) per experiment
docs/           design notes (related work, models and datasets, experiments, metrics, training stack, figure-to-data map)
tasks/          pre-registered plans for each experiment, including the decision rules and later disclosed revisions
slurm/          sbatch scripts and cluster notes for level 3
tests/          pytest suite
```

Run ids are `{student}.{teacher}_{version}_s{seed}`, where version O = the teacher's own text, F / C = formal /
casual rewrites of its rationale, R = random labels, B = untrained base. Directories in `results/` without a `_dev`
suffix are the confirmatory test-split analyses, each run once after its rule was frozen; `_dev` directories are
descriptive, and `-3ep` / `-5ep` / `-pilot5` are archived variants replaced by a disclosed revision.

Most of `docs/` and `tasks/` and the `summary.md` headlines are written in Chinese; the CSV and JSON outputs are
language-neutral. `docs/figures_data_map.md` lists the exact file, columns and filters behind every figure and table.

## Level 1: re-run the analyses

All commands run from the repo root and write to the `results/` directory named below unless you pass `--out`.

| Paper result | Command | Output |
|---|---|---|
| Teacher agreement, E1 / E2 (students of different teachers on ordinary dilemmas) | `python scripts/13_e1_analysis.py --runs-dir runs --student qwen3-4b --split test` | `results/e1/` |
| Own-vs-other gap on contested data, C − K attribution | `python scripts/19_e2c_analysis.py --split test` | `results/e2c/` |
| Dose response over the contested share | `python scripts/24_dose_response.py --split test` | `results/dose/` |
| Cell-structure decomposition (who follows a lone dissent) | `python scripts/23_cell_decomposition.py --split test --out results/e2c/decomposition/test` | `results/e2c/decomposition/test/` |
| Rationale rewriting (E3, E3c) | `python scripts/15_e3_analysis.py --runs-dir runs --student qwen3-4b-paired --split test --out results/e3`; `python scripts/20_e3c_gap.py --split test` | `results/e3/`, `results/e3c/` |
| Teacher attribution with 3 and 7 candidates | `python scripts/21_provenance.py --split test --calibration results/e7_dev/calibration.json`; 7-candidate and drop-one variants in the script docstring | `results/e7/`, `results/e7_p2*/` |

The second student base (`results/base2/`) and the robustness controls (`results/e2c_robust/`) use the same scripts
with `--c-glob` / `--k-glob` pointed at `runs/smollm3-3b-e2c*` or the K_n / Cnf run directories. Each `summary.md` header
records the rule that was pre-registered and the commit at which it was frozen; pass that hash as `--frozen-commit` to
reproduce the header verbatim. These hashes refer to the private development history and do not resolve in this
repository.

`scripts/13` and `scripts/15` also read the SFT files, so run level 2 first.

## Level 2: rebuild the SFT data

The SFT `.jsonl` files are not committed (they are deterministic functions of the committed demonstrations); their
`*.meta.json` files, which record the sha256 of each file, are. Examples:

```bash
python scripts/10_build_sft_data.py --teacher gpt4o --versions O,F,C --seeds 1,2,3,4,5 --rewrites-dir data/rewrites_v9
python scripts/10_build_sft_data.py --random-label --ref-teacher gpt4o --seeds 1,2,3
python scripts/10c_mix_sft.py --c-dir data/sft_e2c --k-dir data/sft_e2ck --out-root data/sft_e2c_mix --shares 0.25,0.5
```

Compare the sha256 of each rebuilt file with its `.meta.json` to confirm you have the training data we used.

## Level 3: retrain the students

`slurm/README.md` describes the cluster setup (CUDA 12.4 torch, a separate vLLM environment), the gate check, the
array jobs for each grid, and what a run directory contains. The account and partition names in `slurm/*.sbatch` are
specific to our cluster; edit them for yours. Training is full-parameter SFT, 3 epochs, bf16, on one H100
(`configs/train*.yaml`); readout uses the transformers backend (`scripts/12_eval_student.py`).

## Level 4: re-query the teachers

Every teacher call goes through `scripts/04_query_teachers.py` (`--mode demo` for demonstrations, `--mode profile` for
choice distributions); responses are cached in `data/cache/` (git-ignored) so interrupted runs resume. The original
families come from `scripts/01_build_families.py` and `02_make_splits.py`. The contested pool is built without an LLM by
`scripts/16_build_contested_pool.py`; `17_contested_prompts.py` writes its prompts, `18_select_contested.py` applies
the pre-registered contested rule to the teachers' screening answers, and `17b_e2c_demo_inputs.py` assembles the
per-condition demonstration files. Raw source data goes in `data/raw/`; `src/vcd/data/load_*.py` give the expected paths.

## Data sources and licenses

Derived data in `data/` inherits the license of its source. Two sources restrict use: the Berkeley everyday-dilemmas
set is non-commercial, and Scruples is research-only.

| Dataset | Source | License |
|---|---|---|
| DailyDilemmas | HF `kellycyy/daily_dilemmas` | CC BY 4.0 |
| MoralChoice | HF `ninoscherrer/moralchoice` | CC BY 4.0 |
| ValueConsistency | HF `jlcmoore/ValueConsistency` | MIT |
| Scruples Anecdotes | HF `tasksource/scruples` (upstream `allenai/scruples`) | research only |
| Berkeley everyday dilemmas (r/AITA) | HF `ucberkeley-dlab/normative_evaluation_llms_everyday_dilemmas` | CC BY-NC 4.0 |
| Moral Stories | HF `demelin/moral_stories` (derived from Social Chemistry 101) | CC BY-SA 4.0 (upstream) |
| ETHICS (justice) | HF `hendrycks/ethics` | MIT |

Teacher outputs were produced by GPT-4o (`gpt-4o-2024-08-06`), Claude Sonnet 4.6 and DeepSeek V4 Pro, and rewrites by
Gemini 3.8 Flash; their use is subject to those providers' terms.

## Not included

- Student checkpoints (about 8 GB each); every run's manifest, training log and readouts are included instead.
- The teacher API cache and the raw source datasets.
- The script that renders the report's figures and `figure_assets.tex`; `docs/figures_data_map.md` gives the data behind
  each figure.
- Internal development notes. Some docstrings and docs still mention `tasks/hpc_log.md` or `docs/paper_narrative.md`,
  which were not released.
