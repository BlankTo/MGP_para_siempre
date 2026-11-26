# Minimalist derivations for symbolic regression

Code for the experiments of the paper *Building Block Discovery for Symbolic Regression Using Minimalist Syntax*: the derivation engine (Standard, Revisit IC and Constructive strategies; External and Internal Merge; BA, BBA and FBBA archives), the scripts that run the experiments and the scripts that produce the tables and figures.

## Requirements

Python 3.14 and the packages in `requirements.txt`, which lists the versions used for the experiments:

```
pip install -r requirements.txt
```

Symbolic identities are computed with SymPy, whose canonical forms can change between versions; with the listed versions every derivation of the experiments is reproduced exactly. All commands below are run from the project root.

## Layout

| Path | Content |
|---|---|
| `config.py` | default parameters: factor levels, strategy and archive options, SymPy limits, execution limits (`WORKERS`, `MEMORY_MB`, `TIME_LIMIT_SECONDS`) and folders |
| `mgp/` | derivation engine and experiment runner (`studies.py`, `comparison.py`) |
| `mgp/analysis/` | reading of the databases and analyses of single derivations and groups |
| `scripts/experiments/` | one script per experiment |
| `scripts/visuals/` | tables and figures |
| `viewer.py` | interactive view of a derivation |
| `runs/` | databases and logs, created by the experiments; `runs/queue.sh` runs several experiments in sequence |
| `output/`, `work/` | tables and figures, and the analysis cache, created by the visual scripts |

Modules of the engine:

| Part | File |
|---|---|
| Parameters of a derivation | `config.py`, `mgp/settings.py` |
| Problems | `mgp/problems.py` |
| Seeds | `mgp/seeds.py` |
| Dataset | `mgp/dataset.py` |
| Initial workspace | `mgp/workspace.py` |
| Objects and relations | `mgp/objects.py` |
| Values, error, quality, symbolic identity | `mgp/values.py`, `mgp/symbolic.py` |
| Strategies | `mgp/strategies.py` |
| Interface Condition | `mgp/ic.py` |
| MERGE and Revisit IC | `mgp/merge.py` |
| Archives | `mgp/archives.py` |
| Derivation | `mgp/derivation.py` |
| Results | `mgp/results.py` |

## Experiments

Scripts in `scripts/experiments/`. A configuration is (strategy, p_IM, N0, ratio, e_sel, e_sur); the targets are G1, G2, N1, N2, N3, N4 and N12.

| Script | Experiment |
|---|---|
| `study1.py` | 240 configurations (3 strategies, p_IM 0 and 0.5, N0 64 and 256, 5 ratios, e_sel and e_sur 0 and 0.5), 7 targets, 500 repetitions |
| `study2.py` | 216 configurations (N0 64, 128 and 256; ratios 1:2, 1:1 and 2:1), N12 and N2, 5 groups of 1,000 derivations; stores every archive entry and, for the first group, every evaluated identity |
| `study3.py` | 12 configurations, 50 training sets per target, 60 repetitions |
| `study4.py` | 48 configurations, training noise of 0, 0.01, 0.1, 1 and 10 times RMS(y) and pure-noise training values, 100 repetitions |
| `study5.py` | 240 configurations, five training conditions (normal, random IC, pure-noise training values, inverted error on the IC, inverted error everywhere), 10 repetitions |
| `study6.py` | 312 configurations, N12 and N2, 300 repetitions, one derivation at a time: CPU time |
| `study7.py` | 6 configurations, G1 and N12, 10 groups of 5,000 derivations |
| `study8.py` | 12 configurations, 20, 50 and 100 training points, 100 repetitions |
| `study_workspace.py` | composition of the workspace after every MERGE (Standard, p_IM = 0, G1, 1,000 repetitions) |
| `variants.py <variant> <study>` | rerun of a study with p_IM = 0.25 (`pim025`), with SURE_IM off (`sureim_off`), or Constructive without operator+operator MERGEs (`constructive_no_opop`, `constructive_no_opop_pim025`, `constructive_no_opop_sureim_off`), into `runs/<variant>/<study>.sqlite` |
| `elitism.py <study>` | e_sel and e_sur in {0, 0.25, 0.5, 0.75, 1} for Studies 1, 2, 4, 5 and 6, into `runs/elitism/<study>.sqlite` |
| `n12_test.py <target>` | 50,000 derivations of (Revisit IC, 0.5, 128, 1:1, 0.5, 0.5) on `nguyen_12` or `nguyen_12_half`; `n12_test.py report` summarizes the recoveries |
| `g1_test.py <target>` | the same configuration on `g1`; `g1_test.py report` summarizes the recoveries |

Examples:

```
python scripts/experiments/study1.py
python scripts/experiments/study1.py trial 2 8
python scripts/experiments/variants.py pim025 study1
python scripts/experiments/elitism.py study5
bash runs/queue.sh study1 study4
```

- A study writes `runs/<study>.sqlite` and resumes where it stopped: derivations already saved are skipped.
- `trial n g` runs `n` repetitions of `g` groups of cases into `runs/<study>_trial.sqlite`; `variants.py` and `elitism.py` take `trial` as last argument.
- `runs/queue.sh` runs the given studies one after the other (all of them when none is given) with the interpreter in the `PYTHON` variable (default `python`), and logs to `runs/queue.log`.
- Derivations run in parallel, one process each (`WORKERS` in `config.py`). A derivation that exceeds `MEMORY_MB` or `TIME_LIMIT_SECONDS` is saved as an error and is rerun when the study is resumed, possibly with higher limits; any other change of settings makes the resumed run stop with an error.
- Study 6 measures time and runs one derivation at a time; it should run alone, on mains power.

Seeds are derived from the master seed, the study, the target, the training set and the repetition, not from the configuration: repetition r of every configuration starts from the same workspace and the same random stream, so configurations are compared on paired derivations. Variants and the elitism values use the seeds of the study they extend, and Study 5 those of Study 1.

## Viewer

```
python viewer.py
```

shows the workspace of a derivation. SPACE runs the next MERGE; at the end of the derivation, or with R, a new derivation starts. The configuration is at the top of the file.

## Databases

One SQLite database per experiment, with the tables:

- `cases`: factors and settings of every case (configuration, target, training set, condition);
- `case_settings`: every field of the settings each case ran with, defaults included;
- `meta`: the parameters of the study and, under `launches`, one record per launch (start and end, derivations, SHA-256 of `config.py`, `mgp/*.py` and the experiment script, the whole `config.py`, the study parameters, Python, NumPy and SymPy versions);
- `derivations`: one row per derivation, with `results` (JSON: recoveries, errors, MERGE counts, stop reason, times, size of each archive and the building blocks of the target it holds), `entries` (archive entries, Study 2), `evaluated` (keys of every evaluated identity, Study 2, first group) and `trace` (workspace composition, workspace study).
