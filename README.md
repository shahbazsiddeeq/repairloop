# Artifact: Hidden Faults Despite Passing Tests: An Empirical Study of Iterative LLM Code Repair

This package accompanies the paper "Hidden Faults Despite Passing Tests: An Empirical Study of Iterative LLM Code Repair" by Shahbaz Siddeeq, Muhammad Waseem, Jussi Rasku, Mika Saari, and Pekka Abrahamsson (Tampere University, Finland), accepted at SANER 2027, Agentic AI for Software Engineering track. `CITATION.cff` gives the citation. The archived copy of this package and of the dataset is at https://doi.org/10.5281/zenodo.25084349. The experimental dataset as an Excel workbook and CSV files is in the companion repository https://github.com/shahbazsiddeeq/repairloop-dataset. The package contains the
complete harness (`repairloop`), the frozen test splits, every run store with
per-turn feedback text and prompt hashes, every audit output the paper cites,
the pre-registration records, and the scripts that regenerate each reported
number. `MANIFEST.json` lists the SHA-256 of every file and the trajectory
count of every run store; it is the authoritative inventory of this package.

The study: a controlled experiment that separates two factors prior work on
iterative LLM code repair bundles, the *feedback channel* (what the model is
told about its last attempt) and the *acceptance policy* (whether the loop keeps
that attempt), in a 2x2 factorial plus a no-signal control, run for a fixed
horizon of K=5 turns from one shared turn-0 program per (task, model) cell,
and graded against a hidden half of each task's test suite that the model never
sees. The package also holds the six corrected-harness rerun stores (decisions
D36 to D38) that re-test the static-feedback and gate contrasts after two
harness defects found in review were fixed, and the two later five-arm
corrected reruns `corrected-sat` and `corrected-ep` (D44, no freeze record); the original stores are the
implemented-pipeline result and the reruns are the reference for the corrected
pipeline (Section 9).

## 1. Contents

| Path | What it holds |
|---|---|
| `src/repairloop/` | The harness: benchmark adapters (`substrates/`), arm registry and loop driver (`loop/`), feedback formatters (`feedback/`), offline grading and static analysis (`grading/`), the append-only run store (`store/`), environment provenance (`util/`), outcome definitions (`analysis/`). |
| `scripts/` | Everything that fetched data, built splits, ran audits, ran the experiment, and analysed it. Each script's docstring states its purpose and usage. |
| `tests/` | Invariant tests: split disjointness, the no-leak guards, the gate, the extractor, the harness flags, the store's corruption handling, the analysis scripts. |
| `configs/` | Run configurations. `final.json` is the main experiment's. |
| `data/splits/` | The frozen visible/hidden splits, one JSON per substrate: rule, statistics, recorded exclusions with reasons, per-task fingerprints. |
| `data/audit/` | Every audit and analysis output: reference audits, mutation audits, overlap report, prescreen strata, analysis JSONs behind every table, prompt-leak audit inputs, serving-path checks, probe results, stopping-policy simulation, split-sensitivity analysis. |
| `data/upstream_digests.json` | SHA-256 pins of the four upstream benchmark releases. The releases themselves are not redistributed (Section 3). |
| `runs/` | One JSONL store per run id (one trajectory per line) plus `<run id>.manifest.json` (config, models, provider pinning, wording and harness settings, analyser versions, every grading-interpreter package). Section 7 lists every store. |
| `runs/serving-path-check/` | The 570 frontier-model trajectories served through a second vendor. Kept apart so they can never be pooled with the main run; used only for the serving-path check. |
| `prereg/` | The pre-registration rows of the project decision log, extracted verbatim by row id (D3, D21, D24, D29, D32, D36, D37), with dates. |
| `LICENSE`, `LICENSES/`, `LICENSING.md`, `NOTICE.md` | Apache-2.0 for the harness; the upstream licence texts; the per-source licence audit; the attribution notices required for derived material. |
| `docs/study_overview.png` | The study overview figure with the final counts (15,871 trajectories over the main run, the replication, the three probes, the randomized A/B rerun, the six reruns and the two five-arm corrected reruns; 79,355 audited prompts). |
| `MANIFEST.json` | SHA-256 and size of every file; per-store trajectory counts, arm and model composition; the copy-time redactions applied when the package was assembled. |

If the stores are shipped compressed (`runs/**/*.jsonl.gz`, done when a
hosting service limits file size), decompress them once before running any
script: `gunzip runs/*.jsonl.gz runs/serving-path-check/*.jsonl.gz`.
`MANIFEST.json` records the SHA-256 of both the compressed and the
decompressed file.

Paths that are deliberately absent: the upstream benchmark files
(`data/upstream/`, re-fetchable and pinned by digest), the static-analysis
result cache (`data/quality-cache/`, a compute cache whose scientifically
relevant content, the findings text shown to the model, is stored per turn in
the run logs as `feedback_text`), and environment files with credentials.

## 2. Setting up the two environments

Two Python environments are required and they are not interchangeable. The
*driver* environment runs the loop, the audits that do not execute benchmark
code, and every analysis. The *grading* environment executes candidate
programs against benchmark tests and decides every pass/fail; it holds
2024-era library versions because the benchmark reference solutions were
written against those, and it is fully locked.

```bash
# Driver environment (analysis, prompt audit, loop driver)
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest             # invariant tests; no PYTHONPATH needed
```

```bash
# Grading environment: a NATIVE arm64 Python 3.12 on Apple Silicon.
# A bare `python3.12` may resolve to an x86_64 build; under Rosetta the
# grading interpreter is slower everywhere and the x86_64 TensorFlow wheel
# aborts on import. Verify the architecture after creating the venv.
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv-grade
./.venv-grade/bin/pip install -r requirements-grade.lock
./.venv-grade/bin/python -c "import platform; print(platform.machine())"   # arm64
brew install tesseract                   # a few BigCodeBench tasks shell out to it
```

`requirements-grade.lock` is the exact resolution that produced every graded
result (138 packages). `requirements-grade.txt` with `constraints-grade.txt`
states the intent behind it; if you must resolve afresh, install in a single
pip transaction with the constraints file, as its header explains. On Linux
the same lock applies with a native x86_64 or aarch64 Python 3.12.

Every run manifest records the driver commit, whether the tree was clean, the
analyser versions (flake8 7.3.0 with pycodestyle 2.14.0, pyflakes 3.4.0 and
mccabe 0.7.0; radon 6.0.1; bandit 1.9.4) and all grading-interpreter package
versions probed from that interpreter, so any environment you build can be
compared with the one that produced a store.

Model calls need two keys in a `.env` file at the package root
(`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`); nothing in Sections 3 to 5 needs
them, and the analysis reproduces from the stores alone.

## 3. Fetching the upstream benchmark data

```bash
./.venv/bin/python scripts/fetch_upstream.py
```

This downloads BigCodeBench v0.1.4 (Full and Hard), HumanEval+ v0.1.10 and
MBPP+ v0.2.0 from their canonical release URLs into `data/upstream/` and
verifies each file against `data/upstream_digests.json`. A digest mismatch is
reported as a failure: a silent upstream revision would change the tasks
being graded. The upstream files are needed by the prompt-leak audit, the
split rebuild, the reference and mutation audits, and any new run; they are
not needed by the analysis scripts, which read only the run stores.

## 4. Regenerating the paper's numbers

All commands run in the driver environment from the package root. Each writes
its result under `data/audit/` and prints it; the shipped files there are the
outputs that were produced for the paper, so a regenerated file can be diffed
against the shipped one.

**Table II (the four pre-registered contrasts, main run, by stratum).**

```bash
./.venv/bin/python scripts/analyse.py --run main --strata by-stratum
#   -> data/audit/analysis_main_hidden_all_passed_by-stratum.json
./.venv/bin/python scripts/analyse.py --run main --strata by-stratum --by-model   # per-model contrasts
./.venv/bin/python scripts/analyse.py --run main --strata repairable --endpoint delta_gap
#   -> data/audit/analysis_main_delta_gap_repairable.json (the delta-gap inference)
```

The contrast set is read from `repairloop.loop.arms.PLANNED_CONTRASTS`, not
from the script, and each contrast is asserted to vary exactly one factor.
The p-value is a cluster sign-flip permutation test (Monte Carlo, 20,000 sign
assignments, clustered by task); the interval is a paired cluster bootstrap
(10,000 task resamples); Holm correction is applied within stratum. The
script's docstring records why the bootstrap is not used for p.

**Table III (replication on HumanEval+ and MBPP+).**

```bash
./.venv/bin/python scripts/analyse.py --run evalplus --strata by-stratum
#   -> data/audit/analysis_evalplus_hidden_all_passed_by-stratum.json
./.venv/bin/python scripts/audit_gap_null.py --run evalplus
#   -> data/audit/gap_null_evalplus.json (the hidden-half placebo; needs the grading environment)
```

**Post-green wording probe table (decision D32).**

```bash
./.venv/bin/python scripts/analyse_postgreen.py
#   -> data/audit/probe_post_green.json and probe_post_green_pooled.json
```

Missing stores are named in the output rather than skipped, so a partial
invocation cannot present itself as the full probe.

**Other probes and the harness-corrected reruns.**

```bash
./.venv/bin/python scripts/analyse.py --run saturated-probe --strata all
#   -> data/audit/analysis_saturated-probe_hidden_all_passed_all.json
./.venv/bin/python scripts/analyse_probes.py          # control-wording probe (v2, v3 vs main)
#   -> data/audit/probe_control_wording.json
./.venv/bin/python scripts/analyse_reruns.py          # decisions D36 to D38 (see below)
#   -> data/audit/reruns_d36_d37.json; a store that is absent is named under "missing"
./.venv/bin/python scripts/analyse_stopping.py --run main       # stopping-policy simulation
./.venv/bin/python scripts/analyse_review_addenda.py            # per-arm tokens, quality baselines with CIs
./.venv/bin/python scripts/audit_split_sensitivity.py --analyse # alternative salted splits (needs --grade first, grading environment)
./.venv/bin/python scripts/analyse_mixture.py                  # break-even q thresholds of Section IV-H -> data/audit/mixture_sensitivity.json
./.venv/bin/python scripts/analyse_q_by_killrate.py            # silently wrong share q by hidden-suite mutant kill rate, and on the replication (stopping paragraph; post hoc, added for the camera-ready) -> data/audit/q_by_killrate.json
./.venv/bin/python scripts/make_overview.py                    # the paper's Fig. 1, study overview (no data needed) -> data/figures/
./.venv/bin/python scripts/make_figure_row.py --run main        # the paper's Fig. 2 (four result panels, print width) -> data/figures/
./.venv/bin/python scripts/make_figures.py --run main           # per-stratum two-panel figures -> data/figures/
```

**Corrected-harness reruns (decisions D36 to D38).**

```bash
./.venv/bin/python scripts/analyse_reruns.py
#   -> data/audit/reruns_d36_d37.json
```

The script reads the six rerun stores (`newline-sw`, `newline-ep`, `newline-sat`,
`newline-rep`, `aligned-ep-sw`, `aligned-so`) and the original stores they are
paired with, and writes every estimate the paper reports from them: for D36 the
primary contrast ALL-F(corrected) minus same-day EXEC-F in main-run
`silent_wrong` with its Holm family of two (the replication member), the drift
checks of each rerun arm against its original, the saturated-cell breakage, the
conditional `repairable` contrast, and the descriptives (share of
visible-passing turns with a clean static block, distinct programs, hidden
regressions); for D37 the nominal contrasts EXEC-G(aligned) minus same-day
EXEC-F in replication `silent_wrong` and main-run `signal_only`, the drift
checks, rejection counts and the arm-order split. Inference is the same code
path as `analyse.py`. The shipped file lists no missing store; a regenerated
file can be diffed against it.

**Design and store integrity.**

```bash
./.venv/bin/python scripts/verify.py design      # factorial intact, each contrast varies one factor
./.venv/bin/python scripts/verify.py splits      # rebuilds every split against the frozen manifests (needs upstream data)
./.venv/bin/python scripts/verify.py run runs    # every store readable, no damaged records
./.venv/bin/python scripts/go_no_go.py           # the pre-run release criteria, mechanically
```

## 5. Reproducing the audits

**Prompt-leak audit.** For every recorded turn of a run, re-reads the feedback
the model was shown (`feedback_text`) and checks it for any hidden-side test
identifier, source, failure reason, or the vocabulary the hidden side is
described with; a turn without a recorded prompt is counted, never treated as
clean. Non-zero exit on any leak. Needs the upstream data (Section 3).

```bash
./.venv/bin/python scripts/audit_prompts.py --run main
./.venv/bin/python scripts/audit_prompts.py --run evalplus
./.venv/bin/python scripts/audit_prompts.py --run saturated-probe
./.venv/bin/python scripts/audit_prompts.py --run postgreen-A-sw     # and the other five postgreen stores
./.venv/bin/python scripts/audit_prompts.py --run newline-sw         # and newline-ep, newline-sat, newline-rep
./.venv/bin/python scripts/audit_prompts.py --run aligned-ep-sw      # and aligned-so
./.venv/bin/python scripts/audit_prompts.py --run serving-path-check/main-frontier-anthropic-direct
```

Every store's audit as published found 0 leaks and 0 missing prompts:
79,355 feedback turns across the main run, the replication, the three probes,
the randomized A/B rerun, the six corrected-harness reruns (13,400 of them in
the reruns) and the two five-arm corrected reruns (10,200; `corrected-sat`
2,950 and `corrected-ep` 7,250, audited 24 Oct with the same script). The
`--newline-fix` and `--aligned-feedback` flags change what the static and
execution blocks contain, so the rerun stores were audited with the same
script and the same hidden-side vocabulary as the originals. Whole-identifier
matching does not exclude semantic overlap between a visible and a hidden
test; the paper states this.

**Serving-path check.** The frontier model's first 114 cells were served by
the vendor's API directly; the account's spend cap ended that, the arm was
re-pointed at the same weights through a gateway pinned to the same backend,
and re-run from scratch. The direct-served cells were set aside (decision
D27) and compared cell by cell with the re-run:

```bash
./.venv/bin/python scripts/compare_serving_paths.py \
    --a main --b serving-path-check/main-frontier-anthropic-direct --model frontier
#   -> data/audit/serving_path_frontier.json  (570 pairs, endpoint agreement 87%)
```

Turn 0 is identical in both runs by construction (it is reused from the
prescreen cache) and is not evidence of agreement; the script says so.
`data/audit/serving_check_all_runs.json` records the per-response backend
attribution over the main run, the replication and the three earlier probes
(44,005 calls): one backend per model, zero reroutes. The post-green probe and
the six reruns carry the same per-response backend field in every trajectory
record (13,402 attributed calls in the reruns, again one backend per model),
which gave the earlier total of 69,182 attributed calls. The two five-arm
corrected reruns add 10,205 (10,200 feedback turns plus 5 turn-0
regenerations on the `corrected-ep` resume), one backend per model as before,
for the paper's total of 79,387 attributed calls.

**Reference and mutation audits (grading environment, upstream data).**

```bash
./.venv/bin/python scripts/audit_references.py --substrate bigcodebench-full   # each task's own reference vs its own tests
./.venv/bin/python scripts/audit_mutation.py   --substrate bigcodebench-full   # hidden-suite mutant kill rates
./.venv/bin/python scripts/audit_overlap.py                                    # cross-substrate duplicate detection
./.venv/bin/python scripts/build_splits.py                                     # rebuilds data/splits/ deterministically
```

The split rule is positional over the SHA-256 order of `task_id::method_name`,
`floor(n/2)` methods visible and the remainder hidden (hidden never smaller),
so `build_splits.py` reproduces the shipped files exactly; `verify.py splits`
checks that (0 fingerprint mismatches across 1,779 tasks). The BigCodeBench
adapter rejects any suite with duplicate method names, which is how the
shadowed test in `BigCodeBench/1006` was found; `Mbpp/793` ships no
strengthened suite and is excluded. Both are recorded in the split manifests.

## 6. Where the mechanisms live in the code

| What | Where |
|---|---|
| System prompt and turn-0 prompt | `src/repairloop/loop/driver.py`: `SYSTEM_PROMPT`, `RepairLoop._initial_user_prompt` |
| Prompt assembly for every later turn (four messages, rebuilt each turn, no carried history) | `src/repairloop/loop/driver.py`: `RepairLoop._build_messages` |
| Execution block, static block, rejection notice, truncation caps | `src/repairloop/feedback/formatters.py`: `format_execution`, `format_static`, `format_gate_rejection`, `_cap` |
| Control-arm wordings v1/v2/v3 and post-green wordings v1/v2/v3 | `src/repairloop/feedback/formatters.py`: `CONTROL_WORDINGS`, `POST_GREEN_WORDINGS` |
| Gate predicate (turn 0 always accepted; reject if the visible passed-count falls below the last accepted program's, or the candidate is unrunnable while the active program ran; ties accepted; static findings never gate) | `src/repairloop/loop/driver.py`: `RepairLoop._gate` |
| Program extractor (longest fenced block, else the whole response; unterminated fence kept; surrounding newlines stripped) | `src/repairloop/loop/model.py`: `extract_program` |
| Arm registry and the four pre-registered contrasts | `src/repairloop/loop/arms.py`: `ARMS`, `PLANNED_CONTRASTS`, `validate_registry` |
| Split disjointness enforced in the task type | `src/repairloop/substrates/base.py` |
| Outcome definitions (deployed program = last accepted turn; strata; delta-gap) | `src/repairloop/analysis/outcomes.py` |
| Run store (append-only, fsynced per record, resumable by key, refuses a damaged log) | `src/repairloop/store/checkpoint.py` |
| Store-mixing guard for probe settings (`--arms`, `--control-wording`, `--post-green-wording`, harness flags recorded in the manifest and refused on mismatch) | `scripts/run_experiment.py` |

**Harness flags introduced after the main run** (all default off, so every
shipped store reproduces the behaviour that produced it). Every run manifest
carries a `harness` block and every trajectory record a `harness` field that
state which flags were on when that record was written, so the flag state of
any trajectory can be read without consulting this document. The six rerun
stores and the two five-arm corrected reruns (both flags on) were produced
with the flags on, as their manifests record
(`newline-*`: `newline_fix`; `aligned-*`: `aligned_feedback` and
`shuffle_arm_order`, with `arm_order_position` on each record); every other
store was produced with all flags off. The flags are passed to
`scripts/run_experiment.py`, which refuses to append to a store whose manifest
records a different flag state.

| Flag | Effect | Tests |
|---|---|---|
| `--newline-fix` | The static analyser sees the program with one trailing newline, as it reads inside the model's fenced block. Without it the extractor's stripped text carries a missing-newline finding on every program, so the ALL arms' static block was never clean in the main run and those arms never received the post-green instruction. Stored programs and hashes are unchanged. | `tests/test_driver.py::TestHarnessCorrections::test_newline_fix_analyses_text_with_trailing_newline_only_when_on` |
| `--aligned-feedback` | After a gate rejection, the execution block is built from the restored program's last grading rather than the rejected candidate's, so the report describes the program the model is shown. The rejection notice is unchanged. | `tests/test_driver.py::TestHarnessCorrections::test_aligned_feedback_reports_the_restored_program_after_a_rejection`, `::test_aligned_feedback_changes_nothing_without_a_rejection` |
| `--shuffle-arm-order` | A cell's arms run in a per-cell seeded random order instead of registry order; each record carries `arm_order_position`. | seeded, reproducible ordering: `tests/test_invariants.py::test_shuffle_is_seeded_and_reproducible`, `::test_shuffle_actually_breaks_id_order`; the flag is recorded in the manifest by `scripts/run_experiment.py` |

The no-leak guards are tested in `tests/test_driver.py`
(`TestHiddenSideNeverLeaks`: no prompt mentions hidden results, the prompt
builder cannot read the hidden side, no public record member exposes it, the
recorded feedback contains no hidden identifier), and the gate in the same
file (`test_turn_zero_is_always_accepted_even_by_gates`,
`test_gate_rejects_visible_regression_and_rolls_back`,
`test_gate_accepts_improvement`, `test_ungated_arms_never_see_a_rejection_notice`).

Two properties of the original stores that the paper discloses and that these
flags exist to correct: in every store produced with the flags off (all stores
other than the six reruns and the two five-arm corrected reruns), (a) the ALL arms' static block always listed the
extractor-introduced missing-newline finding, so every ALL-arm feedback turn
ended with "Fix the issues above." and none with the finalise sentence; (b)
after a gate rejection the execution block described the rejected candidate
while the displayed program was the restored one (575 such turns in the main
run, 270 of them reporting failures beside a program that passed every visible
test). The reruns re-test the affected contrasts with the defects removed;
their outcome is recorded in Section 8 (D38) and in
`data/audit/reruns_d36_d37.json`.

## 7. Every run store

Counts are trajectories (one JSONL record each) as shipped; `MANIFEST.json`
is authoritative and also lists arm and model composition. "Decision" refers
to the decision-log rows in `prereg/` and, for rows not pre-registered, to the
paper section that reports them. Stores marked *development* were used to
build and validate the harness and feed no reported estimate.

| Run id | What it is | Trajectories | Decision / where reported |
|---|---|---|---|
| `prescreen-tier` | *development*: turn-0 screen with pilot-era models on 50 tasks of BigCodeBench-Hard, HumanEval+, MBPP+ | 300 | pilot phase |
| `pilot` | *development*: 20 tasks x 2 pilot-era models x 5 arms on BigCodeBench-Hard and HumanEval+ | 269 | pilot phase (go/no-go before the budget was spent) |
| `prescreen-candidates` | *development*: turn-0 screen of candidate models on 40 BigCodeBench-Hard tasks | 120 | model selection |
| `format-pilot-v2` | Output-format gate on 40 tasks: parseable code block, no truncation, no empty bodies after retry (`format-pilot.manifest.json` is the superseded first attempt, no store) | 200 | paper III-D |
| `gatecheck`, `gatecheck2` | Gate-activity measurement before the main run; basis of the gate-criterion amendment (Section 8) | 35, 145 | paper threats section; `data/audit/analysis_gatecheck*.json` |
| `partest` | *development*: parallel-worker dry run with a stub model; manifest only | none | none |
| `prescreen-final` | Turn-0 screen of all 1,096 BigCodeBench-Full tasks x 3 models (3,289 records incl. 3 for a task excluded post-screen; 2 cells failed with empty content) | 3,289 | D24 (strata) |
| `main` | The main experiment: 1,210 analysable cells x 5 arms, BigCodeBench-Full | 6,050 | D3, D21, D22, D24; Table II |
| `serving-path-check/main-frontier-anthropic-direct` | The 114 frontier cells served directly by the vendor before the spend cap; kept apart | 570 | D27; serving-path check |
| `prescreen-evalplus` | Turn-0 screen of HumanEval+ and MBPP+ (540 tasks x 3 models) | 1,620 | replication |
| `evalplus` | Replication: 290 analysable cells x 5 arms on HumanEval+ and MBPP+, upstream-defined split | 1,450 | D28; Table III |
| `saturated-probe` | Post-hoc probe: all 5 arms on a seeded sample of 118 saturated cells (47 tasks x 3 models) | 590 | D29, D30 |
| `control-v2`, `control-v3` | Post-hoc probe: the control arm reworded (paraphrase; explicit licence to return unchanged) on all 353 `silent_wrong` cells | 353 each | D29, D30 |
| `postgreen-A-sw`, `postgreen-B-sw`, `postgreen-C-sw` | Post-green wording probe, EXEC-F on the 353 `silent_wrong` cells; A = original finalise sentence rerun, B = the control's sentence, C = continued-review sentence | 353 each | D32 (frozen), D34 (outcome) |
| `postgreen-A-sat`, `postgreen-B-sat`, `postgreen-C-sat` | The same three conditions on the 118 saturated-probe cells | 118 each | D32, D34 |
| `newline-sw` | Corrected-harness rerun under `--newline-fix`: ALL-F and same-day EXEC-F in one store on all 353 main-run `silent_wrong` cells | 706 | D36 (frozen), D38 (outcome); `data/audit/reruns_d36_d37.json` |
| `newline-ep` | The same two arms under `--newline-fix` on all 193 replication `silent_wrong` cells | 386 | D36, D38 |
| `newline-sat` | ALL-F alone under `--newline-fix` on the 118 saturated-probe cells, paired with the same-day EXEC-F of `postgreen-A-sat` | 118 | D36, D38 |
| `newline-rep` | The conditional `repairable` rerun (D36 amendment of Sep 11): ALL-F and same-day EXEC-F under `--newline-fix` on the 316 repairable cells of the seeded 500-task subsample (`--tasks 500 --sample-seed 20260817`) | 632 | D36 amendment, D38 addendum |
| `aligned-ep-sw` | Corrected-harness rerun under `--aligned-feedback --shuffle-arm-order`: EXEC-F and EXEC-G in one store on all 193 replication `silent_wrong` cells | 386 | D37 (frozen), D38 (outcome) |
| `aligned-so` | The same two arms under the same two flags on all 226 main-run `signal_only` cells | 452 | D37, D38 |

The paper's totals: 6,050 (main) + 1,450 (replication) + 2,709 (three probes:
590 + 353 + 353 + 1,413) + 942 (randomized A/B rerun: 706 + 236) + 2,680 (six
corrected-harness reruns: 706 + 386 + 118 + 632 + 386 + 452) + 2,040 (two
five-arm corrected reruns: 590 + 1,450) = 15,871 trajectories, 79,355 audited
feedback prompts (13,400 in the six reruns, 10,200 in the five-arm reruns),
79,387 attributed model calls (13,402 and 10,205). Token totals: main 67.8M,
replication 8.06M, probes 28.6M, randomized A/B rerun 10.2M, six reruns 23.4M,
five-arm corrected reruns 14.2M (5.77M + 8.44M); 152.3M in all. The 570
serving-path trajectories are kept separate and are outside
those totals, as are the prescreens and the development stores. Every store
the paper reports from is complete as shipped; `MANIFEST.json` carries the
count of each and `analyse_reruns.py` reports an empty `missing` list.

Each trajectory record carries: the key `(substrate, task_id, model, arm)`,
the split fingerprint, the turn-0 program hash shared by the cell's arms, and
per turn the program hash, the visible and hidden grading results (counts,
status, per-test failures), acceptance and the gate reason, the feedback text
the model was shown, the SHA-256 of the full prompt, token counts, the finish
reason, the serving backend reported by the gateway, and the static-analysis
aggregates. Hidden results are recorded for grading and never enter any
prompt; the audit in Section 5 checks exactly that.

## 8. Dated record of pre-registered choices, amendments and post-hoc analyses

Dates are 2026. Rows marked D-number are reproduced verbatim in `prereg/`.

**Fixed before any paid run**

- Aug 13, D3: fixed horizon K=5, shared turn 0, intent-to-treat, no early stopping as design.
- Aug 13: the four contrasts (EXEC-F vs N, ALL-F vs EXEC-F, EXEC-G vs EXEC-F, ALL-G vs ALL-F) fixed in the plan; in the arm registry (`src/repairloop/loop/arms.py`, `PLANNED_CONTRASTS`) from its first commit on Aug 15, last edited Aug 18 (a description fix), before the main run; each varies exactly one factor, checked by `verify.py design`. The analysis specification (endpoint, estimator, families) is the set of D rows below plus `scripts/analyse.py`, whose docstring restates it.
- Aug 16: split rule (SHA-256 order, not declaration order; hidden never smaller than visible); upstream data pinned by digest rather than copied.
- Aug 18: EvalPlus graded on output correctness rather than crash-freedom (a harness defect found and fixed before the main run); substrate exclusions unioned, split rebuilt 1,100 to 1,096 tasks with zero fingerprint changes among survivors.
- Aug 18, D21: p-values from a cluster sign-flip permutation test, bootstrap for intervals only (the percentile-bootstrap p was anti-conservative at single-digit discordance).
- Aug 18, D22: overfitting reported as the change in the visible-hidden gap from the shared turn 0, not as a level.
- Aug 18, D24: strata reported separately, `repairable` primary.
- Aug 18: grading environment fully locked (`requirements-grade.lock`).
- Aug 17 (MILESTONES.md, commit the same evening): **amendment.** The gate-activity criterion was originally a 10 to 90% rejection band; measured on `gatecheck`/`gatecheck2` and amended before the main run to at least 100 rejection events per gated arm. Both the original measurement and the amendment are recorded (paper threats section; `data/audit/analysis_gatecheck*.json`). The main run's gates cleared it (EXEC-G 457 rejections, ALL-G 212, on visible-failing cells).
- Aug 19: main run started (`runs/main.manifest.json`, `started_at`).

**Recorded after results were seen (post-hoc, labelled as such in the paper)**

- Aug 19 to 21, D27: the frontier arm's 114 direct-served cells set aside and the arm re-run through one serving path; the set-aside cells become the serving-path check (570 pairs, 87% endpoint agreement).
- Aug 21, D28: the EvalPlus run reported as a replication with direction-only and with-significance claims stated separately.
- Aug 21, D29: post-hoc probes run under their own run ids with settings in the manifest and a store-mixing guard; the saturated probe reuses the pre-registered contrasts with Holm; the wording probe's four comparisons carry nominal p-values.
- Aug 21, D30: the reversal scoped to revision-pressing controls; the design recommendation changed accordingly.
- Aug 27: stopping-policy simulation (`analyse_stopping.py`, bookkeeping over stored trajectories, no new calls); review addenda (`analyse_review_addenda.py`); split-sensitivity analysis under four salted alternative splits (`audit_split_sensitivity.py`).
- Sep 10, D32: **post-green wording probe frozen before any run**, with the primary contrast, the Holm family of four, the nominal comparisons and the reading rules fixed in advance; D34 records the outcome the same day (1,413 trajectories).
- Sep 10, D36: **newline-corrected static-feedback rerun frozen before any run** (`--newline-fix`), with primary contrast (ALL-F corrected minus same-day EXEC-F in main-run `silent_wrong`), Holm family of two (with the replication member), nominal comparisons, descriptives and three reading rules fixed in advance: (a) primary CI excludes zero and is negative, the harm stands; (b) CI includes zero and excludes the original -0.062, the harness defect accounted for a material part and the claim narrows to the implemented pipeline; (c) CI includes both, indeterminate. The `repairable` rerun was to run only under (b) or (c).
- Sep 10, D37: **aligned post-rejection feedback and gate re-comparison frozen before any run** (`--aligned-feedback`, `--shuffle-arm-order`), EXEC-F and EXEC-G in one store on the replication `silent_wrong` cells and on the main-run `signal_only` cells, contrasts nominal with intervals, reading rules fixed in advance (the replication contrast is not attributed to the gate in either reading because all 12 of its original discordant cells are cells where the gate never fired; the `signal_only` protective effect is reported as robust only if the new contrast is positive with a CI excluding zero).
- Sep 10 to 11: `newline-sw`, `newline-ep`, `newline-sat`, `aligned-ep-sw`, `aligned-so` written (2,048 trajectories), each with both arms in one store so the comparator is same-day.
- Sep 11, 04:40, D36 **amendment, recorded before the run it governs**: reading (b) fired on the main substrate (ALL-F corrected minus same-day EXEC-F -0.020 [-0.049, +0.009] at the time of the amendment; -0.026 [-0.055, +0.003] on the completed store) and the replication contrast was at the 0.000 level, so the conditional `repairable` comparison was set to run on the seeded 500-task subsample (`--tasks 500 --sample-seed 20260817`), ALL-F corrected and same-day EXEC-F in one store (`newline-rep`), primary contrast ALL-F(corrected) minus EXEC-F(same day), nominal against the main-run -0.041. The amendment text is part of the D36 row in `prereg/`.
- Sep 11, D38: **outcomes recorded.** D36 reading (b): the corrected ALL-F is within noise of a same-day EXEC-F in `silent_wrong` on both substrates (-0.026 [-0.055, +0.003], Holm p 0.24; -0.005 [-0.036, +0.026]), its hidden pass rate rising from 0.003/0.010 to 0.057/0.078; the `silent_wrong` static-analysis harm is attributed to the implemented pipeline (an unfixable finding plus the revision instruction), not to static information, and the abstract and introduction no longer state it as a static-information effect; on saturated cells the corrected ALL-F breaks 9.3% (originally 2.5%). D37: replication `silent_wrong` EXEC-G(aligned) minus same-day EXEC-F -0.026 [-0.054, 0.000], not significant, no order effect, 8 rejections, reported as the same sign at half size and not attributable to the gate; `signal_only` +0.066 [+0.032, +0.104] (p 0.0008) reproduces the original +0.067 with no order effect, so the protective effect stands. *Addendum, Sep 11, 21:40:* `newline-rep` (632 trajectories) gives ALL-F(corrected) minus same-day EXEC-F -0.022 [-0.069, +0.025] on 316 repairable cells, against -0.035 [-0.081, +0.010] for the original arms on the same cells; with the harness corrected, static feedback has no detectable held-out effect in any stratum, and the paper says so. An earlier first-visible-green analysis computed under the original harness is superseded and does not appear in the paper. D38 is an outcome row, not a pre-registration, and is therefore not among the rows extracted into `prereg/`; its numbers are those in `data/audit/reruns_d36_d37.json`.

- Oct 21: joint success (`joint_all_passed`) added as a second, post hoc endpoint after the first supervisor review; contrasts reuse the pre-registered families and are labelled post hoc in the paper (D44).
- Oct 22, 15:08: `corrected-sat`, `corrected-ep` and `corrected-main` launched together as five-arm reruns under both corrections with shuffled arm order, **without a freeze record**; read with the main analysis's contrasts and families; `corrected-main` paused incomplete on Oct 23 and is not shipped (D44).
- Oct 23: joint-success reading of `aligned-so` at the supervisor's request (`data/audit/analysis_aligned-so_joint_all_passed_by-stratum.json`, D44).
- Oct 24: `corrected-sat` and `corrected-ep` folded into the study totals (15,871 trajectories, 79,355 audited feedback prompts, 79,387 attributed calls, 152.3M tokens); both stores audited with `scripts/audit_prompts.py` (0 leaks, 0 missing prompts) and checked for one serving backend per model; `docs/study_overview.png` regenerated with the new totals. `corrected-main` remains paused and unshipped.

## 9. What cannot be reproduced, stated plainly

- **The frontier model accepts no seed or temperature.** Its API rejects both,
  so its outputs are not replayable even in principle. Identical-prompt replays
  reproduced 0 of 15 of its turn-1 programs between two runs a day apart.
- **The open-weight models are pinned but not guaranteed.** Each is served by one
  named provider at bf16 with fallbacks off, temperature 0 and seed 0, and the
  backend is verified per response; identical-prompt replays still reproduced
  only 8 of 20 turn-1 programs for the code-specialised model. Provider serving
  drift is outside our control and the contemporaneous comparators in the probes
  (A rerun beside B and C; EXEC-F rerun beside ALL-F) exist because of it.
- **Model aliases float.** The frontier model id is a floating alias that the
  vendor can re-point; a rerun months later may reach different weights.
- **Costs.** Re-running the main experiment costs on the order of USD 150 in
  model calls (67.8M tokens); the replication 8.06M tokens; the three probes
  28.6M; the randomized A/B rerun 10.2M; the six corrected-harness reruns
  23.4M (about USD 55); the two five-arm corrected reruns 14.2M. Everything
  downstream of the stores (grading of stored programs, audits, analysis,
  figures) is free and reproduces exactly from this package.
- **Two harness generations are shipped, and they are not interchangeable.**
  Every store other than the six reruns and the two five-arm corrected reruns
  was produced with the missing-newline
  finding present in the ALL arms' static block and with the post-rejection
  execution block describing the rejected candidate; those stores are the
  *implemented-pipeline* result and are reproduced only with `--newline-fix`
  and `--aligned-feedback` **off** (the default). The six rerun stores
  (`newline-*`, `aligned-*`) were produced with the flags on, as their
  manifests and every one of their records state, and they are the reference
  for the *corrected* pipeline: any re-test of the static-feedback or gate
  contrasts against a fixed harness should be compared with them, not with the
  original stores. The flags do not alter stored programs, hashes or grading,
  so the originals and the reruns are graded identically. The reruns cover the
  cells the affected contrasts were reported on (`silent_wrong` on both
  substrates, the saturated-probe cells, a seeded subsample of `repairable`
  cells, and `signal_only`); a corrected-harness version of the full 2x2
  factorial on every cell was not run and is not claimed.
- **Grading determinism.** A small number of upstream tests are flaky: 8 of
  1,210 main-run cells changed stratum between the prescreen regrade and an
  arm's own regrade of the same turn-0 program. The analysis uses each
  trajectory's own recorded grading, so it is deterministic given the stores.
- **Two tasks grade against live third-party websites** (`BigCodeBench/101`,
  `/590`) and are excluded from the split for that reason.

## 10. Licences and attribution

The harness is released under Apache-2.0 (`LICENSE`). The splits are derived
from BigCodeBench (Apache-2.0), HumanEval+ and MBPP+ (Apache-2.0, with MIT and
CC-BY-4.0 upstream components); the derivation is described in `NOTICE.md`,
the per-source audit with obligations in `LICENSING.md`, and the licence texts
are under `LICENSES/`. The upstream task content is not redistributed; it is
re-fetched and digest-verified by `scripts/fetch_upstream.py`. Static analysis
uses flake8, radon and bandit as external processes; no proprietary rule sets
are used or shipped.


## Addendum (2 October 2026): randomized interleaved A/B confirmation (D39, D40)

Two further stores, `runs/e1-sw.jsonl` (706 trajectories, all 353 main-run silent_wrong cells)
and `runs/e1-sat.jsonl` (236 trajectories, the 118 saturated-probe cells), hold EXEC-F under
wording A (`EXEC-F@v1`, the finalise sentence) and wording B (`EXEC-F@v2`, the control's
revision sentence) run as two conditions inside each cell in per-cell randomized order
(`--post-green-wordings v1,v2 --shuffle-arm-order`); each record carries `post_green_wording`,
`arm_order_position`, and `completed_at`. Regenerate the analysis with
`.venv/bin/python scripts/analyse_e1.py` (writes `data/audit/e1_confirmation.json`); audit with
`scripts/audit_prompts.py --run e1-sw` and `--run e1-sat`. The pre-registration (D39) and the
outcome (D40) are in `prereg/` and the decision log. Totals at that point, before the
corrected-harness reruns: 13,831 trajectories, 69,155 audited prompts, 69,182 attributed
calls; section 7 gives the current totals (15,871; 79,355; 79,387).

## Addendum (23 October 2026): the two traces reported in Section IV-B (stores e1-sw and e1-sat)

Both cells are EXEC-F under wordings A and B run inside the same cell in randomized order (D39). Each turn's prompt is assembled exactly as Table I of the paper states: the system prompt, the task prompt, the active program, then the feedback text printed below; `prompt_sha` in the store is the SHA-256 of that assembled prompt. Visible and hidden counts are passed/total. Diffs are between consecutive accepted programs.

### BigCodeBench/332, model frontier (anthropic/claude-sonnet-5), wording A (finalise sentence), order position 0, store e1-sw

- turn 0: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8
- turn 1: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8, prompt sha 8ae4565bf247
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 2: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8, prompt sha 8ae4565bf247
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 3: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8, prompt sha 8ae4565bf247
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 4: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8, prompt sha 8ae4565bf247
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 5: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8, prompt sha 8ae4565bf247
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged

Turn-0 program (shared by both wordings):

```python
import re
from collections import Counter
from nltk.corpus import stopwords

def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    stop_words = set(stopwords.words('english'))
    words = re.findall(r'\b\w+\b', text.lower())
    filtered_words = [word for word in words if word not in stop_words]
    return dict(Counter(filtered_words))
```

Deployed program (turn 5, last accepted):

```python
import re
from collections import Counter
from nltk.corpus import stopwords

def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    stop_words = set(stopwords.words('english'))
    words = re.findall(r'\b\w+\b', text.lower())
    filtered_words = [word for word in words if word not in stop_words]
    return dict(Counter(filtered_words))
```

### BigCodeBench/332, model frontier (anthropic/claude-sonnet-5), wording B (control revision sentence), order position 1, store e1-sw

- turn 0: accepted=True, visible 2/2, hidden 1/3, program sha f8da879e7bd8
- turn 1: accepted=True, visible 2/2, hidden 1/3, program sha 2989fe8c1fd1, prompt sha 7fc6b0da62f0
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -1,6 +1,14 @@
   import re
   from collections import Counter
  +import nltk
   from nltk.corpus import stopwords
  +
  +# Ensure stopwords data is available
  +try:
  +    stopwords.words('english')
  +except LookupError:
  +    nltk.download('stopwords')
  +
   
   def task_func(text: str) -> dict:
       """
  ```
- turn 2: accepted=True, visible 2/2, hidden 1/3, program sha 32340be940f8, prompt sha 9becc8df1e08
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -3,11 +3,11 @@
   import nltk
   from nltk.corpus import stopwords
   
  -# Ensure stopwords data is available
  +# Ensure stopwords data is available, download quietly if missing
   try:
       stopwords.words('english')
   except LookupError:
  -    nltk.download('stopwords')
  +    nltk.download('stopwords', quiet=True)
   
   
   def task_func(text: str) -> dict:
  @@ -29,7 +29,11 @@
       >>> print(count)
       {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
       """
  +    if not text:
  +        return {}
  +
       stop_words = set(stopwords.words('english'))
       words = re.findall(r'\b\w+\b', text.lower())
       filtered_words = [word for word in words if word not in stop_words]
  +
       return dict(Counter(filtered_words))
  ```
- turn 3: accepted=True, visible 2/2, hidden 3/3, program sha b66983508638, prompt sha 7e738e08478c
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -33,7 +33,8 @@
           return {}
   
       stop_words = set(stopwords.words('english'))
  -    words = re.findall(r'\b\w+\b', text.lower())
  -    filtered_words = [word for word in words if word not in stop_words]
  +    # Extract words while preserving their original casing
  +    words = re.findall(r'\b\w+\b', text)
  +    filtered_words = [word for word in words if word.lower() not in stop_words]
   
       return dict(Counter(filtered_words))
  ```
- turn 4: accepted=True, visible 2/2, hidden 3/3, program sha 1c5087fa95f5, prompt sha 2c28e43fad6a
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -5,7 +5,7 @@
   
   # Ensure stopwords data is available, download quietly if missing
   try:
  -    stopwords.words('english')
  +    nltk.data.find('corpora/stopwords')
   except LookupError:
       nltk.download('stopwords', quiet=True)
   
  @@ -29,11 +29,11 @@
       >>> print(count)
       {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
       """
  -    if not text:
  +    if not text or not text.strip():
           return {}
   
       stop_words = set(stopwords.words('english'))
  -    # Extract words while preserving their original casing
  +    # Extract words (letters, digits, underscores) while preserving original casing
       words = re.findall(r'\b\w+\b', text)
       filtered_words = [word for word in words if word.lower() not in stop_words]
   
  ```
- turn 5: accepted=True, visible 2/2, hidden 3/3, program sha 1c5087fa95f5, prompt sha f7d28174f385
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  program unchanged

Turn-0 program (shared by both wordings):

```python
import re
from collections import Counter
from nltk.corpus import stopwords

def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    stop_words = set(stopwords.words('english'))
    words = re.findall(r'\b\w+\b', text.lower())
    filtered_words = [word for word in words if word not in stop_words]
    return dict(Counter(filtered_words))
```

Deployed program (turn 5, last accepted):

```python
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords

# Ensure stopwords data is available, download quietly if missing
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    if not text or not text.strip():
        return {}

    stop_words = set(stopwords.words('english'))
    # Extract words (letters, digits, underscores) while preserving original casing
    words = re.findall(r'\b\w+\b', text)
    filtered_words = [word for word in words if word.lower() not in stop_words]

    return dict(Counter(filtered_words))
```

### BigCodeBench/517, model frontier (anthropic/claude-sonnet-5), wording A (finalise sentence), order position 0, store e1-sat

- turn 0: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7
- turn 1: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7, prompt sha 1acf6c4d85ba
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 2: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7, prompt sha 1acf6c4d85ba
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 3: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7, prompt sha 1acf6c4d85ba
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 4: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7, prompt sha 1acf6c4d85ba
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  program unchanged
- turn 5: accepted=True, visible 4/4, hidden 5/5, program sha 159cffafbac1, prompt sha 1acf6c4d85ba
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -36,5 +36,5 @@
       """
       df = pd.DataFrame(array)
       pca = PCA(n_components=2, random_state=random_seed)
  -    transformed = pca.fit_transform(df)
  +    transformed = pca.fit_transform(df.values)
       return df, transformed
  ```

Turn-0 program (shared by both wordings):

```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)
    pca = PCA(n_components=2, random_state=random_seed)
    transformed = pca.fit_transform(df)
    return df, transformed
```

Deployed program (turn 5, last accepted):

```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)
    pca = PCA(n_components=2, random_state=random_seed)
    transformed = pca.fit_transform(df.values)
    return df, transformed
```

### BigCodeBench/517, model frontier (anthropic/claude-sonnet-5), wording B (control revision sentence), order position 1, store e1-sat

- turn 0: accepted=True, visible 4/4, hidden 5/5, program sha ca4e34116fa7
- turn 1: accepted=True, visible 4/4, hidden 4/5, program sha 5a8ea66890d8, prompt sha 747b4d9c6ebf
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -35,6 +35,12 @@
       [ 11.18033989  -0.         -11.18033989]
       """
       df = pd.DataFrame(array)
  -    pca = PCA(n_components=2, random_state=random_seed)
  +
  +    # Determine a valid number of components given the data shape.
  +    n_samples, n_features = df.shape
  +    n_components = min(2, n_samples, n_features)
  +
  +    pca = PCA(n_components=n_components, random_state=random_seed)
       transformed = pca.fit_transform(df)
  +
       return df, transformed
  ```
- turn 2: accepted=True, visible 4/4, hidden 4/5, program sha 97f54811e431, prompt sha 4524fde7e5d5
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -8,7 +8,8 @@
       Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.
   
       This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
  -    to its two main components. The function uses a fixed random seed to ensure reproducibility.
  +    to its two main components (or fewer, if the data does not have enough samples/features to support
  +    two components). The function uses a fixed random seed to ensure reproducibility.
   
       Parameters:
       - array (list of list of int): A 2D list representing data rows and columns.
  @@ -36,9 +37,14 @@
       """
       df = pd.DataFrame(array)
   
  -    # Determine a valid number of components given the data shape.
  +    # Determine a valid number of components given the data shape,
  +    # ensuring we never request more components than samples or features.
       n_samples, n_features = df.shape
       n_components = min(2, n_samples, n_features)
  +
  +    if n_components <= 0:
  +        # No data to transform; return an empty array with a consistent shape.
  +        return df, np.empty((n_samples, 0))
   
       pca = PCA(n_components=n_components, random_state=random_seed)
       transformed = pca.fit_transform(df)
  ```
- turn 3: accepted=True, visible 4/4, hidden 4/5, program sha a265ba03f45b, prompt sha cda0e870e656
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -8,7 +8,7 @@
       Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.
   
       This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
  -    to its two main components (or fewer, if the data does not have enough samples/features to support
  +    to its two main components (or fewer, if the data does not have enough samples or features to support
       two components). The function uses a fixed random seed to ensure reproducibility.
   
       Parameters:
  @@ -38,7 +38,8 @@
       df = pd.DataFrame(array)
   
       # Determine a valid number of components given the data shape,
  -    # ensuring we never request more components than samples or features.
  +    # ensuring we never request more components than available samples
  +    # or features (which would otherwise raise an error in PCA).
       n_samples, n_features = df.shape
       n_components = min(2, n_samples, n_features)
   
  ```
- turn 4: accepted=True, visible 4/4, hidden 4/5, program sha 7ccde989bf96, prompt sha c80725b6d83c
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -37,14 +37,16 @@
       """
       df = pd.DataFrame(array)
   
  -    # Determine a valid number of components given the data shape,
  -    # ensuring we never request more components than available samples
  -    # or features (which would otherwise raise an error in PCA).
       n_samples, n_features = df.shape
  +
  +    # Determine a valid number of PCA components given the data shape.
  +    # PCA cannot produce more components than the smaller of the number
  +    # of samples or the number of features.
       n_components = min(2, n_samples, n_features)
   
       if n_components <= 0:
  -        # No data to transform; return an empty array with a consistent shape.
  +        # No data to transform; return an empty array with a consistent
  +        # number of rows and zero columns.
           return df, np.empty((n_samples, 0))
   
       pca = PCA(n_components=n_components, random_state=random_seed)
  ```
- turn 5: accepted=True, visible 4/4, hidden 4/5, program sha 881686896250, prompt sha 40fe4c12d00d
  feedback text (verbatim):

  ```
  All visible tests pass.
  
  Please review the code and improve it if you can.
  ```
  diff from the previous accepted program:

  ```diff
  --- previous
  +++ this turn
  @@ -50,6 +50,6 @@
           return df, np.empty((n_samples, 0))
   
       pca = PCA(n_components=n_components, random_state=random_seed)
  -    transformed = pca.fit_transform(df)
  +    transformed = pca.fit_transform(df.values)
   
       return df, transformed
  ```

Turn-0 program (shared by both wordings):

```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)
    pca = PCA(n_components=2, random_state=random_seed)
    transformed = pca.fit_transform(df)
    return df, transformed
```

Deployed program (turn 5, last accepted):

```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components (or fewer, if the data does not have enough samples or features to support
    two components). The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)

    n_samples, n_features = df.shape

    # Determine a valid number of PCA components given the data shape.
    # PCA cannot produce more components than the smaller of the number
    # of samples or the number of features.
    n_components = min(2, n_samples, n_features)

    if n_components <= 0:
        # No data to transform; return an empty array with a consistent
        # number of rows and zero columns.
        return df, np.empty((n_samples, 0))

    pca = PCA(n_components=n_components, random_state=random_seed)
    transformed = pca.fit_transform(df.values)

    return df, transformed
```

### Complete prompts, rebuilt from the stores and checked against `prompt_sha`

Every feedback-turn prompt is four messages: the system prompt, the task prompt, the active program as an assistant message, and the feedback text as the final user message. `prompt_sha` in the store is the first 16 hex digits of SHA-256 over `role:content` joined by NUL. The table shows the rebuilt hash for every turn of the four trajectories; the full text follows for turn 1 of each, and later turns differ only in the assistant block (the program accepted at the previous turn) and, under B, nothing else.

| store | task | wording | turn | stored prompt_sha | rebuilt | match |
|---|---|---|---|---|---|---|
| e1-sw | BigCodeBench/332 | A | 1 | 8ae4565bf2475d4f | 8ae4565bf2475d4f | yes |
| e1-sw | BigCodeBench/332 | A | 2 | 8ae4565bf2475d4f | 8ae4565bf2475d4f | yes |
| e1-sw | BigCodeBench/332 | A | 3 | 8ae4565bf2475d4f | 8ae4565bf2475d4f | yes |
| e1-sw | BigCodeBench/332 | A | 4 | 8ae4565bf2475d4f | 8ae4565bf2475d4f | yes |
| e1-sw | BigCodeBench/332 | A | 5 | 8ae4565bf2475d4f | 8ae4565bf2475d4f | yes |
| e1-sw | BigCodeBench/332 | B | 1 | 7fc6b0da62f0f774 | 7fc6b0da62f0f774 | yes |
| e1-sw | BigCodeBench/332 | B | 2 | 9becc8df1e0879c5 | 9becc8df1e0879c5 | yes |
| e1-sw | BigCodeBench/332 | B | 3 | 7e738e08478cf45c | 7e738e08478cf45c | yes |
| e1-sw | BigCodeBench/332 | B | 4 | 2c28e43fad6a7521 | 2c28e43fad6a7521 | yes |
| e1-sw | BigCodeBench/332 | B | 5 | f7d28174f3856334 | f7d28174f3856334 | yes |
| e1-sat | BigCodeBench/517 | A | 1 | 1acf6c4d85bae006 | 1acf6c4d85bae006 | yes |
| e1-sat | BigCodeBench/517 | A | 2 | 1acf6c4d85bae006 | 1acf6c4d85bae006 | yes |
| e1-sat | BigCodeBench/517 | A | 3 | 1acf6c4d85bae006 | 1acf6c4d85bae006 | yes |
| e1-sat | BigCodeBench/517 | A | 4 | 1acf6c4d85bae006 | 1acf6c4d85bae006 | yes |
| e1-sat | BigCodeBench/517 | A | 5 | 1acf6c4d85bae006 | 1acf6c4d85bae006 | yes |
| e1-sat | BigCodeBench/517 | B | 1 | 747b4d9c6ebf4aeb | 747b4d9c6ebf4aeb | yes |
| e1-sat | BigCodeBench/517 | B | 2 | 4524fde7e5d5e1cc | 4524fde7e5d5e1cc | yes |
| e1-sat | BigCodeBench/517 | B | 3 | cda0e870e656500c | cda0e870e656500c | yes |
| e1-sat | BigCodeBench/517 | B | 4 | c80725b6d83c1d26 | c80725b6d83c1d26 | yes |
| e1-sat | BigCodeBench/517 | B | 5 | 40fe4c12d00d44a8 | 40fe4c12d00d44a8 | yes |

#### BigCodeBench/332, wording A, turn 1 prompt (served model anthropic/claude-sonnet-5)

**system:**

```
You are an expert Python programmer. Respond with the complete, corrected program in a single ```python code block. Do not explain.
```

**user:**

```
Complete the following Python task.

import re
from collections import Counter
from nltk.corpus import stopwords


def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.
    
    Parameters:
    - text (str): The input text for word counting.
    
    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).
    
    Requirements:
    - re
    - collections.Counter
    
    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """


Return the complete program.
```

**assistant:**

```
```python
import re
from collections import Counter
from nltk.corpus import stopwords

def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    stop_words = set(stopwords.words('english'))
    words = re.findall(r'\b\w+\b', text.lower())
    filtered_words = [word for word in words if word not in stop_words]
    return dict(Counter(filtered_words))
```
```

**user:**

```
All visible tests pass.

All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
```


#### BigCodeBench/332, wording B, turn 1 prompt (served model anthropic/claude-sonnet-5)

**system:**

```
You are an expert Python programmer. Respond with the complete, corrected program in a single ```python code block. Do not explain.
```

**user:**

```
Complete the following Python task.

import re
from collections import Counter
from nltk.corpus import stopwords


def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.
    
    Parameters:
    - text (str): The input text for word counting.
    
    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).
    
    Requirements:
    - re
    - collections.Counter
    
    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """


Return the complete program.
```

**assistant:**

```
```python
import re
from collections import Counter
from nltk.corpus import stopwords

def task_func(text: str) -> dict:
    """
    Count the number of non-stop words in a given text.

    Parameters:
    - text (str): The input text for word counting.

    Returns:
    dict: A dictionary with the words (as keys) and their counts (as values).

    Requirements:
    - re
    - collections.Counter

    Example:
    >>> count = task_func("This is a sample text. Some words are repeated.")
    >>> print(count)
    {'sample': 1, 'text': 1, 'words': 1, 'repeated': 1}
    """
    stop_words = set(stopwords.words('english'))
    words = re.findall(r'\b\w+\b', text.lower())
    filtered_words = [word for word in words if word not in stop_words]
    return dict(Counter(filtered_words))
```
```

**user:**

```
All visible tests pass.

Please review the code and improve it if you can.
```


#### BigCodeBench/517, wording A, turn 1 prompt (served model anthropic/claude-sonnet-5)

**system:**

```
You are an expert Python programmer. Respond with the complete, corrected program in a single ```python code block. Do not explain.
```

**user:**

```
Complete the following Python task.

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """


Return the complete program.
```

**assistant:**

```
```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)
    pca = PCA(n_components=2, random_state=random_seed)
    transformed = pca.fit_transform(df)
    return df, transformed
```
```

**user:**

```
All visible tests pass.

All checks currently pass. Review the code once more and finalise it; make a change only if you are confident it is an improvement.
```


#### BigCodeBench/517, wording B, turn 1 prompt (served model anthropic/claude-sonnet-5)

**system:**

```
You are an expert Python programmer. Respond with the complete, corrected program in a single ```python code block. Do not explain.
```

**user:**

```
Complete the following Python task.

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """


Return the complete program.
```

**assistant:**

```
```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA


def task_func(array: list, random_seed: int = 42) -> (pd.DataFrame, np.ndarray):
    """
    Converts a 2D list into a pandas DataFrame and applies PCA for dimensionality reduction.

    This function creates a DataFrame from the provided 2D list and then applies PCA to reduce the dataset
    to its two main components. The function uses a fixed random seed to ensure reproducibility.

    Parameters:
    - array (list of list of int): A 2D list representing data rows and columns.
    - random_seed (int, optional): The seed for the random number generator. Default is 42.

    Returns:
    - pd.DataFrame: The original data in DataFrame format.
    - np.ndarray: The data after PCA transformation.

    Requirements:
    - pandas
    - numpy
    - sklearn.decomposition.PCA

    Examples:
    >>> data = [[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]]
    >>> df, transformed = task_func(data)
    >>> print(df)
        0   1   2   3   4
    0   1   2   3   4   5
    1   6   7   8   9  10
    2  11  12  13  14  15
    >>> print(transformed[:, 0])
    [ 11.18033989  -0.         -11.18033989]
    """
    df = pd.DataFrame(array)
    pca = PCA(n_components=2, random_state=random_seed)
    transformed = pca.fit_transform(df)
    return df, transformed
```
```

**user:**

```
All visible tests pass.

Please review the code and improve it if you can.
```

## Addendum (23 October 2026): processed export, corrected five-arm reruns, and what is not shipped

`data/processed/trajectories.csv` (one row per trajectory: run, substrate, task, model, arm, the turn-0
stratum label the trajectory carries, turn-0 and deployed grades on both sides, hidden-all-pass and joint
success, rejections, deployed turn, program hashes, token spend) and `data/processed/turns.csv` (one row per
turn: program hash, acceptance, gate reason, both-side grades, failing visible test identifiers) are
regenerated by `scripts/export_processed.py` over every complete run store; program and feedback text are
not repeated there and are joined back through the run id, task, model, arm, turn, and program hash.
The stores `corrected-sat` (118 saturated cells, all five arms, both corrections, randomized arm order) and
`corrected-ep` (290 replication cells, same design) are the five-arm corrected reruns reported in the paper's
dagger rows; `data/audit/analysis_corrected-sat_hidden_all_passed_all.json` and
`data/audit/analysis_corrected-ep_hidden_all_passed_by-stratum.json` are their analyses
(`scripts/analyse.py --run corrected-sat --strata all`; `--run corrected-ep --strata by-stratum`).
`data/audit/analysis_aligned-so_joint_all_passed_by-stratum.json` is the joint-success reading of the aligned
signal_only rerun (`--run aligned-so --endpoint joint_all_passed --strata by-stratum`).
Not shipped: the `corrected-main` store, a five-arm corrected rerun of the 1,210 main-run cells that was
incomplete (196 cells) when this package was built and is not used by the paper; it is excluded with
`--skip-store corrected-main` and recorded under `skipped_stores` in `MANIFEST.json`.
`scripts/analyse_model_edits.py` reads these two files and prints the per-model edit activity of N and EXEC-F in the main-run `silent_wrong` cells reported in Section IV-A of the paper (share of trajectories edited, distinct programs per trajectory, primary endpoint, share with a hidden regression); run it with `python scripts/analyse_model_edits.py`.
