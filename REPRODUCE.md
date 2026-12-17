# Reproduction and evidence guide

This archive separates arithmetic checks, simulator replays and historical research code. It is a research snapshot. Repeated use of development environments, manually chosen thresholds and limited seeds constrain what the results support.

## Quick checks

From the root, run `python audit_release.py` with Python 3.11. This checks counts against stored trials, including the 25-step goal lag used in Section 9. It does not train the models. Run `python paper/figures.py` to regenerate Figures 3, 5, 6 and 7 from the records below. Both commands use the standard library. Run `python demo.py` with NumPy for a fault and recovery example. The demo uses a previously fitted inverse expression and a synthetic input. It cannot operate a physical device.

## Environment and tests

The tested host used Windows, Python 3.11, CPU PyTorch 2.4.1 and the simulation packages in [requirements.txt](requirements.txt). The original experiments also included optional DirectML runs. The release tests use the CPU. On Windows PowerShell, start from the repository root.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
& $python audit_release.py --parameters
& $python -m unittest physical_model.dmc.test_transfer physical_model.dmc.test_general physical_model.dmc.test_knowledge physical_model.dmc.test_constraints physical_model.dmc.test_experience physical_model.dmc.test_chain physical_model.dmc.test_skill physical_model.dmc.test_dmc physical_model.hierarchy.test_hierarchy
```

The 38 tests cover saved metrics, selected simulation replays, recurrent state isolation, parameter reuse, counterexample learning and fault handling. Some comparisons check exact floating-point records. Library, processor and simulator differences can affect them. We ran the tests in an existing environment. A fresh installation on every platform has not been validated.

## Evidence by experiment

| Manuscript | Implementation | Evidence |
|---|---|---|
| Section 3, Figure 3 | [springs](physical_model/springs.py), [force fields](physical_model/piecewise.py), [growth](physical_model/growth.py) | [directed edges and errors](physical_model/results/springs.json), [summary](physical_model/results/summary.json) |
| Table 1, muscle control | [joint and dispatch](physical_model/muscle.py) | [recoveries and timing](physical_model/results/muscle.json) |
| Section 5, Table 2 | [extraction](physical_model/dmc/skill.py), [reuse](physical_model/dmc/frozen_bench.py) | [random experience](physical_model/dmc/results/skills/audit.json), [gains](physical_model/dmc/results/experience/bank.json), [plan](physical_model/dmc/results/experience/plan-307.json), [returns](physical_model/dmc/results/general/frozen.json) |
| Figure 5, Table 3 | [bridge evaluation](physical_model/dmc/bridge_eval.py) | [case 241800](physical_model/dmc/results/chains/bridge-trials-241.json), [paired results](physical_model/dmc/results/chains/audit.json) |
| Figure 6, transfer | [identification](physical_model/dmc/mapping.py), [probe protocol](physical_model/dmc/transfer_eval.py) | [target records](physical_model/dmc/results/transfer/) |
| Figure 7, conditional memory | [consolidation](physical_model/dmc/experience.py), [study](physical_model/dmc/experience_eval.py) | [paired estimates](physical_model/dmc/results/experience/audit.json), [development and test trials](physical_model/dmc/results/experience/) |
| Table 4, inverse skill | [knowledge network](physical_model/dmc/knowledge.py), [interlock](physical_model/dmc/constraints.py) | [generated expression](physical_model/dmc/results/knowledge/network.json), [paired results](physical_model/dmc/results/knowledge/audit.json) |
| Table 5, scale | [parameter check](audit_release.py) | Instantiate the specialists and advisor. Count the external state dictionary separately. |
| Section 9, Push-T | [training](review/audit/run.py), [groups](review/audit/groups.py) | [individual trials](review/audit/results/trials.csv), [paired scores](review/audit/results/score.json), [grouped results](review/audit/results/grouped/scores.json) |
| Table 6, weak drive | [probe and rescale](physical_model/dmc/transfer_swing.py) | [trial returns](physical_model/dmc/results/transfer/swing.json) |
| Table 7, observation noise | [observer](physical_model/dmc/partial_bench.py) | [POPGym records](physical_model/dmc/results/general/partial.json) |
| Table 8, generalization | [mixture](physical_model/dmc/general_bench.py) | [scores](physical_model/dmc/results/general/scores.csv), [additional tasks](physical_model/dmc/results/general/summary.json) |
| Appendix A, recursive growth | [generator](physical_model/hierarchy/learn.py) | [ablation](physical_model/hierarchy/results/audit.json), [trials](physical_model/hierarchy/results/trials.csv) |

For the frozen specialist, run `python -m physical_model.dmc.frozen_bench`. The gains come from 128 source episodes and the approach from a separate 16. The 80 calibration episodes contribute to the optional inverse correction. The exception rule in Figure 7 was selected on 192 development runs and evaluated with separate source models. To reconstruct the rule history and paired intervals from those files, run `python -m physical_model.dmc.experience_audit`.

The `frozen` column in [general scores](physical_model/dmc/results/general/scores.csv) is a control from the general prediction experiment. Use [frozen.json](physical_model/dmc/results/general/frozen.json) for the specialist in Section 5. The two controllers have different training histories.

Run `python -m physical_model.dmc.knowledge_eval` to refit the inverse law and re-run its closed-loop evaluations using the bundled plans. Run `python -m physical_model.dmc.transfer_eval` to repeat the interface experiment. These scripts compare existing records for equality. Work in a separate clone for new experiments. The additional environment adapters require POPGym 1.0.7, OGBench 1.2.2 and Meta-World 3.1.2. They use task-specific assumptions and do not constitute official leaderboard submissions.

The historical Push-T and exploratory growth scripts depend on external data, previous-stage caches and manifests that are not all in this public snapshot. Tables can be checked from the included data. A complete regeneration of those historical runs from a clean checkout is not supported. Do not use early full-file normalization scores as blind tests.

## Assets and attribution

The MIT license applies to original Fakeboy material. Third-party software, publications, models and datasets retain their own terms. No external checkpoint or raw training dataset is included. The LeWM comparison uses [LeWorldModel](https://github.com/lucas-maes/le-wm), [the published checkpoint](https://huggingface.co/quentinll/lewm-pusht), [the dataset](https://huggingface.co/datasets/quentinll/lewm-pusht) and Stable Worldmodel 0.1.1. See [asset hashes](physical_model/benchmarks/fetch.py). To check an independently obtained, trusted checkpoint, use `python audit_release.py --parameters --checkpoint PATH_TO_WEIGHTS`. The expected tensor count excludes running statistics and batch counters.

External comparison columns come from [DreamerV3](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c/scores) and [TD-MPC2](https://github.com/nicklashansen/tdmpc2/tree/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/results). To retrieve author curves locally, run `python -m physical_model.dmc.references` before `python -m physical_model.dmc.audit`. The fetcher requires curl and network access.

Environment projects include [dm_control](https://github.com/google-deepmind/dm_control), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [MuJoCo](https://github.com/google-deepmind/mujoco), [POPGym](https://github.com/proroklab/popgym), [OGBench](https://github.com/seohongpark/ogbench) and [Meta-World](https://github.com/Farama-Foundation/Metaworld). Please cite the original works when reusing an experiment.

The editable [paper source](paper/fakeboy.html) uses an original single-column preprint layout. Keep all nine SVG files beside it. The [body](paper/framework.svg), [execution paths](paper/loops.svg) and [module atlas](paper/architecture.svg) illustrate different levels of the design. Print in Chromium with CSS paper size, backgrounds enabled, no extra headers and 100% scaling. The supplied 16-page PDF uses Windows fonts including Georgia, Baskerville Old Face and Cambria. Font substitution may change line breaks.
