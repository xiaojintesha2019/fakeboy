# Reproduction and evidence guide

This archive separates arithmetic checks, simulator replays and historical research code. It is a research snapshot. Repeated use of development environments, manually chosen thresholds and limited seeds constrain what the results support.

## Quick checks

From the root, run `python audit_release.py` with Python 3.11. This checks counts against stored trials, including the 25-step goal lag used for Table 3. It does not train the models. Run `python demo.py` with NumPy for a fault and recovery example. The demo uses a previously fitted inverse expression and a synthetic input. It cannot operate a physical device.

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
| Table 1, synthetic fields | [piecewise.py](physical_model/piecewise.py), [growth.py](physical_model/growth.py) | [summary](physical_model/results/summary.json) |
| Table 2, scale | [parameter check](audit_release.py) | Instantiate the specialists and advisor. Count the external state dictionary separately. |
| Table 3, Push-T | [training](review/audit/run.py), [groups](review/audit/groups.py) | [individual trials](review/audit/results/trials.csv), [paired scores](review/audit/results/score.json), [grouped results](review/audit/results/grouped/scores.json) |
| Recursive growth | [generator](physical_model/hierarchy/learn.py) | [ablation](physical_model/hierarchy/results/audit.json), [trials](physical_model/hierarchy/results/trials.csv) |
| Table 4, handoff | [bridge evaluation](physical_model/dmc/bridge_eval.py) | [paired results](physical_model/dmc/results/chains/audit.json) |
| Inverse skill | [knowledge network](physical_model/dmc/knowledge.py) | [generated expression](physical_model/dmc/results/knowledge/network.json), [paired results](physical_model/dmc/results/knowledge/audit.json) |
| Table 5, transfer | [identification](physical_model/dmc/mapping.py) | [target records](physical_model/dmc/results/transfer/) |
| Table 6, generalization | [mixture](physical_model/dmc/general_bench.py) | [scores](physical_model/dmc/results/general/scores.csv), [additional tasks](physical_model/dmc/results/general/summary.json) |

Run `python -m physical_model.dmc.knowledge_eval` to refit the inverse law and re-run its closed-loop evaluations using the bundled plans. Run `python -m physical_model.dmc.transfer_eval` to repeat the interface experiment. These scripts compare existing records for equality. Work in a separate clone for new experiments. The additional environment adapters require POPGym 1.0.7, OGBench 1.2.2 and Meta-World 3.1.2. They use task-specific assumptions and do not constitute official leaderboard submissions.

The historical Push-T and exploratory growth scripts depend on external data, previous-stage caches and manifests that are not all in this public snapshot. Tables can be checked from the included data. A complete regeneration of those historical runs from a clean checkout is not supported. Do not use early full-file normalization scores as blind tests.

## Assets and attribution

The MIT license applies to original Fakeboy material. Third-party software, publications, models and datasets retain their own terms. No external checkpoint or raw training dataset is included. The LeWM comparison uses [LeWorldModel](https://github.com/lucas-maes/le-wm), [the published checkpoint](https://huggingface.co/quentinll/lewm-pusht), [the dataset](https://huggingface.co/datasets/quentinll/lewm-pusht) and Stable Worldmodel 0.1.1. See [asset hashes](physical_model/benchmarks/fetch.py). To check an independently obtained, trusted checkpoint, use `python audit_release.py --parameters --checkpoint PATH_TO_WEIGHTS`. The expected tensor count excludes running statistics and batch counters.

External comparison columns come from [DreamerV3](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c/scores) and [TD-MPC2](https://github.com/nicklashansen/tdmpc2/tree/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/results). To retrieve author curves locally, run `python -m physical_model.dmc.references` before `python -m physical_model.dmc.audit`. The fetcher requires curl and network access.

Environment projects include [dm_control](https://github.com/google-deepmind/dm_control), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium), [MuJoCo](https://github.com/google-deepmind/mujoco), [POPGym](https://github.com/proroklab/popgym), [OGBench](https://github.com/seohongpark/ogbench) and [Meta-World](https://github.com/Farama-Foundation/Metaworld). Please cite the original works when reusing an experiment.

The editable [paper source](paper/fakeboy.html) uses an original single-column preprint layout. Keep [the vector diagram](paper/framework.svg) beside it. Print in Chromium with CSS paper size, backgrounds enabled, no extra headers and 100% scaling.
