# Fakeboy

## What Should a Body Remember?

*Evolving Local Predictors and Reusing Frozen Motor Skills*

[Read the paper (PDF)](paper/fakeboy.pdf) · [Engineering map](paper/architecture.svg) · [Control loops](paper/loops.svg) · [Reproduce the results](REPRODUCE.md) · [MIT license](LICENSE)

Double the length of a pole and our simulated cart still balances it for 500 steps. Reverse the motor and the same controller lasts **8.7 steps** on average. Give it a few short probes to work out the wiring and it lasts **500 steps** again. All four feedback gains stayed frozen.

Fakeboy explores a question inspired by biological evolution. When the consequences of an action change, which parts of a controller should change with them? We study how local prediction errors can reveal a missing connection, how a planned movement can become a fast response, and when an old skill deserves another chance.

![The anatomy of a correction. Eight engineering functions arranged around a human figure balancing on one foot.](paper/framework.svg)

The figure uses human movement as an analogy. The code tests these ideas in separate simulations.

Our project had an unusual management structure. I was His Excellency GPT’s boss. I paid the bill.

## Try a learned skill

Run the evidence check with a standard Python 3.11 interpreter. The second example uses NumPy and a saved expression learned from 80 probes. It computes a corrected command, inhibits output during a fault and resumes after a reset. Neither command downloads a model.

```sh
python audit_release.py
python -m pip install numpy
python demo.py
```

## What we learned

| Question | Evidence | Limitation |
|---|---|---|
| Can a small model plan contact? | The manual Push-T controller used **29,610 active learned parameters** and solved 535 of 600 trials on 200 tasks. | Engineered geometry, expert waypoints and 9,000 candidate plans per planning cycle. |
| What does a frozen specialist retain? | Mean return of **999.71** on balance and **840.33** on swing-up in the DeepMind Control Suite. | Nine new starts each, familiar dynamics. Swing-up needs a stored approach in addition to the gains. |
| Can a habit admit exceptions? | A frozen rule changed the gain in 16 of 64 trials. Return rose from **807.51 to 840.63**. | The test models learned their own approaches. Direct inverse scaling scored 840.80. |
| Does growth help? | Five-step error fell from 0.0410 to 0.0237 in piecewise force fields. | Push-T differentiation trailed the update-matched network by 0.50 percentage points. |
| Can an interface be recovered? | Remapping frozen gains reached the time limit on 270/270 balance evaluations. | Four known sensor channels and 37–48 probe transitions per configuration and seed. |
| Can a skill be inferred? | A learned inverse reached 839.16 return versus 839.15 for a hand-written expression. | Restricted operators, aligned observations and simulated gain and offset changes. |
| What still fails? | At 70% actuator strength, only 3 of 10 adapted swing-ups finished stable. | Inverse scaling cannot supply unavailable force. |

The public LeWM checkpoint measured locally contains 18,034,478 parameters under our counting convention, about 609 times the active manual Push-T count. LeWM also encodes pixels. Our count excludes image processing, search and an inactive comparison network. We make no claim of equal capability, energy savings or a matched training budget. See [Section 9 and Table 5](paper/fakeboy.pdf).

## When should an old skill take over?

At step 210 the pole is nearly vertical. The two traces below start from the same state and use the same approach. One controller keeps correcting the residual motion. The other allows an older balance skill to take over. Five calls later, the pole falls.

![Recorded orientations and two feedback trajectories from swing-up case 241800](paper/handoff.svg)

This is a particularly large failure. Across [40 paired starts](physical_model/dmc/results/chains/audit.json), 40 finished upright with continued recovery, compared with 35 when handoff was allowed. See the [individual trial](physical_model/dmc/results/chains/bridge-trials-241.json), [conditional memory results](paper/exceptions.svg) and [transfer across nine interfaces](paper/transfer.svg).

## Explore the research

1. **Variation and selection.** [Local units](physical_model/model.py) receive detached messages. [Candidate growth](physical_model/growth.py) uses residuals, validation and rollback. [Muscle dynamics](physical_model/muscle.py) separate fatigue from the cost of structural changes.
2. **Contact planning.** The [visual front end](physical_model/benchmarks/moments.py) extracts geometry. [Specialists](physical_model/benchmarks/central/specialists.py) predict motion. The [advisor](physical_model/benchmarks/dual/controller.py) proposes waypoints. The [audit](review/audit/results/trials.csv) includes controls and failures.
3. **Concept formation.** [Compounds](physical_model/compounds/model.py), [attributes](physical_model/attributes/learn.py) and [recursive units](physical_model/hierarchy/learn.py) expose which computations help on new examples. Only 16 of 34 additional attributes passed the retrospective removal test.
4. **Skill memory.** [Skill extraction](physical_model/dmc/skill.py), [approach planning](physical_model/dmc/chain.py), [experience consolidation](physical_model/dmc/experience.py) and [inverse rule induction](physical_model/dmc/knowledge.py) address separate stages of feedback control.
5. **Boundaries and transfer.** [Counterexample checks](physical_model/dmc/constraints.py) implement a toy interlock. [Interface identification](physical_model/dmc/mapping.py) reuses a frozen balance skill. [Cross-task results](physical_model/dmc/results/general/summary.json) expose the limits of the general predictor.

These are separate experiments. There is no single checkpoint that achieves every result. The software is for simulation and has no hardware safety certification.

## Research status

Independent research preprint, December 2026. GPT assisted coding and writing. The public release includes source, compact model artifacts, selected trial records and known limitations. External datasets and third-party checkpoints must be obtained from their authors. See [reproduction notes and attribution](REPRODUCE.md) and [citation metadata](CITATION.cff).
