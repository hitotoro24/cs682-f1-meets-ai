# Poster walkthrough: data → prediction → decision → race outcome
Updated 2026-11-30 (UTC). Companion to the local `experiment/poster-mlp-gru` bundle, head `cc0a6ff94295fcbb59eaaabe37c6a63ccb6c3613`. This document records saved experimental evidence, not a fresh rerun or a change to the model. Poster deadline: Dec 2, 10 AM EST.

## 1. Research question and scope
Can a supervised network predict historical pit timing, and does giving it a sequence of past lap observations rather than the current decision state improve predictive or simulated strategic performance? The proposal additionally asks about starting positions and safety-car conditions. Those comparisons are not yet complete. Compound choice is currently a fixed rule, not a learned output.

## 2. One real observation (read notebook 01 first)
At the start of Verstappen's lap 13 in the 2019 British GP: 12 of 52 laps completed, previous position 4 of 20, no completed stops. The three constructed inputs are (12/52, 4/20, 0). Race progress is completed lap fraction, not elapsed time or time lost. Position fraction is rank/starting field size; lower means nearer the front. Prior stops is a count. The target is 1 because he pitted during lap 13; this label is only known afterwards. At lap 14 prior stops becomes 1. Using the current lap's updated count together with the prior count would reveal the outcome before the prediction, an example of data leakage.

## 3. Models (notebook 02)
A multilayer perceptron (MLP) combines the three current inputs with learned weights, biases and a rectified linear activation, followed by a sigmoid to produce a score between zero and one. Eight hidden units give 41 parameters. A gated recurrent unit (GRU) reads five successive decision-state rows (5 x 3) and updates an internal numerical state; eight hidden units and its output layer give 321 parameters. Both predict a binary pit label, not lap time or optimal strategy. The wide MLP has 64 hidden units and 321 parameters; the one-lap GRU has 321 nominal parameters. These controls test whether differences could reflect architecture size or input history. A one-step GRU with zero initial state cannot use recurrent hidden-to-hidden weights in the same manner as a multi-step GRU. Equal parameter count does not prove equal effective capacity. Five laps is a design choice, not an optimized window length.

## 4. How to interpret metrics (notebook 02)
Precision: of predicted pits, proportion that actually pitted. Recall: of actual pits, proportion predicted correctly. F1: harmonic mean of precision and recall, evaluated at a particular cutoff. Average precision: rewards ranking actual pits above non-pits across cutoffs, with the pit prevalence as a no-skill reference. None measures race speed. On 26 held-out races (29,685 driver-laps; 1,007 pit events), saved means across three seeds:
| Model | Average precision | F1 |
|---|---:|---:|
| MLP | .0744 | .1433 |
| Wide MLP | .0761 | .1410 |
| One-lap GRU | .0736 | .1324 |
| Five-lap GRU | .0792 | .1383 |
Reference prevalence .034. The five-lap GRU ranks best in this table; the original MLP has the highest F1. Do not assert equivalence or universal absence of history effects. The saved bootstrap averages scores over seeds before calculating AP, so its intervals describe the ensemble, not exactly the mean individual AP differences. This analysis is optional, and resampling test races cannot replace additional simulator cases.

## 5. From prediction to action (notebook 07)
Threshold = cutoff chosen to turn the score into a binary pit/stay request. The original team's checkpoint was selected by validation binary cross-entropy, then the cutoff by maximum validation F1 (`f1_ai/pit_mlp.py::select_threshold`, `train_baseline.py`). Lower threshold can make the policy pit earlier. At lap 18 in the two saved runs, the identical input (17/52, 1/20, 0) produces score ~0.0804 (8.04%). At cutoff .07818 the policy pits; at .0812055171 it stays. On lap 19 the prior-stop count differs, and the predictions differ. Do not confuse this original checkpoint (Silverstone included in training) with the new comparison checkpoints (Silverstone excluded).

## 6. Simulator (notebooks 03 and 07)
TUM's race simulator advances race states and calculates lap times, positions and pit consequences. Virtual Strategy Engineer (VSE) refers to the existing strategy module/pit-decision interface. Our learned policy is connected through that interface for one driver, while opponents follow their historical schedules. In a historical replay the pit schedule is fixed; in a closed-loop run the model chooses actions and the simulator updates the future state. The saved deterministic threshold replay:
| Policy | Pit laps | Finish | Driver total time (s) |
|---|---|---:|---:|
| Historical replay | 13,20 | 2 | 4890.732 |
| Original MLP, cutoff .0812055 | 19 | 1 | 4888.076 |
| Same weights, cutoff .07818 | 18 | 2 | 4890.966 |
The safety car and simulator following rules contribute to the difference. One case is diagnostic, not proof of real-world superiority. The simulator's historical replay puts Verstappen second rather than his actual fifth. A comparison across independent race configurations and safety-car/start-position conditions is required before stronger claims.

## 7. Dataset status and decisions to reconcile before another training run
The local poster branch uses 187,015 eligible all-driver rows across 171 races (2019–2026): 118 training, 26 validation, 26 test, one dedicated 2019 Silverstone holdout. The original proposal used within-season 70/15/15 splits for 2019–2025, optional 2026 stress test. Project lead requested 25 test and 26 validation races; not implemented here. Do not change splits after observing test results and call that an untouched test.
New teammate contribution: [PR #9](https://github.com/hitotoro24/cs682-f1-meets-ai/pull/9), merged Nov 30 UTC, adds Verstappen-only public Jolpica/FastF1 race records, 88 train races (2019–2023), 22 validation (2024), 21 test (2025), 1 Silverstone holdout; 5,032/1,228/1,257/51 rows respectively. It fits preprocessing on train and has a different feature naming/schema. It is NOT the all-driver experiment or the same checkpoint. Reconcile definitions, availability timing and transformations before combining. This public historical data path does not establish real-time access. A live timing recorder/parser and timestamped prospective predictions must be tested independently; live race is a follow-up, not a poster prerequisite.

## 8. Reading order and evidence
Open the supplied ZIP/bundle locally (not yet pushed as a branch when this note was written). The filenames below refer to that package:
1. notebooks/01_data_and_split_audit.ipynb: read one real row; explain why its label is separate.
2. notebooks/02_mlp_gru_offline_comparison.ipynb: compare outputs and define each metric before interpreting results.
3. notebooks/07_two_threshold_replay.ipynb: trace laps 18–19 and locate the first divergence.
4. notebooks/03_silverstone_policy_evaluation.ipynb: compare new checkpoints and replay; distinguish one race from generalization.
5. notebooks/06_threshold_sensitivity.ipynb: examine failure cases and why prediction and race objectives differ.
6. docs/poster_results_and_defense_qa.md: check interpretations against source tables and decide which claims to present.
Source: compare_models.py, f1_ai/poster_eval.py, f1_ai/threshold_replay.py, docs/experiments/poster_comparison/*.csv. Function documentation should specify purpose, inputs, outputs, shape, units, assumptions and tests. Do not overwrite team implementations.

## 9. Next minimal experiment, subject to project-lead approval
Confirm which dataset and split are the shared team protocol; compare models on the same observations and held-out simulator configurations. Audit available simulator parameter files before promising a full season; record invalid runs and limitations. Freeze decisions before reporting a final test. For each notebook retain actual outputs, exact command, commit, question, method, evidence, limits and a short presentation explanation. No new performance numbers were generated by this documentation commit.
