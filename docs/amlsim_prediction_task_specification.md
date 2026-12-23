# AMLSim prediction task specification

**Status:** task definitions reviewed on 2026-12-23. No model trained. The account target and event timing remain provisional.

## Data boundary and unit

This specification applies only to the IBM AMLSim 20K sample `20K_fanin200cycle200.tgz` and its project-owned prepared copy. It is separate from SynthAML. The graph is directed from `sourceNodeId` to `targetNodeId`; transaction rows are edges with observed numeric `value` and integer relative simulation `time`. There is no native transaction ID, transaction-level label, sample-specific generation manifest, or calendar mapping. `transaction_row` is an internal row locator only.

`nodes.csv.isFraud` is a retrospective provisional account label (1,804 positives) with unresolved semantics and a metadata mismatch (1,803 declared). `fraudStep` is unverified, has 906 positive accounts at `-1`, and is forbidden from model inputs. Neither field establishes a per-transaction event or a verified first onset. See [`docs/amlsim-label-semantics.md`](amlsim-label-semantics.md) and [`reports/amlsim_temporal_integrity_audit.md`](../reports/amlsim_temporal_integrity_audit.md).

## Currently supportable tasks

| Task | Support | Conditions and interpretation |
| --- | --- | --- |
| Relative-step descriptive graph analysis | **Supported now** | Report observed rows, activity, components, degree and structural motifs by step. Treat steps as ordered simulation indices, not dates or days. |
| Topology-only structural motif inspection | **Supported now** | Describe graph shapes such as fan-in-like structures or directed cycles. Do not call a motif suspicious, generated fraud, or a detected AML pattern without ground-truth linkage. |
| Static transductive account classification against `isFraud` | **Exploratory only; possible with explicit caveats** | Final snapshot and provisional labels only. Hold out target labels from features/message passing; exclude `fraudStep`; report the metadata mismatch, isolates, class imbalance and synthetic scope. This does not evaluate early detection or temporal generalization. |
| Unsupervised account activity/structure ranking | **Supported as descriptive ranking** | Scores can reflect observed activity/structure only and must not be named fraud probabilities or verified alerts. |

A static classification experiment is not a substitute for the temporal task. Any future experiment must define graph visibility, label access, target population and metric denominator before training.

## Tasks not supported by current evidence

- Predicting which account will become fraud/SAR in a future period, or detecting first pattern entry early: onset and label-availability time are unknown.
- Classifying transaction rows as laundering/fraud: transaction rows have no transaction-level ground truth.
- Claiming when a generated cycle/fan-in pattern first becomes observable: the archive has no pattern IDs, member mappings, or event labels tying structural motifs to generated patterns.
- Treating `fraudStep` as an event timestamp or using it as a feature: its meaning and availability are unverified.
- Mapping steps to days/calendar dates, inferring event duration, or claiming cross-dataset/generalization performance.
- Using final graph degrees, future neighbors/edges, later transaction amounts, or final labels in a point-in-time feature graph.

## Requirements before temporal classification is unlocked

Recover or authoritatively establish all of the following from the archive generator/configuration or equivalent source evidence:

1. Exact semantics of `isFraud` and its relationship to generated pattern membership/SAR status.
2. Per-account first positive pattern-entry step or a defensible label-availability step, with the positive pattern/account membership source.
3. Semantics of `fraudStep`, including the `-1` positive cases, before considering it even as target-construction evidence.
4. Whether accounts/transactions are observable at each relative step and the intended prediction population (already observed accounts, cold-start accounts, or both).
5. The exact split/window protocol and class counts per window. Step duration is not necessary for a purely relative-step forecast, but must be documented if calendar interpretation is attempted.
6. Confirmation that no future-edge or future-label information enters feature calculation, graph construction, message passing, normalization, or hyperparameter selection.

If onset labels cannot be established, keep temporal classification blocked. Do not infer event-onset labels from motif appearance, `fraudStep` names, or final `isFraud` labels.

## Conditional leakage-safe temporal design

This is a candidate protocol, **not executable until onset ground truth and account eligibility are resolved**. It uses only the observed step axis and does not call any step a day.

| Partition | Feature snapshot includes edges through | Target window (relative steps) |
| --- | ---: | --- |
| Train | 59 | 60–89 |
| Validation | 89 | 90–119 |
| Test | 119 | 120–149 |

For each cutoff:

- Construct a directed snapshot from rows with `time <= cutoff`, preserving edge multiplicity and documenting whether exact duplicate rows remain represented. Use account attributes and transaction histories available by that cutoff only.
- Define a positive as an eligible account whose **authoritatively verified first** positive-pattern entry occurs within the next target window. Define negative/censored cases only when source evidence shows no entry during that window. Do not treat absence of observed positives as a confirmed negative without this evidence.
- Freeze graph construction at the cutoff. Exclude every later edge, endpoint, value, degree, centrality, or message from the input graph. Future-window edges may be used only to construct validated targets, never as model inputs.
- Exclude `isFraud` and `fraudStep` from input features. Use `isFraud` only if its label meaning is verified and the target construction explicitly requires it; otherwise it is not a temporal label. Account identifiers are graph keys, not numeric predictive features.
- State whether evaluation is limited to accounts already seen by the cutoff. If later first-seen accounts are included, define and report a separate cold-start cohort and ensure the model receives no unavailable account features.
- Fit all transforms on training data; choose model/hyperparameters using validation only; evaluate the frozen final choice on test once. Report account counts and class prevalence per horizon, coverage/censoring, PR-AUC, precision, recall, F1, confusion matrix and false-positive rate at a documented threshold.
- Compare conventional and graph approaches on the same eligible account sets, cutoffs, target labels and metrics. A graph model may use only the cutoff graph; it must not receive target-window edges.

The proposed 30-step horizons are a planning convention and require class-support and censoring checks. If a different horizon is selected after provenance review, record why and recalculate all targets from authoritative source records.

## Static exploratory benchmark protocol (if separately approved for implementation)

A static account classification task can use the terminal graph and `isFraud` as a provisional endpoint for methodological exploration only. Specify transductive versus inductive setup. In a transductive setup, graph topology may be visible but held-out labels and label-derived attributes must not be exposed; describe whether message passing across all unlabeled nodes is allowed. Use a node-level train/validation/test label split with a fixed seed and report class counts. Exclude `fraudStep`, IDs as ordinary features, and any target-derived fields. Use identical data and metrics for non-graph and graph baselines. Do not describe the result as temporal detection, real-world fraud accuracy, or proof that topology finds laundering.

Given the unresolved target semantics, metadata mismatch and small synthetic sample, retain `isFraud` as provisional and interpret every static result as a dataset-specific exploratory benchmark.

## Current decision

**No leakage-safe temporal account-classification task is currently established.** Descriptive time-indexed graph analysis is valid. Static transductive classification against `isFraud` is conditionally supportable as an exploratory benchmark with explicit caveats. Transaction-level classification, onset detection, and time-of-first-suspicious-pattern claims are unsupported. No model training should begin until the provenance and target-definition gate above is satisfied.
