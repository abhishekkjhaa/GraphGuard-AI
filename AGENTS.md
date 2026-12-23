# GraphGuard AI Engineering and Product Guidelines

This file is the permanent engineering and product development standard for GraphGuard AI. It applies to the full repository and all contributors, agents, scripts, notebooks, and generated artifacts. Follow it for every change. If repository-specific instructions are added in nested `AGENTS.md` files, follow them together with this root guide; resolve conflicts in favor of the more restrictive data integrity and preservation requirements here.

## 1. Product purpose and principles

GraphGuard AI is a research and demonstration application for exploring synthetic anti-money-laundering (AML) alerts, evaluating fraud detection methods, and inspecting graph signals. The supplied SynthAML data is synthetic AML data, not actual customer banking records. Never describe it as real customer or production bank data.

The product must make analytical evidence understandable and traceable. Clearly distinguish observed data, computed results, model outputs, user-selected settings, and illustrative examples. A score is a review aid; do not represent it as proof of fraud or use it to make an unreviewed consequential decision.

## 2. Software architecture

Use a modular, scalable, maintainable architecture. Keep clear boundaries between:

- data loading, validation, profiling, and preprocessing;
- feature engineering and feature metadata;
- graph construction and graph feature generation;
- conventional machine learning models and any graph-based models;
- experiment configuration, training, and model evaluation;
- backend API routes, schemas, and application services;
- frontend pages, reusable components, state, and API clients; and
- automated tests, fixtures, and documentation.

Use small, cohesive modules with explicit inputs and outputs. Keep API route handlers thin and put reusable domain logic in services. Avoid monolithic files, duplicated transformations, hidden global state, and coupling UI components directly to storage or model internals. Use clear names, type hints in Python and TypeScript, meaningful docstrings or comments where they explain intent, and consistent formatting. Make configuration explicit and validate it at startup or at the relevant boundary.

Document important architectural decisions briefly in the README or an architecture note, including why the choice fits the current dataset and what would change for production scale.

## 3. Data integrity, privacy, and preservation

Inspect existing files and data before changing project code or configuration. Preserve the existing SynthAML dataset and important user files. Never delete, replace, silently regenerate, or modify original datasets, trained models, reports, or other important files without the user's explicit approval. Derived data must be written to a clearly named output or cache location and must be reproducible from documented inputs.

Validate expected columns, types, target values, missing values, duplicate identifiers, date ranges, and invalid numeric values. Fail clearly when required data is absent or malformed; do not silently substitute fake data or hide errors. Do not log sensitive row-level content unnecessarily. Never commit API keys, credentials, personal information, or restricted datasets. Provide a useful `.gitignore` that excludes secrets, environments, caches, large data, and generated artifacts while retaining needed configuration templates.

Document the exact dataset source and any known schema assumptions when known. Do not invent provenance details. Describe SynthAML as synthetic AML data and record that synthetic patterns may not represent real-world banking behavior.

## 4. Machine learning integrity and evaluation

Never fabricate datasets, predictions, metrics, charts, model comparisons, or experimental results. Every displayed metric must be computed from a named dataset split and actual model output, or explicitly labelled illustrative. Surface the sample count, positive class, threshold, split method, and relevant configuration alongside results so they can be interpreted.

Prevent target leakage and look-ahead leakage. Exclude target-derived columns from features. Fit preprocessing only on training data and apply the fitted transforms to validation/test data. Treat dates and identifiers deliberately: identifiers are not predictive features by default; date-derived features and splitting must be justified and documented. For time-dependent data, prefer chronological validation that trains only on earlier observations and evaluates on later observations. If a non-temporal split is used, explain why it is appropriate and make it reproducible.

Account for class imbalance. Report class counts and use appropriate baselines, weighting, sampling, or threshold analysis without contaminating evaluation data. Report PR-AUC (average precision), precision, recall, F1, confusion matrix, and false-positive rate where appropriate. ROC-AUC may supplement but must not replace PR-AUC for imbalanced detection. State whether metrics are threshold-dependent and document the threshold. Do not tune a threshold on the final test set.

Compare conventional ML and graph-based approaches fairly: use identical eligible records, label definitions, temporal cutoffs, and evaluation metrics; fit graph construction and graph-derived features without using future or held-out labels; disclose graph coverage and information available at prediction time. Do not claim graph superiority based on incomparable splits or information leakage. If the dataset contains only alert summaries and no entity or transaction endpoints, call any constructed graph a similarity graph and state that edges do not represent money flows or counterparties.

Make experiments reproducible with fixed random seeds where applicable, documented dependency versions, configuration values, and clear data split definitions. Persist enough metadata to reproduce results, without overwriting user artifacts.

## 5. Backend and API

Expose functionality through typed, documented API contracts. Validate query parameters and request bodies, return consistent response shapes, and use appropriate HTTP status codes. Handle missing data, invalid inputs, model-not-ready states, and internal failures with clear messages that do not disclose secrets or stack traces. Keep CORS and host settings configurable and restrictive outside local development. Add health and readiness endpoints where useful. Do not return fabricated fallback data on service errors.

For model training and scoring, return or expose the model version/configuration, dataset/split context, decision threshold, and relevant metrics. Avoid blocking request handlers for long-running work; introduce background jobs only when justified by actual runtime needs.

## 6. Frontend and UI/UX

Build a professional fintech-grade interface with a consistent design system for typography, spacing, color, borders, and interaction states. Prioritize a guided workflow, minimal clicks, clear navigation, and plain-language explanations suited to first-time users. Keep the interface responsive across supported viewport sizes and accessible by keyboard and assistive technologies. Use semantic elements, visible focus, sufficient contrast, labels for controls, and text alternatives for meaningful graphics.

Every dashboard result must come from a real backend response or be clearly marked illustrative. Do not hard-code sample metrics as if they were live results. Show relevant dataset context and explain terms such as risk score, threshold, PR-AUC, and graph similarity. Include loading, empty, success, and error states. Preserve user selections where practical, prevent duplicate submissions during requests, and provide useful recovery actions when a request fails. Avoid decorative charts that imply unsupported facts.

## 7. Reproducibility, testing, and completion criteria

Write meaningful unit tests for data validation, feature transforms, graph construction, metrics, and edge cases. Add integration tests for API behavior and representative end-to-end workflow tests for major product features. Use small synthetic test fixtures; never overwrite or alter the supplied dataset for tests. Tests must verify actual behavior, including failure states, rather than only checking that functions run.

Validate data pipelines and API response schemas. Test each major component after implementation and report exact commands and outcomes. Do not call a feature complete until its relevant tests pass. If tests cannot run, state why and identify what remains unverified. Do not weaken or remove tests simply to make a change pass; fix the implementation or document a justified limitation.

Keep setup straightforward and document supported runtime versions, dependency installation, data placement, configuration, API start, frontend start, and test commands. Pin or constrain dependencies sufficiently for reproducibility and update dependency documentation when packages change.

## 8. GitHub and documentation quality

Maintain a professional README with product purpose, current feature status, repository architecture, setup, configuration, dataset description, methodology, validation strategy, results when actually measured, known limitations, and screenshots when available. Screenshots must show the real application and must not be represented as evidence for uncomputed metrics. Include dependency and configuration files and a useful `.gitignore`.

Document limitations and assumptions, including synthetic data limitations, label semantics, alert-level versus transaction-level granularity, graph interpretation, validation design, and intended use. Keep documentation synchronized with behavior. Do not claim unsupported compliance, production readiness, real-world performance, or causal explanations.

## 9. Incremental development and change safety

Before making changes, inspect repository structure, existing code, data, and relevant instructions. Report the current structure before major architectural changes. Work in small, reviewable steps and preserve unrelated work. Avoid broad rewrites when a focused change is sufficient. Do not overwrite important files or delete files/data without the user's explicit approval.

For each change, explain the purpose and any material architectural decision briefly, run the relevant tests or checks, and report what changed, what was tested, exact results, and outstanding issues. Keep all project files and generated project artifacts inside the GraphGuard AI project directory unless the user directs otherwise.

## 10. Definition of done

A feature is complete only when its implementation is connected end to end, its displayed results are backed by real computation, loading/empty/success/error states are covered, relevant automated tests pass, documentation and configuration are updated, and known limitations are stated. A code change that has not been tested is unfinished and must be described as such.
## 11. Free GPU training and portable experiments

Use free GPU resources exclusively. Kaggle Notebooks is the primary training platform; Google Colab's free tier is the backup. Do not add paid cloud infrastructure, paid GPU services, paid subscriptions, or dependencies that require a paid training service. Keep training workflows portable between Kaggle and free Colab, and runnable on CPU where feasible. Clearly document platform-specific limits and setup steps without promising quota or availability.

Keep model training and experiment orchestration separate from local application inference. Training code must live in a notebook or dedicated training package, produce a versioned, documented artifact and metadata, and avoid coupling the local FastAPI application to a notebook runtime. The local application should load a compatible saved artifact or run a deliberately lightweight CPU inference path; it must never silently start cloud training. Make artifact compatibility, feature schema version, preprocessing, model configuration, threshold, and training data/split provenance explicit.

Use GPUs only for model families and operations that benefit meaningfully from GPU acceleration. Prefer CPU for linear models, tree models, small datasets, and other workloads where GPU transfer and setup overhead outweigh benefits. Before selecting a GPU model, confirm framework and accelerator compatibility in the chosen free notebook environment. Avoid unnecessary copies and oversized batches; monitor memory and use mixed precision only when supported and numerically appropriate.

Make training reproducible with recorded random seeds, configuration, dependency versions, dataset identity, feature schema version, validation strategy, and actual runtime/environment details. Design longer runs to recover from interruption: save checkpoints at sensible intervals, write artifacts atomically, retain the last known good checkpoint, and document resume behavior. Checkpointing must not overwrite source data or unrelated user artifacts. Keep notebook outputs and derived artifacts clearly named and separate from the original dataset.

Do not begin any cloud training until all of the following are established and documented: (1) inspection and integrity checks of the data, (2) a versioned feature schema and target definition, (3) graph construction and the information available at prediction time, where graph methods are used, and (4) a justified leakage-safe validation strategy, including temporal boundaries and class-imbalance metrics. Report this gate as incomplete and do not launch training if any item remains unresolved. Until this gate is met, local code may be developed and small CPU checks may be used to validate pipeline mechanics; they must not be presented as cloud training results.
## 12. Separate SynthAML and IBM AMLSim data products

GraphGuard AI has two officially selected datasets with different prediction units and independent pipelines:

- **SynthAML** is the existing alert-level supervised dataset. Preserve `data/full_merged.parquet` in place. Its pipeline owns alert-summary validation, target semantics, chronological classification, and temporal evaluation. Do not move, overwrite, relabel, or regenerate this file without explicit user approval.
- **IBM AMLSim** is a simulator/source repository and future account-level transaction network dataset. Its source checkout is at `data/raw/amlsim/`. Keep upstream source files untouched. Account nodes, transaction edges, event times, and AML typology/SAR labels must be inspected and documented before defining its graph pipeline.

Keep raw inputs, feature schemas, split plans, artifacts, metrics, and evaluation reports dataset-specific. Prefer explicit packages or namespaces such as `src/synthaml/` and `src/amlsim/`, and independent configurations and model artifacts. Shared helpers may contain only dataset-agnostic behavior with tests proving they preserve each dataset's schema. Never concatenate records, pool labels, align feature columns, or train a joint model across these datasets without a documented, justified methodology and explicit user direction. Never imply cross-dataset transfer or generalization without an actual leakage-safe evaluation on both datasets.

The SynthAML alert-level task and AMLSim account/transaction graph task are complementary and are not directly comparable by default. Record label meanings, unit of prediction, graph construction time, eligible entities, and metric definitions separately. Build AMLSim account networks from documented account/transaction fields; keep edge direction, time, amount, and typology labels explicit. Prevent future-edge and label leakage in temporal graph splits.

Prepare AMLSim graph work for NetworkX and, when the dataset and task justify it, PyTorch Geometric implementations of GraphSAGE and graph attention networks (GAT). NetworkX is suitable for graph construction, validation, descriptive statistics, and smaller graph experiments. PyTorch Geometric and GPU-dependent training belong in the portable Kaggle/free-Colab training environment and must use free GPU resources only. Do not add or install GPU libraries, change vendored AMLSim dependencies, or start model training before inspecting the data/schema and approving a graph validation plan.

`data/raw/amlsim/` currently contains the shallow official IBM-Labs AMLSim source clone on `master`, not a generated GraphGuard training dataset. Do not treat upstream example bundles or configs as evaluated project data. Do not edit, clean, regenerate, or extract the upstream sample archives as part of repository inspection. Any future project-generated AMLSim output must be written to a separate project-owned directory such as `data/processed/amlsim/` or `outputs/amlsim/`, never into or over the source checkout.

## 13. AMLSim acquisition and readiness gate

Before generating or downloading AMLSim transaction data, document its exact upstream source/revision, sample/configuration, intended scale, file schema, license/usage terms, and integrity hashes. Keep the original SynthAML file unchanged. Start with a small, explicitly selected configuration and estimate account, edge, output-size, and memory costs before scaling up. Preserve source configs; make project-owned copies for any adjustments. Do not run large configurations such as 100K/1M/10M account parameter sets until a small end-to-end sample and resource profile have been reviewed.

The AMLSim checkout must have a compatible isolated toolchain before generation: its README documents Python 3.7, NetworkX 1.11 and Java 8, with additional Python/Java dependencies. Do not assume the host Python/NetworkX/Java versions are compatible, and do not alter the upstream `requirements.txt` or source to make a local installation appear compatible. Prefer a documented isolated environment and verify the exact generator command on a tiny sample before producing a larger graph. Record actual dependency and runtime checks; missing dependencies mean the generator is not ready.

No AMLSim dataset generation, large downloads, graph-model training, or cross-dataset experiments should begin merely because the source repository was cloned. The next action requires a documented data/schema plan and a safe, small configuration. Report what remains unverified before starting it.
