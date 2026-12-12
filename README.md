# DMT

Dual-endpoint multiscale unbalanced transport (DMT) scores individual payments for anti-money-laundering research. At the sender, the model estimates how much of a payment could be funded by earlier receipts, accounting for other outflows that draw on the same funds. At the receiver, it estimates how much of the money received before the payment had already flowed out.

**Code availability.** The manuscript *Dual-endpoint multiscale unbalanced transport for anti-money-laundering detection* is under review at *Expert Systems with Applications* (ESWA). This repository currently contains the README and [license](LICENSE). We plan to release the full training code after peer review.

## Four-expert DMT

In the model, a learned gate assigns a weight to each expert's logit for the payment being scored.

| Expert | What it uses |
| --- | --- |
| Tabular | Piecewise-linear embeddings of payment attributes and historical summaries. |
| Temporal | A GRU or causal Transformer encodes each endpoint's history. Attention weights depend on both the payment and each earlier event. |
| Transport | A learned allocation from earlier inflows to later outflows at each endpoint, solved separately over 6, 24, 168 and 720 hours. The payment being scored enters the sender allocation as an outflow. The receiver allocation uses only earlier transactions. |
| Concept | Twelve quantities derived from the allocations. They include sender funding coverage and receiver turnover at each horizon, plus residual funding, unexplained outflow and fragmentation at the longest horizon. |

## Sparse DMT in the manuscript revision

For each payment, each of the two sparse DMT predictors solves one 720-hour allocation per endpoint and derives the shorter-window summaries from that plan. The predictors use direct allocations and retain endpoint summaries whose association with the label has the same sign in four chronological training blocks. Both use observed links through third accounts and omit the learned allocation features and concepts for those links.

One predictor normalizes costs using the current encoder and the other uses a frozen reference encoder. The final score averages the logits of their tree models. Evaluation of sparse DMT so far uses development data.

## Four-expert benchmark design

The benchmark uses four synthetic transaction datasets. Three come from public releases. The fourth is generated from profiles in `configs/amlsim/`, with the generator version and realized population counts recorded for each run. [TransXion](https://github.com/chaos-max/TransXion) · [AMLNet v2.0](https://zenodo.org/records/21237971) · [IBM HI-Small](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) · [AMLSim generator](https://github.com/IBM/AMLSim)

Alongside DMT, the suite includes a model with both the transport and concept paths removed, a variant that uses deterministic allocation proxies, and 19 comparators.

| Group | Comparators |
| --- | --- |
| Tabular and history (5) | Logistic regression and XGBoost on raw attributes, XGBoost and LightGBM on history features, and a history-feature MLP. |
| Graph and allocation (7) | GraphSAGE, GAT, TGAT-style and TGN-style models, MultiGIN, a line-graph classifier and a transport-concept classifier. |
| Snapshot (7) | EvolveGCN–GRU and six combinations of a GCN or GAT encoder with a GRU, LSTM or causal Transformer head. |

The graph models use local transaction histories adapted to the payment-scoring task. Evaluation covers average precision, calibration, positives found at fixed alert budgets, variation across training seeds and paired bootstrap intervals.

For each payment, the default pipeline builds same-currency histories from strictly earlier transactions and fits preprocessing statistics on training data. When a group of positive transactions crosses a partition boundary, the default excludes the affected transactions from prediction targets. Earlier transactions in that group can still appear in a later payment's history. This rule uses labels to define the retrospective benchmark population. The `purge` stage compares alternative rules for targets and histories.

## Running the four-expert benchmark after release

### Environment

Use Python 3.11 or later. The reference Apple Silicon environment uses native ARM64 Python 3.12. From the directory containing `setup.sh` and `run.sh`, run

```bash
bash setup.sh
./run.sh doctor
```

Setup creates `.venv`, installs `requirements-tested.txt`, checks dependencies and runs the tests. The broader package bounds are in `requirements.txt`. The resolved Apple Silicon environment is in `requirements-lock-macos-arm64-py312.txt`. Set `AML_PYTHON` to choose an interpreter. Use `bash setup.sh --recreate` to rebuild the environment and preserve the previous installation.

Generating AMLSim data requires a Java 8 JDK, Maven, Git and MASON 20. The setup checks these tools separately.

### Development check

For a short run on IBM HI-Small, use

```bash
./run.sh --suite full --datasets ibm_hi_small \
  --development --max-targets 8000 --max-epochs 1 --seeds 11 \
  --stages primary diagnostics analysis --run-name development_check
```

Development mode selects a target subset enriched for positive labels and marks its outputs `pipeline_validation_only`. Its scores apply to that subset. Omit `--development` to evaluate the full eligible benchmark population.

### Full benchmark

Preview the fit count, then start a named run across all four datasets.

```bash
./run.sh --suite full --dry-run
./run.sh --suite full --run-name full_benchmark
```

The default plan schedules 1,308 training fits, including final fits across five seeds and the sensitivity studies. The workflow acquires missing data, prepares histories and features, selects configurations, fits the models, calibrates predictions and exports the analyses. Use `--datasets` to limit the datasets and `--stages` to select stages.

| Stage | Purpose |
| --- | --- |
| `primary` | Select configurations and train the final models. |
| `purge` | Compare rules for excluding targets and historical context. |
| `sensitivity` | Vary DMT's history length and transport parameters. |
| `diagnostics` | Inspect example allocations, concept agreement and solver accuracy. |
| `analysis` | Evaluate ensembles, uncertainty, calibration and subgroups. |

Later stages use the selections and outputs from `primary`. To resume, keep the dependency environment fixed and repeat the command. Completed jobs are reused when the recorded code, settings and inputs match. Choose a new `--run-name` when changing the experiment configuration.

### Parameter search

The default search uses a compact grid. Bounded random search varies learning rates, network widths, regularization and model-specific settings. Selection uses average precision on the selection partition, with Brier score as the tie-breaker. Calibration and test data are held apart from this search.

```bash
# Select among 20 candidates per model and save the configurations.
./run.sh --suite full --search random --search-trials 20 \
  --search-only --run-name full_random20

# Use the saved selections for the final fits and analyses.
./run.sh --suite full --search random --search-trials 20 \
  --run-name full_random20
```

Edit a copy of `configs/search_space.json` and pass it with `--search-space` to change the ranges. Use `--search-seed` for parameter sampling and `--search-seeds 11 22 33` to fit each candidate with multiple training seeds. Final fits default to seeds 11, 22, 33, 44 and 55. The training budget is set by `--batch-size`, `--patience` and `--max-epochs`. Development mode caps the search at one candidate per model.

### Data and outputs

The release layout places `Data/` and `Experiments/` beside the code directory.

```text
AML/
├── Codes/              # Source, configurations, tests and scripts
├── Data/
│   ├── raw/            # Downloaded source files
│   ├── canonical/      # Canonical transaction tables
│   ├── processed/      # Splits, features, histories and proxies
│   └── generator/      # AMLSim source, environment and generated records
└── Experiments/        # Named runs, checkpoints, predictions and analyses
```

Use `--root` to choose the parent of `Data/` and `Experiments/`. Use `--no-download` when the canonical datasets are already available locally. Public downloads are versioned or checked against a checksum. Each run records source hashes, split membership, model settings, selected configurations, calibration parameters and predictions aligned by transaction.

Within `Codes/`, the model and pipeline live in `aml_pipeline/`, configurations in `configs/`, tests in `tests/` and supporting checks in `scripts/`.

### Hardware and tests

Neural models support `--device auto`, `--device cpu`, `--device mps` and `--device cuda`. Automatic selection uses an available accelerator. Boosting, logistic regression, data preparation and statistical analysis run on the CPU. Each fit records its device and runtime.

On Apple Silicon, MPS uses float32 for model arithmetic. The pipeline computes timestamp order, horizon membership and snapshot boundaries in integer microseconds before transferring data to the device.

```bash
./run.sh test -q
```

Tests cover temporal boundaries, data alignment, model calculations, transport numerics, calibration and resuming interrupted experiments. Native MPS tests run when Metal is available.
