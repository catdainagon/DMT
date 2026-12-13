# Sparse DMT

> **Full code available soon.** The manuscript *Dual-endpoint multiscale unbalanced transport for anti-money-laundering detection* is under review at *Expert Systems with Applications* (ESWA). We plan to release the complete training and evaluation code after peer review. The three Python files in this repository define the Sparse DMT architecture.

Sparse DMT scores an individual payment using two views of the transaction history.

- **Sender.** How much of this payment could earlier receipts cover, given the other payments drawing on those receipts?
- **Receiver.** How much of the money received before this payment had already flowed out?

The model estimates plausible allocations of funds. These allocations cannot establish where a payment actually came from.

## Architecture

Each payment passes through two predictors. They use the same observed information and differ in how they normalize the cost of matching receipts to outflows. Each predictor has its own endpoint encoder, selected concepts and tree model.

```mermaid
flowchart TD
    A["Payment and earlier events at both endpoints"] --> B["Live cost normalization"]
    A --> C["Frozen-reference cost normalization"]
    B --> D["Sender and receiver allocations"]
    C --> E["Sender and receiver allocations"]
    D --> F["Selected endpoint concepts"]
    E --> G["Selected endpoint concepts"]
    F --> H["Tree model with its own context score"]
    G --> I["Tree model with its own context score"]
    J["Observed payment, history and opportunity features"] --> H
    J --> I
    H --> K["Mean of the two logits"]
    I --> K
```

### 1. Match receipts to later outflows

[endpoint.py](endpoint.py) defines the input ledger, event encoder and unbalanced optimal transport solver. The sender ledger includes the payment being scored as an outflow. The receiver ledger ends immediately before that payment.

A shared network encodes the events at both endpoints. For each possible match, a second network scores the event pair using the two embeddings, the log amount ratio, the gap in timestamp ranks and an indicator for a shared payment channel. An outflow can draw on at most 12 earlier positive receipts with the lowest costs. Events at the same timestamp cannot fund one another.

The **live** predictor scales costs by the current encoder’s mean cost over admitted pairs. The **frozen-reference** predictor gets that mean from a fixed copy of the initial encoder. Its active encoder can still learn. Both predictors add 0.08 to the pair cost and to the reference mean before taking their ratio.

Each predictor solves one 720-hour allocation at each endpoint. The solver uses 60 log-domain updates, an entropy weight of 0.08, a marginal penalty of 0.60 and a residual edge cost of 1. Row and column corrections ensure that allocated funds stay within the amounts received and paid. Residuals record amounts left unmatched.

### 2. Summarize the allocations and select concepts

[concepts.py](concepts.py) derives the 6-, 24-, 168- and 720-hour summaries from the same allocation. For example, if a receipt from eight hours ago covers 30% of the current payment, it contributes zero to 6-hour coverage and 30 percentage points to 24-hour coverage. Both views use the same assigned amount.

The 34 candidate concepts describe funding coverage, receiver turnover, unmatched amounts and how widely the assigned funds are spread. Some summaries give more weight to recent activity, measured in elapsed time or transaction steps. Others express activity relative to the amounts available at that endpoint.

`ConceptMap.fit` transforms positive values into smooth weighted ranks and preserves zeros. It then divides the chronological fitting rows into four blocks. A concept qualifies only when the difference between its weighted class means has the same nonzero sign in every block. The model ranks qualifying concepts by their smallest absolute standardized difference across blocks and keeps up to the specified quota. The selection stays fixed during scoring.

### 3. Score the payment

[sparse_dmt.py](sparse_dmt.py) combines the selected concepts with observed attributes, history, availability indicators, capacity bounds and counts. The allocation reaches the tree models through endpoint summaries. Individual flow cells stay out of the classifier. Links through third accounts contribute only observed features.

Each predictor evaluates its first 200 trees on the current inputs. Later trees can use that score as context. The initial trees contribute once to the final logit. Smooth routing at eligible concept and context splits lets the training loss update the endpoint encoder while the tree structure stays fixed.

`SparseDMT` returns the arithmetic mean of the two logits. Higher scores rank payments higher for review. A calibrated probability requires a separate calibration step.

## Using the code

The modules use Python, PyTorch and NumPy. Start with `SparseDMT` in [sparse_dmt.py](sparse_dmt.py). The example assumes that fitted states and input tensors are already in memory. Fitted weights and the data pipeline are outside this release.

Each state supplies the endpoint settings, normalization policy, encoder weights, rank map, feature mask and fitted tree paths. `Policy.from_fitted` assembles one predictor from these components. `SparseDMT.from_fitted` takes the live state first and the frozen-reference state second.

```python
import torch
from sparse_dmt import SparseDMT

model = SparseDMT.from_fitted(
    live_state, frozen_state, amount_center, amount_scale
).eval()

with torch.inference_mode():
    result = model(ledger, observed, bridge_context, counts, explain=True)

scores = result["logit"]
receipt_contributions = result["live"]["flow"][:, 0, :, -1]
selected = result["live"]["selected"]
```

| Input | Expected contents |
| --- | --- |
| `ledger` | A [`Ledger`](endpoint.py) with the query and chronological event tensors. Role 0 is the sender and role 1 is the receiver. Ages are in seconds. |
| `observed` | One encoded row per payment, with the width expected by both tree models. |
| `bridge_context` | 40 observed fields per payment describing possible links through third accounts. |
| `counts` | 104 counts per payment, covering 40 endpoint and 64 third-account opportunities. |

With `explain=True`, the `live` and `frozen` entries expose each predictor’s allocation, admissible matches, raw and ranked concepts, selection mask, context score and logit. The final sender column in `flow` gives each receipt’s contribution to the payment in normalized ledger units. With the default `explain=False`, the model returns only the score tensor.
