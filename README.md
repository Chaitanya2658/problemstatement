# NeuroTrace

**Graph Neural Network-Based Financial Fraud Ring Detection and Investigation Platform.**

NeuroTrace models payment activity as a graph of accounts, devices, beneficiaries, and transactions. A GraphSAGE model scores account-level fraud risk, a Random Forest baseline is evaluated on the same held-out accounts, and investigators review alerts with graph evidence.

Alerts are investigative leads. They are not determinations of guilt.

## What the Demo Covers

1. Load the standard demo, the easier original preset, or upload a CSV.
2. Train GraphSAGE or the baseline on labeled data, or score a new file with a saved run.
3. Receive transaction recommendations:
   - **Fraud detected. BLOCK.** At or above the operating threshold.
   - **HOLD.** The transaction requires manual investigation.
   - **ALLOWED.** The transaction is clear.
   
   These are recommendations derived from account scores. The prototype does not stop live payments.
4. Inspect held-out precision, recall, F1, PR-AUC, ROC-AUC, Precision@K, confusion counts, curves, and hard-negative false positives.
5. Adjust the risk threshold and observe precision and recall changes.
6. Review ring cases, follow money paths, and confirm or dismiss rings with per-account overrides.
7. Review audit history, transaction monitoring, and investigation-case status.
8. Ask NeuroTrace AI about stored accounts, rings, or the latest run.

Without `LLM_API_KEY`, the assistant answers using stored results and built-in notes.

## Architecture

```mermaid
flowchart LR
  UI[React investigation UI] --> API[FastAPI]
  API --> DB[(SQLite)]
  API --> GEN[Synthetic generator]
  API --> CSV[CSV validator]
  GEN --> GRAPH[Heterogeneous graph]
  CSV --> GRAPH
  GRAPH --> PROJ[Account projection]
  PROJ --> GNN[GraphSAGE]
  PROJ --> BASE[Random Forest]
  GNN --> ALERTS[Alerts and evidence]
  BASE --> ALERTS
  ALERTS --> UI
```

### Graph Neural Network Workflow

```mermaid
flowchart TD
  TX[Transactions] --> H[Account, device, beneficiary, transaction nodes]
  H --> E[SENT, RECEIVED, USED_DEVICE, LINKED_BENEFICIARY, PARTICIPATED_IN]
  H --> P[Account projection: transfer or shared device]
  P --> S[GraphSAGE message passing]
  TX --> F[Account features without labels]
  F --> S
  F --> B[Baseline classifier]
```

## Dataset Schema

Required CSV columns:

- `transaction_id`
- `timestamp`
- `source_account`
- `destination_account`
- `amount`

Optional columns:

- `device_id` — Generated automatically if missing.
- `beneficiary_id` — Generated automatically if missing.
- `channel` — Defaults to `unknown`.
- `is_fraud` — Evaluation label only. Missing values are not treated as negative labels.

Uploads are rejected when required columns are missing, amounts are not positive numbers, timestamps are invalid, or transaction IDs are duplicated.

Upload limits:
- Maximum file size: 5 MB
- Maximum rows: 50,000

Uploaded content is parsed as CSV and is never executed.

## Ground Truth and Synthetic Dataset

The demo generator is deterministic for a given seed.

The default `standard` preset includes:

- Ordinary retail accounts, including households that share devices.
- Legitimate high-activity merchants, payroll accounts, and rent hubs.
- Payroll, rent splitting, group collections, and legitimate friend circles.
- Coordinated fraud rings of different sizes.
- Shared and non-shared devices.
- Rotating money mules and transfers spanning multiple days.

The `easy` preset keeps the original generator with same-size rings, shared devices, and shorter transfer bursts.

A transaction is labeled `is_fraud=1` only when it belongs to a planted ring transfer.

These labels describe a simulation. They are not proof of criminality, and metrics on this dataset are not real-world banking accuracy.

## Machine Learning Methodology

NeuroTrace implements GraphSAGE using PyTorch Geometric and performs actual training, validation, and inference.

The baseline model is a Random Forest classifier using the same account features.

### Features Used

- Transaction counts
- Transaction amounts
- Counterparty information
- Device and beneficiary information
- Transaction timing
- Amount spread
- 24-hour transaction velocity
- Pass-through ratio
- Repeated counterparties
- Shared-beneficiary peers
- Device-reuse peers
- Recent activity

Fraud labels, ring IDs, and scenario names are not used as model features.

### Model Comparison

| Component | GraphSAGE | Random Forest |
|---|---|---|
| Model type | Graph Neural Network | Ensemble classifier |
| Input | Account features and graph structure | Account features |
| Learning | Neighbor message passing | Decision trees |
| Graph relationships | Yes | No |
| Purpose | Detect coordinated fraud patterns | Establish a baseline |

Class imbalance is handled with positive-class weighting for GraphSAGE and balanced Random Forest weights.

Model versions:
- `graphsage-v2`
- `random-forest-v2`

### Evaluation Protocol

- Account labels are split into training, validation, and test sets.
- The scaler is fitted on training accounts only.
- The operating threshold is selected using validation F1.
- Test labels are not used for training or threshold selection.
- Both models use the same split and test accounts.
- The demo graph is transductive: message passing can see validation and test edges and unlabeled features, but their labels remain hidden.

### Evaluation Metrics

- Precision
- Recall
- F1-score
- PR-AUC / Average Precision
- ROC-AUC
- Precision@K
- Precision@10
- Confusion matrix
- False-positive count
- Hard-negative false-positive rate
- Precision-recall curves
- ROC curves
- Threshold sweep

Undefined metrics are shown as undefined.

### 20-Seed Comparison

The benchmark uses seeds 1 through 20 with 60 GraphSAGE epochs.

**Easy preset:**

- GraphSAGE held-out precision, recall, and PR-AUC were 1.0 on every seed.
- Random Forest mean PR-AUC was 0.9752.
- Random Forest worst recall was 0.2857.

**Standard preset:**

| Metric | GraphSAGE | Random Forest |
|---|---:|---:|
| Mean Precision | 0.9437 | 0.5215 |
| Mean Recall | 0.8217 | 0.6100 |
| Mean PR-AUC | 0.9525 | 0.6550 |

Standard ring holdout kept GraphSAGE precision at 1.0 on these seeds. GraphSAGE recall averaged 0.8149.

These are synthetic benchmark results, not real-world banking performance.

## Why Graph Learning Is Included

A traditional per-account classifier can identify unusual transaction amounts or counts.

However, coordinated fraud rings involve relationships between accounts, devices, beneficiaries, and money transfers.

GraphSAGE learns from neighboring accounts and their relationships through message passing.

This helps identify patterns such as:
- Money mule networks.
- Shared devices across suspicious accounts.
- Coordinated transfers.
- Repeated counterparty relationships.
- Potential cash-out patterns.

The Evaluation page compares GraphSAGE and Random Forest on the same held-out accounts.

## Investigation Assistant

NeuroTrace includes an AI-powered investigation assistant.

Set `LLM_API_KEY` to enable model-generated answers.

Default configuration:

```env
LLM_PROVIDER=gemini
LLM_BASE_URL=https://generativelanguage.googleapis.com
LLM_MODEL=gemini-2.5-flash
```

An OpenAI-compatible endpoint can also be configured using `LLM_PROVIDER=openai`.

Without an API key, the assistant uses stored results and built-in knowledge.

The assistant can:
- Look up stored accounts and rings.
- Summarize the latest detection run.
- Explain the platform and its results.

It cannot confirm a case or change a payment decision.

Keep API keys in the backend `.env` file or process environment. Never expose them in frontend code.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| Machine Learning | PyTorch, PyTorch Geometric, Scikit-learn |
| Graph Processing | NetworkX |
| Database | SQLite, SQLAlchemy |
| Data Processing | Pandas, NumPy |
| AI Assistant | Gemini API / OpenAI-compatible API |
| Deployment | Docker, Docker Compose, Nginx |
| Testing | Pytest, frontend tests |

## Local Setup

### Prerequisites

- Python 3.12
- Node.js 22
- npm
- Git

### Backend Setup

From the project root:

```bash
python -m venv backend/.venv
```

Activate the virtual environment on Windows:

```cmd
backend\.venv\Scripts\activate
```

Install PyTorch CPU:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Run the backend:

```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 43128
```

### Frontend Setup

Open another terminal:

```cmd
cd frontend
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:43127
```

The Vite development server proxies `/api` requests to the backend.

## Docker Deployment

From the project root:

```bash
docker compose up --build
```

After both services are healthy:

| Service | URL |
|---|---|
| Frontend | http://127.0.0.1:8080 |
| API Health | http://127.0.0.1:8080/api/health |
| API Documentation | http://127.0.0.1:8080/docs |

SQLite, uploaded datasets, and run artifacts persist in the `neurotrace-data` Docker volume.

Stop the containers:

```bash
docker compose down
```

Delete persisted data and start fresh:

```bash
docker compose down -v
```

## Testing

### Backend Tests

```bash
cd backend
pytest -q
```

### Frontend Tests

```bash
cd frontend
npm test
```

## API Endpoints

Interactive API documentation is available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/datasets/demo` | Load demo dataset |
| POST | `/api/datasets/upload` | Upload CSV |
| GET | `/api/datasets` | List datasets |
| GET | `/api/datasets/{id}/preview` | Preview dataset |
| POST | `/api/datasets/{id}/validate` | Validate dataset |
| POST | `/api/datasets/{id}/ring-holdout` | Evaluate ring holdout |
| POST | `/api/runs` | Execute detection |
| GET | `/api/runs/{id}/metrics` | Retrieve metrics |
| GET | `/api/runs/{id}/threshold-sweep` | Threshold analysis |
| GET | `/api/runs/{id}/graph` | Retrieve graph |
| GET | `/api/alerts` | List alerts |
| GET | `/api/alerts/{id}` | Alert details |
| POST | `/api/alerts/{id}/decision` | Update alert decision |
| POST | `/api/alerts/{id}/notes` | Add alert notes |
| GET | `/api/audit` | Audit history |
| GET | `/api/overview` | Dashboard overview |
| GET | `/api/cases` | List investigation cases |
| POST | `/api/cases/{case_id}` | Update case |
| GET | `/api/policy` | Retrieve policy |
| POST | `/api/policy` | Update policy |
| GET | `/api/auth/status` | Authentication status |
| POST | `/api/auth/login` | Login |
| GET | `/api/assistant/status` | Assistant status |
| POST | `/api/assistant/chat` | Chat with assistant |
| GET | `/api/assistant/history` | Assistant history |
| DELETE | `/api/assistant/history` | Clear assistant history |

## Three-Minute Judge Demo

1. Open Overview and click **Load demo and run GraphSAGE**.
2. Open Evaluation and compare GraphSAGE with Random Forest.
3. Adjust the threshold slider and observe precision and recall.
4. Evaluate a held-out fraud ring.
5. Open Ring Cases and review a suspicious ring.
6. Open Alerts and inspect the money path and shared devices.
7. Add an investigation note and confirm or dismiss an alert.
8. Open Explorer to visualize the selected ring and account relationships.
9. Upload an unlabeled CSV and score it with a saved model.
10. Review the audit timeline.

## Deployment Notes

For production-style deployment:

- Run Docker Compose behind HTTPS.
- Use a reverse proxy such as Caddy or Nginx.
- Keep the database on persistent storage.
- Configure `CORS_ORIGINS` for the frontend origin.
- If frontend and backend are hosted separately, configure `VITE_API_BASE_URL` to point to the backend API.
- Keep `.env` files and database credentials out of GitHub.

SQLite is the default database. The SQLAlchemy models use portable column types, allowing migration to PostgreSQL by changing `DATABASE_URL`.

## Current Limitations

- The published 20-seed benchmark is based on synthetic data.
- Ring holdout requires stored ring IDs; uploaded files are not supported for that check.
- Detection runs inside the API request. There is no separate job queue.
- GraphSAGE explanations use neighborhood context and feature gaps. GNNExplainer is not included.
- Local password sign-in remains disabled unless authentication is configured.
- Model-written assistant responses require `LLM_API_KEY`.
- Connected components assign ring IDs. Louvain communities and ring risk scores are supporting evidence, not proof of fraud.
- The application recommends BLOCK, HOLD, or ALLOWED but does not stop payments or move money.

## Responsible Use

NeuroTrace is a prototype decision-support platform.

Synthetic labels and model outputs are not proof of criminal activity. Human investigation and review are required before any real-world action.

The application does not block accounts or move money.

## Screenshots

After starting the application, capture the following screens:

- Overview Dashboard
- Evaluation Dashboard
- Ring Cases
- Ring Explorer
- Fraud Alerts

These screens display live API results rather than static mock metrics.

---

**NeuroTrace — Graph-Based Financial Fraud Detection and Investigation Platform.**