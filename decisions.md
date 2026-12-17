# Design Decisions, Validation Analysis & AI Log — IMDX Track 3

**Candidate:** Shreyansh Pandey  
**Model Artifact Version:** `v1.0.0` (Seed: `42`)

---

## Requirements Status Table

| # | Requirement | Status | Evidence / Artifact |
|---|---|---|---|
| 1 | Data audit & leakage exclusion + leaky run | **Done & Verified** | `src/config.py`, `src/features.py`, `artifacts/results_summary.json` (leaky ROC-AUC = `1.0000`, cost = `0.0`) |
| 2 | Time-based + tenant-grouped validation vs random split | **Done & Verified** | `src/validation.py`, `artifacts/results_summary.json` (`val_time_only`, `val_tenant_only`, `val_reality_combined`, 5-fold GroupKFold, expanding Time CV) |
| 3 | At least 3 models compared by expected cost & AUC | **Done & Verified** | `DummyBaseline`, `LogisticRegression`, `LightGBM_Tuned`, `XGBoost` in `artifacts/results_table.csv` |
| 4 | Calibrated probabilities (Brier, reliability plot, ECE) | **Done & Verified** | Platt (sigmoid) vs Isotonic vs Uncalibrated in `artifacts/reliability_plot.png` |
| 5 | Cost-matrix threshold (`20:2:4`) + abstain (`review`) rule | **Done & Verified** | `OPTIMAL_ALERT_THRESHOLD = 2/22 = 0.0909`, `OutOfDistributionDetector` in `src/features.py` |
| 6 | `drift_report.py` (PSI, KS, unseen categories) on val weeks | **Done & Verified** | `drift_report.py`, `src/drift_report.py`, `artifacts/drift_report_validation.md` |
| 7 | Faithful top-3 explanations per prediction | **Done & Verified** | Exact C++ TreeSHAP via LightGBM `pred_contrib=True` in `src/models.py` |
| 8 | FastAPI `/predict` & `/predict/batch` (<2s/1k rows, 422s) | **Done & Live Verified** | `src/api.py`, `tests/test_pipeline.py` (`0.24s`/1k rows locally); live at `https://imdx-failure-early-warning.onrender.com` |
| 9 | `make predict INPUT=future.csv OUTPUT=pred.csv` | **Done & Verified** | `Makefile`, `src/predict.py`, tested with post-June dates & unseen tenants/categories |
| 10 | Docker, `.env.example`, `Makefile`, clean-clone reproducibility | **Done & Verified** | `Dockerfile`, `.env.example`, `Makefile`, `render.yaml` (deployed on Render Docker runtime) |

---

## Stand-ins & Assumptions Table

| Area | Assumption / Stand-in | Rationale & Impact |
|---|---|---|
| **Public API Hosting (Render Free Tier)** | Hosted live via Docker on Render Free tier (`512 MB RAM`) at `https://imdx-failure-early-warning.onrender.com`. Free instances spin down after ~15 min of inactivity. | Cold-start requests after idle take ~30–50s to wake; `Dockerfile` reuses pre-built `artifacts/model_bundle.joblib` when present so builds complete in ~1–2 min while `make run` still retrains from `train.csv`. |
| **GNU Make on Windows** | Local Windows environment uses `mingw32-make` (or direct Python calls), while `Makefile` targets use standard POSIX `make` syntax (`PYTHON ?= python`). | Ensures `make run` and `make predict INPUT=... OUTPUT=...` work unmodified on Linux/macOS/Docker evaluation runners. |
| **`tenant_id` in Model Features** | Excluded `tenant_id` from predictive features and used it strictly for `GroupKFold` validation and OOD abstain detection. | Prevents memorizing per-tenant failure rates that do not transfer to unseen future tenants. |
| **Decision Threshold vs `review` Cost** | With `FN=20, FP=2`, pure Bayes threshold `2/22 = 0.0909` sits below almost all calibrated predictions (`min p_fail ~ 0.092`), so in-distribution predictions alert aggressively (`>98%`). `review` (`cost=4`) is reserved for OOD inputs where `p_fail` cannot be trusted. | Prevents paying cost `4` on known-distribution traffic where alerting costs at most `2`, while protecting against catastrophic `FN=20` misses on unfamiliar inputs. |
| **New-Tenant Graduation** | Current OOD rule flags any `tenant_id` absent from `train.csv` as `review`. | In production, an onboarding policy should graduate a new tenant to "known" after e.g. 50–100 observed jobs so human reviewers are not permanently saturated. |

---

## Q1: Leakage Audit — Excluded Columns & the Least Obvious Trap

Excluded columns (none are available at `job_start_ts`):

1. **`actual_duration_s`**: Total job execution time in seconds; only known after the transfer finishes or aborts.
2. **`retry_count`**: Number of retries performed during execution (`r = 0.884` with `failed`; `0` for all 31,821 successful rows, `1–5` for failures); only realized after attempts complete.
3. **`partial_bytes_transferred`**: Bytes copied before completion or failure; only known once transfer stops.
4. **`error_code`**: Failure reason string (`TIMEOUT`, `CHECKSUM_FAIL`, `CONN_RESET`, `QUOTA_EXCEEDED`, `AUTH_FAIL`, or empty when `failed=0`); literally encodes the outcome label.
5. **`job_id` & `job_start_ts` (raw string)** *(non-predictive identifiers)*: `job_id` is a random unique key (`r = -0.0024` with failure), and raw timestamp strings would memorize training months (`Jan–Jun 2026`) that never recur in `future.csv`. (Only derived `hour_of_day` and `day_of_week` are used.)
6. **`tenant_id` (excluded from model features, kept for grouping & OOD)**: Although known at job start, encoding 60 training tenant IDs lets the model memorize tenant-specific rates (`15.1%` to `28.1%`) that disappear for unseen future tenants.

**Least obvious trap — `partial_bytes_transferred`:**  
At first glance its linear Pearson correlation with `failed` is tiny (`r = -0.034`), making it look almost harmless. In reality, for every successful job `partial_bytes_transferred ≈ size_mb × 1,048,576`, whereas failed jobs stop short of the declared file size. Combined with `error_code` and `retry_count`, training LightGBM with the leaky columns on `val_reality_combined` produced **ROC-AUC = `1.0000`**, **Brier = `0.0000`**, and **expected cost = `0.0000`**, versus the realistic leak-free **ROC-AUC = `0.6079`** and **expected cost = `1.5483`**.

---

## Q2: Why Random Split Flattered the Model (and Validation Reality Numbers)

Splitting `train.csv` randomly (80/20 stratified) leaks two production realities:
1. **Same-period temporal overlap**: Train and test contain jobs from the exact same weeks and traffic bursts (including June's upward shift in `size_mb` p90 from `1344 MB` in Jan–May to `1503 MB` in June).
2. **Same-customer overlap**: All 60 tenants appear in both train and test.

Measured comparison (`LightGBM_Tuned`):

| Validation Scheme | What It Tests | ROC-AUC | Brier | Notes |
|---|---|---:|---:|---|
| **Random 80/20 (with `tenant_id`)** | Same dates + same tenants | **0.6237** | **0.1576** | Memorizes tenant failure rates (`H1-H2 r = 0.58`) that vanish on new customers |
| **Random 80/20 (clean features)** | Same dates, no `tenant_id` | **0.6151** | **0.1583** | Still shares identical weekly distributions between train and test |
| **Time-only (`val_time_only`, June)** | Future month (48 seen tenants) | **0.6199** | **0.1504** | Isolates temporal drift |
| **Tenant-group (`val_tenant_only`, Jan–May)** | 12 unseen tenants | **0.5998** | **0.1733** | Hardest single-axis drop (`-0.0239` AUC vs random+tenant) |
| **Combined Reality (`val_reality_combined`)** | June + 12 unseen tenants | **0.6079** | **0.1706** | Closest match to hidden future test |
| **5-Fold `GroupKFold` (by tenant)** | Mean across 5 tenant folds | **0.6108–0.6280** | **0.1519–0.1664** | Stable across customer cohorts |
| **Expanding Time CV (Mar–Jun)** | Monthly forward walk | **0.6088–0.6216** | **0.1543–0.1636** | Stable across months |

---

## Q3: Alert Threshold Derivation & Cost-Doubling Sensitivity

Let $C_{\text{FN}} = 20$, $C_{\text{FP}} = 2$, and predicted calibrated failure probability be $p = P(\text{fail} \mid x)$.
- Expected cost of predicting **`ok` (0)**:
  $$\mathbb{E}[\text{Cost}(\text{ok})] = p \cdot C_{\text{FN}} + (1 - p) \cdot 0 = 20p$$
- Expected cost of predicting **`alert` (1)**:
  $$\mathbb{E}[\text{Cost}(\text{alert})] = p \cdot 0 + (1 - p) \cdot C_{\text{FP}} = 2(1 - p)$$

Alert when $\mathbb{E}[\text{Cost}(\text{alert})] \le \mathbb{E}[\text{Cost}(\text{ok})]$:
$$2(1 - p) \le 20p \implies 2 \le 22p \implies p^* = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{2}{20 + 2} = \frac{1}{11} \approx 0.0909$$

*(Note: At `p* = 0.0909`, almost every job in IMDX exceeds 9.1% failure risk (`min p_fail ~ 0.092`), so the optimal policy under a 10:1 cost ratio alerts on ~99% of in-distribution jobs.)*

**What changes if the false-alarm cost doubles ($C_{\text{FP}}: 2 \to 4$)?**
$$p^*_{\text{new}} = \frac{4}{20 + 4} = \frac{1}{6} \approx 0.1667$$

Measured on `val_time_only` (`n = 5,366`, 58 OOD rows in review):
- Keeping the stale `0.0909` threshold when $C_{\text{FP}} = 4$: `alert_rate = 98.9%`, `FP = 4,302`, `TN = 0`, **total cost = `17,440` (mean = `3.2501`)**.
- Updating to `0.1667`: `alert_rate` drops to **`62.4%`** (`1,709` true negatives spared, `FP` drops to `2,593`, `FN = 252`), **total cost drops to `15,644` (mean = `2.9154`)** — saving **1,796 cost units (-10.3%)** on one month of known-tenant traffic.

---

## Q4: Abstain (`review`) Rule & Validation Share Trade-Off

**Rule:** A row is sent to human `review` (`decision = -1`, cost `4`) if **any** condition holds:
1. `tenant_id` was unseen in training data;
2. Any categorical column (`file_type`, `protocol`, `source`, `region`) has an unseen value;
3. `size_mb` or `dest_latency_ms` exceeds the training **99.5th percentile** (`size_mb > 30,138 MB` or `dest_latency_ms > 1,213 ms` on `train_core`; `> 31,952 MB` or `> 1,213 ms` on full `train.csv`), or numeric fields fall below `0` / invalid.

**Validation share & trade-off:**
- On **`val_time_only`** (same 48 tenants, June 2026): **`1.08%`** (`58 / 5,366` rows) go to `review`, shifting mean cost slightly from `1.6154` to `1.6444` (`+0.029/job`). That is the right trade-off: paying `4` on the top ~1% extreme-tail jobs caps worst-case `FN=20` exposure where tree models extrapolate sparsely, without flooding operators.
- On **`val_tenant_only` / `val_reality_combined`**: By design, 100% of rows belong to the 12 held-out tenants, so **100%** are flagged as unseen-tenant `review` (`cost = 4.00`). On `val_union_all` (mixing seen and unseen tenants), `60.04%` go to review. This confirms why production operations should pair the unseen-tenant guard with an onboarding graduation window (e.g., auto-graduating new tenants after 50–100 monitored jobs).

---

## Q5: Most Dangerous Future Data Shift & What to Monitor

**Most harmful shift:**
1. **Concept drift / infrastructure regime change** (e.g., a new `sftp` or `us-east-1` outage where low-queue/small jobs suddenly fail at 40%): silent because input feature distributions look unchanged while calibrated `p_fail` underpredicts failures (`FN = 20`).
2. **Covariate shift into extreme file sizes (`size_mb`) or high-latency regimes (`dest_latency_ms`)** combined with **new `file_type` / `protocol` values** (where tree splits saturate at training boundaries).

**Monitoring plan:**
- **Label-free (daily/weekly via `drift_report.py`)**: Track `OOD / review rate`, unseen `tenant_id` & category rates, and `size_mb` / `dest_latency_ms` **p90/p99** + PSI (`>= 0.10` warn, `>= 0.25` alert). (Notably, in June validation, `size_mb` mean rose `853 -> 969 MB` and p90 rose `1344 -> 1503 MB` even while quantile-bin PSI stayed `0.0025`, proving tail quantiles must be monitored alongside PSI.)
- **Delayed-label (daily once jobs complete)**: Track rolling **observed failure rate vs mean predicted `p_fail`** (calibration drift / ECE), slice-level **false-negative rate** on `decision=0` jobs, and realized **20:2:4 cost per job**.

---

## Q6: What This Dataset Simply Cannot Tell You

1. **Downstream customer business criticality**: All missed failures cost `20`, whether a `0.5 MB` test `csv` or a `40 GB` end-of-month financial `parquet` batch.
2. **Intervention effectiveness & capacity limits**: The cost matrix assumes alerting prevents the `20` failure cost cleanly and that human reviewers can absorb every `review` job without queuing delays or alert fatigue (crucial given the `99%` alert rate at `p* = 0.0909`).
3. **External / transient system state at `job_start_ts`**: Destination cloud outages, DNS/BGP incidents, credential expiry dates (causing `AUTH_FAIL`), or tenant storage quota headroom (only a binary `quota_warning` is visible, not remaining MB).
4. **Causal vs correlational levers**: `chunk_size_mb` or `protocol` correlations reflect historical workload mixes, not necessarily what would happen if an operator intervened by changing chunk size or retrying on S3.

---

## AI Usage Log

**Main prompts / tasks asked of the AI assistant (Google Antigravity):**
- Explored `train.csv` distributions, monthly/weekly drift, and leakage signals against `data_dictionary.md`.
- Drafted and iterated on the modular Python pipeline (`src/config.py`, `features.py`, `validation.py`, `models.py`, `train.py`, `drift_report.py`, `predict.py`, `api.py`), `pytest` suite, `Makefile`, and `Dockerfile`.
- Diagnosed and resolved a Render Free-tier Docker build timeout (reusing pre-built `artifacts/model_bundle.joblib`) and added the root `GET /` route.

**3 specific times an AI output was incomplete, misleading, or broken — and how it was caught and fixed:**

1. **Partial-week `day_of_week` PSI spike in `drift_report.py`**:  
   - *What happened*: Running the initial PSI binning logic on `val_week_2026-06-29/2026-07-05` flagged `day_of_week` with `PSI = 6.3866`.  
   - *How noticed & fixed*: Inspected `artifacts/drift_report_validation.md` (`n = 430`) and realized June 29–30 only contains Monday (`0`) and Tuesday (`1`), leaving Wed–Sun empty (`0%` vs `~14%`). Documented the partial-week artifact and ensured full-month + tail-quantile (`p90`) checks are reported alongside weekly PSI.
2. **Clipped title in `artifacts/reliability_plot.png`**:  
   - *What happened*: The first generated reliability diagram had a title string so long (`"IMDX Failure Early-Warning — Calibration Reliability (Out-of-Time / Unseen-Tenant Validation)"`) that the right word `"Validation"` was clipped off the figure canvas.  
   - *How noticed & fixed*: Visually inspected the rendered PNG, shortened the title in `src/train.py`, and regenerated the plot cleanly.
3. **Linear correlation masking `partial_bytes_transferred` leakage & `tenant_id` over-optimism**:  
   - *What happened*: Raw Pearson correlation showed `partial_bytes_transferred` at `r = -0.034` (looking weak), and including `tenant_id` boosted random-split ROC-AUC (`0.6151 -> 0.6237`).  
   - *How noticed & fixed*: Verified `partial_bytes_transferred` vs `size_mb * 1,048,576` directly on raw CSV rows (confirming post-job leakage, leaky ROC-AUC = `1.0000`) and evaluated `val_tenant_only` (`ROC-AUC = 0.5998`) to justify excluding `tenant_id` from model features and routing unseen tenants to `review`.
