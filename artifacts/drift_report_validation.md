# IMDX Validation Drift Report

Reference window: Jan-May 2026, 48 training tenants (`n=26718`)

## 1. Weekly June 2026 Validation Batches vs Reference

| Batch | Rows | Flagged Features | Max Numeric PSI | Unseen Tenant Rate |
|---|---:|---|---:|---:|
| `val_week_2026-06-01/2026-06-07` | 1556 | tenant_id | 0.0093 | 19.92% |
| `val_week_2026-06-08/2026-06-14` | 1529 | tenant_id | 0.0092 | 20.99% |
| `val_week_2026-06-15/2026-06-21` | 1531 | tenant_id | 0.0103 | 20.38% |
| `val_week_2026-06-22/2026-06-28` | 1697 | tenant_id | 0.0084 | 20.27% |
| `val_week_2026-06-29/2026-07-05` | 430 | day_of_week, tenant_id | 6.3866 | 20.93% |

## 2. Full June 2026 Numeric Feature Summary

| Feature | PSI | KS Stat | KS p-value | Ref Mean | June Mean | Ref p90 | June p90 | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `size_mb` | 0.0025 | 0.0146 | 0.197 | 853.053 | 969.372 | 1344.0 | 1503.034 | False |
| `concurrent_jobs` | 0.0011 | 0.0048 | 0.9996 | 10.004 | 9.982 | 18.0 | 18.0 | False |
| `queue_depth` | 0.0040 | 0.0153 | 0.1587 | 74.988 | 74.3 | 136.0 | 135.0 | False |
| `dest_latency_ms` | 0.0010 | 0.0121 | 0.4047 | 112.049 | 113.242 | 254.3 | 255.0 | False |
| `chunk_size_mb` | 0.0004 | 0.0037 | 1 | 24.76 | 24.602 | 64.0 | 64.0 | False |
| `hour_of_day` | 0.0021 | 0.0149 | 0.1791 | 11.486 | 11.609 | 21.0 | 21.0 | False |
| `day_of_week` | 0.0103 | 0.0454 | 0 | 3.048 | 2.894 | 6.0 | 6.0 | False |
| `quota_warning` | 0.0007 | 0.0072 | 0.9425 | 0.081 | 0.074 | 0.0 | 0.0 | False |

## 3. Unseen-Tenant Reality Slice Categorical Drift

| Feature | PSI | Unseen Values | Unseen Row Rate | Flagged |
|---|---:|---:|---:|---|
| `tenant_id` | 12.0348 | 12 | 100.00% | True |
| `file_type` | 0.0039 | 0 | 0.00% | False |
| `protocol` | 0.0037 | 0 | 0.00% | False |
| `source` | 0.0038 | 0 | 0.00% | False |
| `region` | 0.0014 | 0 | 0.00% | False |