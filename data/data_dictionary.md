# Data Dictionary — train.csv

## About this dataset

40,000 IMDX file transfer jobs from 1 January to 30 June 2026.
Each row is one job. The target is `failed` (1 = the job failed, 0 = succeeded).

Failure cost matrix:
- Missing a failure (false negative): **20**
- False alarm (false positive): **2**
- Sending to human review (abstain): **4**

---

## Columns

### Known at job start (safe to use as features)

| Column | Type | Description |
|---|---|---|
| `job_id` | string | Unique job identifier |
| `tenant_id` | string | The organisation that submitted the job |
| `file_type` | string | Extension of the file being transferred: csv, parquet, json, xml, xlsx, pdf, zip, tar.gz |
| `size_mb` | float | Declared file size in megabytes |
| `protocol` | string | Transfer protocol: https, sftp, s3, gcs, azure-blob |
| `source` | string | How the job was submitted: api, upload, scheduled, partner-push |
| `region` | string | AWS region of the destination: eu-west-1, us-east-1, ap-southeast-1, us-west-2, eu-central-1 |
| `job_start_ts` | datetime | Timestamp when the job was submitted (YYYY-MM-DD HH:MM:SS UTC) |
| `hour_of_day` | int | Hour of day (0–23) derived from job_start_ts |
| `day_of_week` | int | Day of week (0=Monday, 6=Sunday) derived from job_start_ts |
| `concurrent_jobs` | int | Number of jobs from this tenant already in-flight when this job started |
| `queue_depth` | int | Total system queue depth at job start |
| `dest_latency_ms` | int | Destination endpoint latency measured by health check immediately before job start |
| `chunk_size_mb` | int | Chunk size configured for this transfer: 4, 8, 16, 32, or 64 MB |
| `quota_warning` | int | 1 if the tenant had a storage quota warning active at job start, 0 otherwise |

### Available only after the job completes — DO NOT USE AS FEATURES

These columns appear in the CSV but are not available at prediction time (job start).
Using them is data leakage. Part of this assignment is identifying and excluding them.

| Column | Type | Description |
|---|---|---|
| `actual_duration_s` | int | How long the job actually took in seconds |
| `retry_count` | int | Number of retries the job performed |
| `partial_bytes_transferred` | int | Bytes transferred before failure (or total if successful) |
| `error_code` | string | Error code if failed: TIMEOUT, CHECKSUM_FAIL, CONN_RESET, QUOTA_EXCEEDED, AUTH_FAIL, or empty |

### Target

| Column | Type | Description |
|---|---|---|
| `failed` | int | 1 if the job failed, 0 if it succeeded |

---

## Notes

- The dataset covers 60 tenants. Some tenants you have not seen may appear in future data.
- The dataset covers January–June 2026. Future data will have later dates and potentially new patterns.
- Some columns have a non-obvious relationship to failure. Some columns that look predictive are traps.
- The failure rate is approximately 20%. This is intentional — do not resample without justification.
