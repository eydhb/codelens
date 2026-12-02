# CodeLens V6 Benchmark (legacy)

- **Mode**: `legacy`
- **Completion**: 12/12 (100.0%)
- **File Top-1**: **1/12 (8.3%)** | **File Top-3**: **5/12 (41.7%)** | **MRR**: `0.327778`
- **Method Hit@1**: **0/12 (0.0%)** | **Method Hit@3**: **0/12 (0.0%)**
- **Citation Grounding Validity**: **3464/3464 (100.0%)** (Unsupported hallucinations: `0`)
- **Focal Fault-Line Coverage**: **19/187 (10.2%)**
- **Failure Funnel Breakdown**: `{'SOURCE_READING_FAILURE': 10, 'RANKING_OR_REASONING_MISS': 1}`

## Per-Case Results

| Case ID | Status | Rank | Top-1 | Method Hit@1 | Top Candidate (`path:lines`) | Funnel Stage | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | ---: |
| `click-3802` | completed | 2 | 0 | 0 | `src/click/_termui_impl.py:L97-100` | `SOURCE_READING_FAILURE` | 2203 |
| `click-936` | completed | 5 | 0 | 0 | `click/_bashcomplete.py:L18-47` | `SOURCE_READING_FAILURE` | 1515 |
| `click-1905` | completed | 2 | 0 | 0 | `src/click/_compat.py:L20-53` | `SOURCE_READING_FAILURE` | 1750 |
| `pallets__flask-4045` | completed | 2 | 0 | 0 | `src/flask/app.py:L102-129` | `SOURCE_READING_FAILURE` | 3125 |
| `pallets__flask-4992` | completed | 4 | 0 | 0 | `src/flask/app.py:L104-124` | `SOURCE_READING_FAILURE` | 3329 |
| `pallets__flask-5063` | completed | 3 | 0 | 0 | `src/flask/app.py:L94-118` | `SOURCE_READING_FAILURE` | 3360 |
| `psf__requests-1963` | completed | 5 | 0 | 0 | `requests/adapters.py:L48-68` | `SOURCE_READING_FAILURE` | 1813 |
| `psf__requests-2148` | completed | 4 | 0 | 0 | `requests/adapters.py:L3-63` | `RANKING_OR_REASONING_MISS` | 1890 |
| `psf__requests-2317` | completed | - | 0 | 0 | `requests/adapters.py:L3-66` | `SOURCE_READING_FAILURE` | 1891 |
| `psf__requests-2674` | completed | 1 | 1 | 0 | `requests/adapters.py:L3-64` | `PASS (Top-1)` | 1907 |
| `psf__requests-3362` | completed | - | 0 | 0 | `requests/adapters.py:L42-113` | `SOURCE_READING_FAILURE` | 2062 |
| `psf__requests-863` | completed | 5 | 0 | 0 | `requests/api.py:L18-106` | `SOURCE_READING_FAILURE` | 2328 |
