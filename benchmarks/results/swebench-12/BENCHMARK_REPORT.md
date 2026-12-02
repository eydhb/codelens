# CodeLens V6 Multi-Repository Benchmark & Three-Way Ablation Report

## 1. Three-Way Ablation Summary

| Metric | V5.2 Legacy Heuristic | V6 Deterministic (BM25 + AST) | **V6 LLM Agent (`deepseek-flash` Thinking)** |
| :--- | :---: | :---: | :---: |
| **Completion Rate** | 12/12 (100.0%) | 12/12 (100.0%) | **12/12 (100.0%)** |
| **File Top-1** | 1/12 (8.3%) | 6/12 (50.0%) | **10/12 (83.3%)** |
| **File Top-3** | 5/12 (41.7%) | 9/12 (75.0%) | **12/12 (100.0%)** |
| **MRR** | `0.3278` | `0.5972` | **`0.9167`** |
| **Method Hit@1** | 0/12 (0.0%) | 4/12 (33.3%) | **10/12 (83.3%)** |
| **Method Hit@3** | 0/12 (0.0%) | 4/12 (33.3%) | **12/12 (100.0%)** |
| **Focal Fault-Line Coverage** | 19/187 (10.2%) | 39/187 (20.9%) | **139/187 (74.3%)** |
| **Citation Grounding Validity** | 3464/3464 (100.0%) | 2017/2017 (100.0%) | **1798/1798 (100.0%) (0 hallucinations)** |
| **Failure Funnel** | `{'SOURCE_READING_FAILURE': 10, 'RANKING_OR_REASONING_MISS': 1}` | `{'RANKING_OR_REASONING_MISS': 2, 'EVIDENCE_SELECTION_FAILURE': 1, 'RETRIEVAL_FAILURE': 2, 'SOURCE_READING_FAILURE': 1}` | **`{'RETRIEVAL_FAILURE': 1, 'RANKING_OR_REASONING_MISS': 1}`** |
| **Mean Latency (ms)** | `2264.417` | `2772` | `115048.083` |

## 2. LLM Agent Efficiency & Reliability Telemetry

- **Total Model API Calls**: `185` across `12` isolated repository tasks
- **Total Prompt / Completion Tokens**: `2,731,024` / `66,952`
- **Prompt Cache Hit Rate**: **`43.2%`** (`1,181,056` cached tokens)
- **Bounded Repairs Triggered**: `0`
- **Mean Peak Tariff Cost per Issue**: **`¥0.3070`** (Total batch peak estimate: `¥3.6828`)

## 3. Per-Repository Breakdown (V6 LLM Agent)

| Repository | Cases | File Top-1 | File Top-3 | MRR | Method Hit@1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pallets/click` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | `1.000` | 3/3 (100.0%) |
| `pallets/flask` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | `1.000` | 3/3 (100.0%) |
| `psf/requests` | 6 | 4/6 (66.7%) | 6/6 (100.0%) | `0.833` | 4/6 (66.7%) |

## 4. Per-Case Localization Comparison (Rank 1 = Top-1 Hit)

| Case ID | Legacy Rank | BM25+AST Rank | **LLM Agent Rank** | **Method@1** | Agent Top-1 Verified Citation | Tool Steps | Est. Cost |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `click-3802` | 2 | 1 | **1** | **Hit** | `src/click/core.py:L1549-1596 (Command.main)` | 28 | ¥0.577 |
| `click-936` | 5 | 1 | **1** | **Hit** | `click/core.py:L756-775 (Command.__init__)` | 28 | ¥0.376 |
| `click-1905` | 2 | 2 | **1** | **Hit** | `src/click/_termui_impl.py:L423-440 (_tempfilepager)` | 14 | ¥0.112 |
| `pallets__flask-4045` | 2 | 3 | **1** | **Hit** | `src/flask/blueprints.py:L171-201 (Blueprint.__init__)` | 28 | ¥0.260 |
| `pallets__flask-4992` | 4 | 1 | **1** | **Hit** | `src/flask/config.py:L232-273 (Config.from_file)` | 16 | ¥0.161 |
| `pallets__flask-5063` | 3 | Miss | **1** | **Hit** | `src/flask/cli.py:L988-1034 (routes_command)` | 29 | ¥0.347 |
| `psf__requests-1963` | 5 | 1 | **1** | **Hit** | `requests/sessions.py:L88-145 (SessionRedirectMixin.resolve_redirects)` | 22 | ¥0.229 |
| `psf__requests-2148` | 4 | 1 | **2** | **Miss** | `requests/packages/urllib3/response.py:L160-220 (HTTPResponse.read)` | 28 | ¥0.365 |
| `psf__requests-2317` | Miss | 3 | **1** | **Hit** | `requests/sessions.py:L418-460 (Session.request)` | 28 | ¥0.284 |
| `psf__requests-2674` | 1 | Miss | **1** | **Hit** | `requests/adapters.py:L412-434 (HTTPAdapter.send)` | 29 | ¥0.394 |
| `psf__requests-3362` | Miss | Miss | **1** | **Hit** | `requests/utils.py:L359-374 (stream_decode_response_unicode)` | 18 | ¥0.180 |
| `psf__requests-863` | 5 | 1 | **2** | **Miss** | `requests/hooks.py:L32-49 (dispatch_hook)` | 28 | ¥0.396 |
