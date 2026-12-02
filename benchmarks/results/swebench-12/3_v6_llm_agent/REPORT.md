# CodeLens V6 Benchmark (model)

- **Mode**: `model`
- **Completion**: 12/12 (100.0%)
- **File Top-1**: **10/12 (83.3%)** | **File Top-3**: **12/12 (100.0%)** | **MRR**: `0.916667`
- **Method Hit@1**: **10/12 (83.3%)** | **Method Hit@3**: **12/12 (100.0%)**
- **Citation Grounding Validity**: **1798/1798 (100.0%)** (Unsupported hallucinations: `0`)
- **Focal Fault-Line Coverage**: **139/187 (74.3%)**
- **Failure Funnel Breakdown**: `{'RETRIEVAL_FAILURE': 1, 'RANKING_OR_REASONING_MISS': 1}`

## Per-Case Results

| Case ID | Status | Rank | Top-1 | Method Hit@1 | Top Candidate (`path:lines`) | Funnel Stage | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | ---: |
| `click-3802` | completed | 1 | 1 | 1 | `src/click/core.py:L1549-1596 (Command.main)` | `PASS (Top-1)` | 153313 |
| `click-936` | completed | 1 | 1 | 1 | `click/core.py:L756-775 (Command.__init__)` | `PASS (Top-1)` | 132515 |
| `click-1905` | completed | 1 | 1 | 1 | `src/click/_termui_impl.py:L423-440 (_tempfilepager)` | `PASS (Top-1)` | 73046 |
| `pallets__flask-4045` | completed | 1 | 1 | 1 | `src/flask/blueprints.py:L171-201 (Blueprint.__init__)` | `PASS (Top-1)` | 126360 |
| `pallets__flask-4992` | completed | 1 | 1 | 1 | `src/flask/config.py:L232-273 (Config.from_file)` | `PASS (Top-1)` | 74313 |
| `pallets__flask-5063` | completed | 1 | 1 | 1 | `src/flask/cli.py:L988-1034 (routes_command)` | `PASS (Top-1)` | 118969 |
| `psf__requests-1963` | completed | 1 | 1 | 1 | `requests/sessions.py:L88-145 (SessionRedirectMixin.resolve_redirects)` | `PASS (Top-1)` | 115531 |
| `psf__requests-2148` | completed | 2 | 0 | 0 | `requests/packages/urllib3/response.py:L160-220 (HTTPResponse.read)` | `RETRIEVAL_FAILURE` | 113360 |
| `psf__requests-2317` | completed | 1 | 1 | 1 | `requests/sessions.py:L418-460 (Session.request)` | `PASS (Top-1)` | 104656 |
| `psf__requests-2674` | completed | 1 | 1 | 1 | `requests/adapters.py:L412-434 (HTTPAdapter.send)` | `PASS (Top-1)` | 143218 |
| `psf__requests-3362` | completed | 1 | 1 | 1 | `requests/utils.py:L359-374 (stream_decode_response_unicode)` | `PASS (Top-1)` | 87968 |
| `psf__requests-863` | completed | 2 | 0 | 0 | `requests/hooks.py:L32-49 (dispatch_hook)` | `RANKING_OR_REASONING_MISS` | 137328 |
