# CodeLens V6 Benchmark (bm25)

- **Mode**: `bm25`
- **Completion**: 12/12 (100.0%)
- **File Top-1**: **6/12 (50.0%)** | **File Top-3**: **9/12 (75.0%)** | **MRR**: `0.597222`
- **Method Hit@1**: **4/12 (33.3%)** | **Method Hit@3**: **4/12 (33.3%)**
- **Citation Grounding Validity**: **2017/2017 (100.0%)** (Unsupported hallucinations: `0`)
- **Focal Fault-Line Coverage**: **39/187 (20.9%)**
- **Failure Funnel Breakdown**: `{'RANKING_OR_REASONING_MISS': 2, 'EVIDENCE_SELECTION_FAILURE': 1, 'RETRIEVAL_FAILURE': 2, 'SOURCE_READING_FAILURE': 1}`

## Per-Case Results

| Case ID | Status | Rank | Top-1 | Method Hit@1 | Top Candidate (`path:lines`) | Funnel Stage | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | ---: |
| `click-3802` | completed | 1 | 1 | 1 | `src/click/core.py:L1488-1595 (Command.main)` | `PASS (Top-1)` | 3125 |
| `click-936` | completed | 1 | 1 | 0 | `click/core.py:L1552-1594 (Option._parse_decls)` | `PASS (Top-1)` | 1844 |
| `click-1905` | completed | 2 | 0 | 0 | `src/click/termui.py:L273-302 (echo_via_pager)` | `RANKING_OR_REASONING_MISS` | 2390 |
| `pallets__flask-4045` | completed | 3 | 0 | 0 | `src/flask/scaffold.py:L43-108 (Scaffold.__init__)` | `EVIDENCE_SELECTION_FAILURE` | 2984 |
| `pallets__flask-4992` | completed | 1 | 1 | 1 | `src/flask/config.py:L232-273 (Config.from_file)` | `PASS (Top-1)` | 3859 |
| `pallets__flask-5063` | completed | - | 0 | 0 | `src/flask/blueprints.py:L39-83 (BlueprintSetupState.__init__)` | `RETRIEVAL_FAILURE` | 3906 |
| `psf__requests-1963` | completed | 1 | 1 | 1 | `requests/sessions.py:L63-98 (SessionRedirectMixin.resolve_redirects)` | `PASS (Top-1)` | 2484 |
| `psf__requests-2148` | completed | 1 | 1 | 1 | `requests/models.py:L623-663 (Response.iter_content.generate)` | `PASS (Top-1)` | 2922 |
| `psf__requests-2317` | completed | 3 | 0 | 0 | `requests/compat.py:L76-113` | `RANKING_OR_REASONING_MISS` | 2203 |
| `psf__requests-2674` | completed | - | 0 | 0 | `requests/packages/urllib3/exceptions.py:L32-113 (HostChangedError.__init__)` | `SOURCE_READING_FAILURE` | 2281 |
| `psf__requests-3362` | completed | - | 0 | 0 | `requests/models.py:L653-699 (Response.iter_content.generate)` | `RETRIEVAL_FAILURE` | 2610 |
| `psf__requests-863` | completed | 1 | 1 | 0 | `requests/models.py:L68-106 (Request.__init__)` | `PASS (Top-1)` | 2656 |
