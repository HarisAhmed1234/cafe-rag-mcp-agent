# Assignment 3 verification matrix

Evidence is in `evidence/`. The six model questions used the real local Ollama `qwen3:14b` and MCP server. Tests noted as simulated do not prove model quality. All video items remain outstanding: no recording exists.

| No. | Requirement and exact implementation/evidence | Status |
|---|---|---|
| 1 | `steps/01_chromadb.py:main`; `evidence/01-vector-example.txt` | Run: seven documents, 384 dimensions; cosine calculation matched. |
| 2 | `steps/01_chromadb.py:main`, `src/server/indexer.py:load_text_files` and `index_documents`, `src/server/main.py:search`; report Part A | Code and explanation verified; video outstanding. |
| 3 | `tools/assignment_retrieval.py:QUESTIONS` and `main`; `evidence/03-retrieval-comparison.txt` | Five live queries with both top-three lists and full text; video relevance discussion outstanding. |
| 4 | Vector example, report Part A, demo guide | Live paraphrase: warm/freezing/outside absent from top drink document; explain embeddings, DB, similarity, top K in video. |
| 5 | `src/server/indexer.py:index_documents` creates sections with metadata; `src/server/main.py:search`; comparison evidence | Live comparison: expected-source top-1 3/5 whole-file vs 4/5 sections; both miss wheelchair source in top 3. Video outstanding. |
| 6 | `steps/02_mcp_raw.py:send`, `receive`, `main`; `evidence/04-mcp-raw.txt` | Inspected and run. |
| 7 | Raw evidence initialize and initialized, tools/list, tools/call; report Part B | Genuine exchange captured; video outstanding. |
| 8 | `steps/03_mcp_sdk.py:main`; `evidence/05-mcp-sdk.txt` | SDK initialize/discovery/search succeeded. |
| 9 | `src/server/main.py` search, list_documents, get_document; `src/client/main.py`; SDK evidence | Three actual tools discovered; video outstanding. |
| 10 | `steps/02_mcp_raw.py:main`; `evidence/04-mcp-raw.txt` | Genuine id 3 request and response captured; report excerpt and video required. |
| 11 | Report Part B and guide | Explained; video outstanding. MCP itself does not perform retrieval. |
| 12 | `steps/04_rag.py:main`; `evidence/06-rag-example.txt` | Live search and grounded dog answer. |
| 13 | `tools/live_verify.py:QUESTIONS` and `main`; `evidence/07-live-rag-questions.txt` | Five topics actually tested with tool calls; video outstanding. |
| 14 | `steps/04_rag.py:main`, `src/client/main.py`, live evidence and report Part C | Decision, MCP call, observations, answer captured; video outstanding. |
| 15 | Sixth question in `evidence/07-live-rag-questions.txt`; `evidence/07b-phone-document-scan.txt` | The revised client forced MCP search after the model skipped the tool; the answer said not found in retrieved material. See `evidence/13-phone-grounded.txt` and `evidence/15-rag-regression.txt`; top K cannot prove corpus-wide absence. Video outstanding. |
| 16 | `src/client/react_agent.py:run_agent`; live challenge trace | Explicit Python loop with real Ollama/MCP. |
| 17 | `run_agent`: model decision and application `session.call_tool`; challenge trace | Live actions observed; one proposed action processed per iteration. |
| 18 | `run_agent` appends tool messages; `tests/test_assignment_agent.py:test_iterates_and_retains_observations`; live challenge | Simulated history test plus live subsequent decisions; video outstanding. |
| 19 | `run_agent`; tests in `tests/test_assignment_agent.py` for bad names, malformed arguments, errors, limit, history, coverage; `tests/test_integration.py:test_mcp_invalid_tool_and_bad_arguments` | Simulated guards and actual MCP validation checked; latest suite: 39 passed in `evidence/35-final-suite.txt`. |
| 20 | `run_agent` topic check and animal guard; live traces in `evidence/08*.txt` | Initial live response invented cat permission and a bread detail. Earlier traces show unsupported proposals and model-review false rejection; the latest run checks relevant FAQ animal passages, citations, and uncertainty, and permits bounded revision. The recorded run ended in a safe fallback; later guard edits have not been verified in a fresh live run. General factuality is not guaranteed. |
| D trace | `evidence/29-live-react-final.txt` and earlier comparison traces; later guard edits need a fresh live run | Run 29 ended in a safe fallback; run 31 was interrupted after recording multiple decisions. The latest guard correction still requires live verification. Video outstanding. |
| D multiple calls and stop | Challenge evidence; `evidence/08e-live-react-simple.txt` | Real challenge uses multiple actions; simple question stops with cited Friday hours. Video outstanding. |
| D decision/action/observation and comparison | `src/client/react_agent.py:run_agent`, `src/client/main.py:run_client`, report Part D | Explained; video outstanding. |
| D limitation and mitigation | Report and guide; failed and guarded challenge traces | Model hallucination, early stopping and coverage heuristic limits documented; video outstanding. |

Test runs: `evidence/09-automated-tests.txt` records the initial two Windows file-lock failures; explicit Chroma client cleanup fixed the isolated indexer tests (`evidence/09-indexer-tests.txt`), and the subsequent suite passed (`evidence/10-final-automated-tests.txt`). The final suite after the most recent safeguard is `evidence/11-final-suite.txt`. Subsequent revisions passed 32 tests in `evidence/17-final-suite.txt`, and a later run passed 36 tests in `evidence/28-final-suite.txt`; the latest run passed 39 tests in `evidence/35-final-suite.txt`.

A demonstration guide is not a video. No grade is guaranteed.

## Optional Streamlit interface

- `streamlit_app.py` provides the question form, mode selector, editable presets, result and iteration panels, reset control, and on-demand diagnostics.
- `src/client/ui_backend.py` connects to the existing SDK MCP session, `answer_with_retrieval`, and `run_agent` observer callback. It does not simulate tool results.
- `tests/test_ui_backend.py` exercises mode routing, observed trace propagation, fallback/error labels, missing evidence and the Streamlit widgets using simulated backends. These are unit tests, not live demonstrations.
- `evidence/38-ui-live.txt` records a real adapter-level verification of both modes on Friday closing hours using Ollama, MCP and ChromaDB. It does not claim a browser video or a fresh live run of the cat challenge.
- The existing assignment report remains unchanged. The required screen recording remains outstanding.
- `evidence/39-ui-diagnostics.txt` is a later check: MCP and the section index were available, but Ollama was not running. Start Ollama before using either mode. The earlier successful adapter run is retained separately.
- Latest complete automated test result is captured in `evidence/42-final-ui-suite.txt`; it includes simulated UI adapter and widget tests as well as real MCP subprocess integration tests.

## React and FastAPI integration verification

- `src/client/api.py` exposes local health, diagnostics, dynamic tool schemas, document listing/content and chat endpoints. It delegates inference and MCP execution to `client.ui_backend`; `tests/test_api.py` tests routing, errors, CORS and source/trace serialization with simulated responses.
- `frontend/` contains the React, Vite, TypeScript, Tailwind and Lucide dashboard. The Vite server proxies `/api` to loopback FastAPI; no cloud service or additional database is required.
- `evidence/api-live-rag.json` and `evidence/api-live-react.json` record real API responses to the Friday-hours question. Each returned a model answer and five source passages; the ReAct response contains iterations 1 and 2. These are genuine local model runs, not the cat-challenge demonstration.
- The browser preview was checked against the local servers: the dashboard rendered, presets populated the editable input, and the knowledge-base list and diagnostics used actual MCP data. The real offline test produced an actionable Ollama connection error before Ollama was started for the two live checks.
- The required narrated screen-recording remains a separate manual task. A successful live answer or a passing test suite does not guarantee correct answers to all questions.
- Full Python suite after the API changes: **57 passed**, with one pre-existing `runpy` warning from the CLI-entrypoint test; see `evidence/45-react-api-final-suite.txt`. React typecheck and production build passed. The assignment report was not modified for the optional frontend.
