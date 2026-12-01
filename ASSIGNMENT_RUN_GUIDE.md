# Assignment extension and run guide

This project extends [MCP RAG from scratch](https://github.com/t-ishii66/mcp-rag-from-scratch). The original seven café documents and progressive examples are retained. The new `sections` index splits at uppercase section headings and attaches source and section metadata. The original `documents` collection remains available as a whole-file baseline. The MCP `search` tool uses sections, whereas `list_documents` and `get_document` use the full-file index. The explicit agent loop is in `src/client/react_agent.py`.

## Setup on Windows PowerShell

Install Python 3.11+, Ollama, and a tool-capable model. From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e . pytest pytest-asyncio
ollama pull qwen3:1.7b
$env:PYTHONPATH = "$PWD\src"
$env:OLLAMA_MODEL = 'qwen3:1.7b'
python -m server.indexer
```

The first indexing run downloads `intfloat/multilingual-e5-small` from Hugging Face; allow several hundred MB and internet access. Ollama must be running. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly for every Python command instead. Rebuilding the index deletes and recreates the project's `documents` and `sections` collections.

## Run and capture evidence

```powershell
python steps/01_chromadb.py
python tools/assignment_retrieval.py
python steps/02_mcp_raw.py
python steps/03_mcp_sdk.py
python steps/04_rag.py
python -m client.main
python -m client.react_agent
python -m pytest tests/test_assignment_agent.py -q
```

The scripts launch the MCP server using the active Python interpreter. `PYTHONPATH` must be inherited by the server. The original interactive client is one-shot; the new agent repeatedly asks the model to decide and prints every tool action and observation. You can supply a question as arguments to the last command. The default is the cat, food, and allergy challenge. Search ranking and generated answers depend on model version and must be inspected, especially missing information and allergy warnings. The scripted comparison prints five questions, top-three source names, distances, excerpts, and whether a manually selected relevant file appeared. This is a small diagnostic, not a general retrieval benchmark. A hit in the expected file does not prove the passage answers the question.

## Demo plan

1. Show the seven text files, the original indexing flow, and run Step 1. Describe E5's `passage:` and `query:` prefixes, Chroma vectors, distances, and top-k. Run the five-query comparison. Inspect each result, discuss irrelevant results and the section-versus-whole-file difference; do not assume the expected source is the only valid one. Explain that a paraphrase such as “Can my dog sit outdoors?” can find “Dogs are welcome on the small terrace” without exact word overlap.
2. Run Step 2 and point out `initialize`, the response, `notifications/initialized`, `tools/list`, and `tools/call`. Run Step 3, identify the client and `server.main`, and show `search`, `list_documents`, and `get_document`. Explain that MCP carries discovery and invocation messages; Chroma and E5 perform search.
3. Run Step 4 and the interactive client. Ask five questions across hours, food, drinks, pets, and allergies; inspect sources and answers. Ask “What is the owner's phone number?” and verify the answer says it is unavailable. The revised one-shot client requires a successful document retrieval before it generates an answer; inspect the retrieved passages and answer because the language model can still hallucinate.
4. Run the ReAct agent on its default challenge. Show at least three iterations, each selected tool, arguments, result, subsequent decision, and final response. The cat policy is not stated: the dog terrace rule cannot establish it. Show a separate simple question that ends in a final answer. Explain reasoning/decision (model request), action (application executes `session.call_tool`), and observation (tool result appended to history). Demonstrate failure handling via tests. One limitation is that a small model may stop early or repeat searches; improve by tracking topic coverage and repeat calls, or evaluating a stronger model. Do not claim the prompt guarantees factuality.

Capture real terminal output and screen recording after completing the runs. The assignment also requires a 2–4 page report and video; neither should claim tests or traces that did not happen.

## Recorded verification and reproducibility notes

The live evidence in `evidence/` was produced with Python 3.12, ChromaDB 1.5.9, MCP SDK 2.3.0, Ollama `qwen3:14b`, and the original `intfloat/multilingual-e5-small` weights. The E5 weights had SHA-256 `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`. An existing, locally downloaded copy can be used by setting `$env:RAG_EMBEDDING_MODEL = (Resolve-Path .\model-cache).Path`; this is the same E5 model, not a replacement. If using the default model ID, omit this variable and permit the first download. Use `$env:OLLAMA_MODEL='qwen3:14b'` only if that larger model is installed and fits the machine; the starter default is `qwen3:1.7b`. For faster Qwen runs, `$env:RAG_DISABLE_THINKING='1'` disables optional thinking output in the agent while preserving model-selected tool actions. It does not guarantee tool selection or correctness.

The five comparison questions are Friday hours, dog terrace, plant-based food, croissant price, and wheelchair accessibility. With the captured run, the expected hours file rose from rank 3 in the full-file baseline to rank 1 in sections. The dog, plant-based and croissant queries had relevant top results in both, although section text was shorter. Neither top-three result set found the expected directions file for the wheelchair question; the documents also do not give a clear wheelchair-accessibility policy. These five cases are a small manual diagnostic, not proof that chunking always improves retrieval. Inspect `evidence/03-retrieval-comparison.txt` for all text and distances.

The first live ReAct run (`evidence/08-live-react-challenge.txt`) is preserved as a failure: it inferred cat permission from a dog policy and attached an unsupported bread detail. Do not present that run as correct. The agent now executes one proposed action per iteration, validates tool arguments, retains observations, and has a conservative guard for requested animal species absent from the observations; the model may synthesize an uncertainty only when citation and evidence checks pass. If the proposed answer fails a check, the application sends a corrective observation and permits another bounded decision; it falls back to source excerpts if revision or review fails. This protects that class of uncertainty, but it does not automatically verify all factual claims or allergies.

## Screen recording sequence and checklist

Record the screen and narrate; no video has been recorded yet. Keep the terminal and source text legible and show genuine output.

- **Setup:** show this guide, the seven files in `data/documents`, the selected model and the index command. Explain that the fictional café prevents reliance on prior world knowledge.
- **Part A:** run `python steps/01_chromadb.py`; show file loading, 384-vector dimensions, query prefixes and cosine distance for the tested collection. Explain top K. Show `python tools/assignment_retrieval.py` and inspect all five questions and actual passages. Explain the successful paraphrase and the wheelchair miss; compare rank and context length before/after section splitting.
- **Part B:** run `python steps/02_mcp_raw.py`; explain initialize request/response, initialized notification, `tools/list` and `tools/call`, IDs and stdio. Run `python steps/03_mcp_sdk.py` and identify `src/server/main.py`, the client, search, list_documents and get_document. Trace the real search response. Explain that MCP standardizes discovery/invocation; Chroma and E5 do retrieval.
- **Part C:** run `python steps/04_rag.py` and `python tools/live_verify.py`; show the actual model decision, MCP arguments and observation, and final answer for five topics. Include the missing owner-phone question and report the actual result. Explain that the revised one-shot client forces search if the model skips tools, but a retrieval result does not itself guarantee a correct answer.
- **Part D:** run `python -m client.react_agent` using the exact default challenge and show at least three model decisions, tool names, arguments and observations, followed by the final outcome. Show one simpler question using `python -m client.react_agent "What are the Friday closing hours?"`. Explain one-shot versus repeated decision/action/observation and the history, validation, error handling and maximum-step safe stop. Explain the actual initial hallucination and the guard, plus its limitations. A single model response containing several calls is one iteration; show a genuine multi-iteration trace rather than counting parallel calls as iterations.
- **Before submission:** compare the recording with every row of `VERIFICATION_MATRIX.md`, include an authentic report with the required terminal evidence, and add your own identifying details. Do not say a result passed if the captured run shows otherwise.

In the earlier negative test the model skipped retrieval. In the revised run (`evidence/13-phone-grounded.txt`) the application forced MCP search before the model said the number was not found in retrieved material. The independent seven-file term scan adds evidence for the searched terms, but top-K retrieval alone cannot prove absence from every document.

The latest agent separately checks cited filenames and missing-animal uncertainty, and asks a model reviewer to assess evidence support for the missing-animal case. Rejected candidates are recorded and fed back for bounded revision; reviewer failure or exhausted retries produces a safe excerpt fallback. The review model can itself be wrong, so inspect its verdict and the final output against the cited source passages. The FAQ animal-policy check is scoped to FAQ passages, not unrelated mentions of animal products in other files.

## Streamlit demonstration interface

The optional Streamlit interface uses the same MCP server, ChromaDB collections, E5 embeddings, one-shot client and explicit ReAct loop as the terminal examples. It does not replace the required assignment demonstrations or the three-page report.

From the project folder in Windows PowerShell 5.1 or later, with Python 3.11+ and Ollama installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . pytest pytest-asyncio
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:OLLAMA_MODEL = 'qwen3:1.7b'
ollama pull qwen3:1.7b
.\.venv\Scripts\python.exe -m server.indexer
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Keep Ollama running. The first index build downloads `intfloat/multilingual-e5-small`; do not substitute another embedding model for an existing index. The `RAG_EMBEDDING_MODEL` variable may point to a local copy of those **same** weights. On this machine the verified weights are already in `model-cache` and the previously built index uses that path, so for this checkout set the following before running the UI or tests:

```powershell
$env:RAG_EMBEDDING_MODEL = (Join-Path (Get-Location) 'model-cache')
$env:OLLAMA_MODEL = 'qwen3:14b'  # only if this installed model fits your machine
$env:RAG_DISABLE_THINKING = '1' # optional for faster ReAct decisions
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. Select **One-Shot RAG** or **Iterative ReAct Agent**, enter a question, and press Submit. Presets are optional: select one, press **Use preset**, and edit the text before submitting. The result and the actual MCP actions, returned passages, source filenames, distances, and revision observations are shown in expandable trace panels. Model answers, application fallbacks and execution errors have distinct labels. Use **Check services** to discover the server tools and check Ollama, MCP, and the section index; this does not ask the model to generate text. Use **Reset conversation and trace** to clear the current question and result. A question executes on form submission, not on ordinary reruns.

The indicators check connectivity and index availability; they do not certify retrieval relevance, model correctness, or that an installed model will fit in memory. Model calls use a five-minute HTTP timeout and the UI adapter has a fifteen-minute overall limit. The same source and policy caveats as the CLI apply. A generated answer or model review can still be wrong, so inspect the cited passages, particularly animal policies and allergy cross-contact.

To reproduce the automated checks in this checkout:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:RAG_EMBEDDING_MODEL = (Join-Path (Get-Location) 'model-cache')
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
.\.venv\Scripts\python.exe -m pytest -q
```

For the required video, use the Part A–D recording checklist above. The UI is an optional visual aid: show the selected mode and editable question, expand the real source and action panels, explain the MCP exchange and ReAct decisions, and include the missing-information test. Record the video separately; no video is included in this project.

If diagnostics report that Ollama is unavailable, start the Ollama application or run `ollama serve` in a separate terminal, then use **Check services** again. A successful connection does not mean the configured model is installed; use `ollama list` and select an installed tool-capable model with `$env:OLLAMA_MODEL` before starting Streamlit. The current local diagnostics capture is `evidence/39-ui-diagnostics.txt`.

## React dashboard and local FastAPI bridge

The React dashboard is a local development interface for the same MCP, E5/ChromaDB, one-shot RAG and explicit ReAct code. It does not replace the Streamlit interface or the assignment report. The API binds to `127.0.0.1` by default; Vite proxies `/api` to that local service. Conversation and trace state are stored only in the current browser page; **Reset conversation** clears them and is disabled while a request is running.

From Windows PowerShell 5.1 or later, use separate terminals. In the first terminal:

```powershell
cd 'C:\Users\haris\Downloads\AI-ENG-ASS3\starter'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . pytest pytest-asyncio
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:RAG_EMBEDDING_MODEL = (Join-Path (Get-Location) 'model-cache')
$env:OLLAMA_MODEL = 'qwen3:14b'
$env:RAG_DISABLE_THINKING = '1'  # optional; affects the ReAct model call
ollama list
.\.venv\Scripts\python.exe -m uvicorn client.api:app --host 127.0.0.1 --port 8000
```

The local `model-cache` setting is for the verified E5 files in this checkout; on a fresh machine either download the same `intfloat/multilingual-e5-small` model automatically by omitting that variable, or set it to an existing copy of those exact weights. Build the indexes with `.\.venv\Scripts\python.exe -m server.indexer` if they are absent. The indexer rebuilds the project's `documents` and `sections` collections. Install the configured tool-capable Ollama model if missing, e.g. `ollama pull qwen3:1.7b`, and set `$env:OLLAMA_MODEL` accordingly. Start the Ollama application or run `ollama serve` in another terminal if `ollama list` cannot connect. Do not silently change the embedding model for an existing index.

In a second PowerShell terminal:

```powershell
cd 'C:\Users\haris\Downloads\AI-ENG-ASS3\starter\frontend'
npm.cmd install
npm.cmd run dev
```

Open **http://127.0.0.1:5173/**. Select One-Shot RAG or Iterative ReAct, type a question or select an editable preset, and submit. The right inspector shows the actual backend events, observations, sources and distances; use its toggle to open it on smaller screens. Knowledge Base calls the existing MCP document tools. MCP Tools displays discovered schemas. System Diagnostics performs live connectivity checks without asking the model to generate an answer. The model indicator means the configured name was returned by Ollama's model list, not that the model can necessarily fit in memory.

For the assignment demonstration, use the Part A–D checklist above: show the original vector and raw JSON-RPC examples, then use the dashboard to show a one-shot question, the exact editable cat challenge in ReAct mode, tool arguments and observations, source passages and any validation feedback. Also show the absent phone-number question and describe the limits of top-K retrieval. Record the video separately; no video is supplied.

To check the implementation from PowerShell:

```powershell
cd 'C:\Users\haris\Downloads\AI-ENG-ASS3\starter'
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:RAG_EMBEDDING_MODEL = (Join-Path (Get-Location) 'model-cache')
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -m pytest -p pytest_asyncio.plugin -q
cd frontend
npm.cmd run typecheck
npm.cmd run build
```

API endpoints: `GET /api/health`, `GET /api/diagnostics`, `GET /api/tools`, `GET /api/documents`, `GET /api/documents/{name}`, and `POST /api/chat` (`{"mode":"rag"|"react","question":"..."}`). Results preserve the existing answer origin, actual trace messages and extracted source passages. API tests use simulated backend responses; live evidence must be identified separately. The interface uses request-response rather than streaming, so long model calls show a loading state and reveal their completed trace afterwards.
