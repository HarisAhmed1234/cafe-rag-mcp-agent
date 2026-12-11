# The Wandering Kettle: Café Knowledge Assistant

A local café question-answering application built for an AI engineering assignment. It combines ChromaDB retrieval, MCP tools, an Ollama language model, and an explicit Python ReAct loop. The React interface shows answers alongside tool calls and retrieved passages.

## Features

- One-shot retrieval-augmented answers and iterative ReAct mode.
- Section-based semantic search over café documents, with a whole-document baseline for comparison.
- MCP tool discovery and invocation, with raw JSON-RPC and SDK examples.
- An evidence panel, document browser, tool list, and service diagnostics.
- A bounded agent loop with validation and a safe fallback when an answer cannot be verified.

## Getting started (Windows PowerShell)

Install Python 3.11 or newer, Node.js, and Ollama. Start Ollama and install a suitable model (the recorded runs used `qwen3:14b`; it requires sufficient memory). From the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . pytest pytest-asyncio
ollama pull qwen3:14b
$env:PYTHONPATH = "$PWD\src"
$env:OLLAMA_MODEL = 'qwen3:14b'
$env:RAG_DISABLE_THINKING = '1'
.\.venv\Scripts\python.exe -m server.indexer
.\.venv\Scripts\python.exe -m uvicorn client.api:app --host 127.0.0.1 --port 8000
```

Indexing downloads the `intfloat/multilingual-e5-small` embedding model on first use. The indexer rebuilds the project collections. In another terminal, from the repository directory:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open the local address printed by Vite, normally http://127.0.0.1:5173/. The model, index, and installed dependencies are not included in the repository.

## Assignment materials

- [Run and demonstration guide](ASSIGNMENT_RUN_GUIDE.md): setup, commands, and the recording checklist.
- [Verification matrix](VERIFICATION_MATRIX.md): requirement mapping and limitations.
- [Report](assignment_report.pdf) and [execution evidence](evidence/).
- [ReAct agent](src/client/react_agent.py) and [MCP server](src/server/main.py).

Model outputs can vary. Check answers against retrieved passages; top-K retrieval does not prove that information is absent from the whole collection.

## Attribution

This project builds on [MCP RAG from scratch](https://github.com/t-ishii66/mcp-rag-from-scratch) by Tsuyoshi Ishii and contributors. The original examples and history are retained alongside the assignment extensions.

## Demo video

[Watch or download the assignment demo](assignment_demo.mp4).

