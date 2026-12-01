"""
Shared fixtures and setup for the tests

Before any test runs, rebuild the ChromaDB index.
"""

import pytest
import shutil
from pathlib import Path

# uv sync installs the project in editable mode, so server / client can be
# imported directly without touching sys.path.
from server.indexer import index_documents
from server.config import CONFIG


@pytest.fixture(scope="session", autouse=True)
def setup_test_database(tmp_path_factory):
    """Isolate tests from any existing application database."""
    import os
    chroma_path = tmp_path_factory.mktemp("chroma")
    previous_path = CONFIG["chroma_path"]
    previous_env = os.environ.get("RAG_CHROMA_PATH")
    CONFIG["chroma_path"] = chroma_path
    os.environ["RAG_CHROMA_PATH"] = str(chroma_path)
    index_documents(CONFIG["documents_path"], chroma_path)
    yield
    CONFIG["chroma_path"] = previous_path
    if previous_env is None:
        os.environ.pop("RAG_CHROMA_PATH", None)
    else:
        os.environ["RAG_CHROMA_PATH"] = previous_env
