"""Offline fixtures: mock LLM + embeddings, isolated data/storage dirs.

No test touches the OpenAI API or the repo's real data/ and storage/ dirs.
"""
import pytest
from fastapi.testclient import TestClient
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

import app.main as main
import app.rag as rag


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    storage_dir = tmp_path / "storage"
    data_dir.mkdir()
    for mod in (rag, main):
        monkeypatch.setattr(mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(rag, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(rag, "_index", None)
    # Mark models as configured so the real OpenAI clients are never built.
    monkeypatch.setattr(rag, "_configured", True)
    Settings.llm = MockLLM(max_tokens=16)
    Settings.embed_model = MockEmbedding(embed_dim=8)
    return data_dir, storage_dir


@pytest.fixture
def client(isolated):
    return TestClient(main.app)
