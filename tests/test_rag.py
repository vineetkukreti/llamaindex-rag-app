import app.rag as rag


def test_empty_data_dir_yields_empty_index(isolated):
    index = rag.get_index()
    assert index.docstore.docs == {}


def test_builds_persists_and_reloads(isolated):
    data_dir, storage_dir = isolated
    (data_dir / "a.txt").write_text("LlamaIndex builds vector indexes.")
    rag.get_index()
    assert (storage_dir / "docstore.json").exists()

    rag._index = None  # force reload from disk
    reloaded = rag.get_index()
    assert len(reloaded.docstore.docs) >= 1


def test_add_documents_and_query_returns_sources(isolated):
    data_dir, _ = isolated
    f = data_dir / "b.md"
    f.write_text("# Notes\nRetrieval augmented generation grounds answers.")
    assert rag.add_documents([f]) == 1

    result = rag.query("What grounds answers?", top_k=1)
    assert isinstance(result["answer"], str)
    assert len(result["sources"]) == 1
    src = result["sources"][0]
    assert "grounds answers" in src["text"]
    assert src["metadata"]["file_name"] == "b.md"


def test_get_index_is_cached(isolated):
    assert rag.get_index() is rag.get_index()
