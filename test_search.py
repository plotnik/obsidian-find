import pytest
from fastapi.testclient import TestClient
from server import Settings, create_app


class Embeddings:
    def __init__(self):
        self.documents = []

    def embed_documents(self, texts):
        self.documents.extend(texts)
        if "FAIL" in texts:
            raise RuntimeError("embedding failure")
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float("apple" in text), float("apple" not in text)]


@pytest.mark.parametrize("backend", ["chroma", "tantivy"])
def test_updates(tmp_path, monkeypatch, backend):
    embeddings = Embeddings()
    monkeypatch.setattr("server.make_embeddings", lambda settings: embeddings)
    vault = tmp_path / "My Notes"
    (vault / "nested").mkdir(parents=True)
    (tmp_path / "B Book").mkdir()
    monkeypatch.setenv("VAULT_PATH", "../My Notes")
    settings = Settings(_env_file=None, search_backend=backend)
    root = tmp_path / "B Book"
    client = TestClient(create_app(settings, root))
    first = vault / "nested" / "fruit.md"
    first.write_text("apple")
    other = vault / "note.md"
    other.write_text("banana")
    query = {"question": "apple?", "n": 1}
    assert client.post("/search", json=query).status_code == 503
    assert client.post("/search", json={"question": " "}).status_code == 422
    assert client.post("/search", json={**query, "n": 0}).status_code == 422
    update = lambda: client.post("/index/update").json()
    assert update() == dict(added=2, modified=0, deleted=0)
    expected = dict(text="apple", source="nested/fruit.md", chunk_index=0)
    assert client.post("/search", json=query).json()["chunks"] == [expected]
    assert update() == dict(added=0, modified=0, deleted=0)
    other.rename(vault / "renamed.md")
    assert update() == dict(added=1, modified=0, deleted=1)
    if backend == "chroma":
        assert embeddings.documents.count("apple") == 1
        first.write_text("FAIL")
        with pytest.raises(RuntimeError, match="embedding failure"):
            update()
        assert client.post("/search", json=query).json()["chunks"] == [expected]
    first.write_text("apple pie")
    assert update() == dict(added=0, modified=1, deleted=0)
    suffix = "openai" if backend == "chroma" else "tantivy"
    assert (tmp_path / "vectors" / f"My Notes.{suffix}").is_dir()
    client = TestClient(create_app(settings, root))
    assert client.post("/search", json=query).json()["chunks"][0]["text"] == "apple pie"


def test_absolute_vault_and_chunk_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr("server.make_embeddings", lambda settings: Embeddings())
    vault = tmp_path / "notes"
    vault.mkdir()
    (vault / "long.md").write_text("abcdefghijklmnop")
    settings = Settings(_env_file=None, search_backend="chroma", vault_path=vault,
                        chunk_size=10, chunk_overlap=4)
    client = TestClient(create_app(settings, tmp_path))
    assert client.post("/index/update").json()["added"] == 1
    chunks = client.post("/search", json={"question": "notes"}).json()["chunks"]
    assert sorted((c["chunk_index"], c["text"]) for c in chunks) == [
        (0, "abcdefghij"), (1, "ghijklmnop")]


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_embedding_provider(provider, monkeypatch):
    from unittest.mock import Mock
    from server import make_embeddings

    factory = Mock()
    target = {"openai": "langchain_openai.OpenAIEmbeddings",
              "gemini": "langchain_google_genai.GoogleGenerativeAIEmbeddings"}[provider]
    monkeypatch.setattr(target, factory)
    settings = Settings(_env_file=None, vault_path=".", embedding_provider=provider,
                        **{f"{provider}_api_key": "test-key", f"{provider}_model": "chosen-model"})
    assert make_embeddings(settings) is factory.return_value
    assert factory.call_args.kwargs["model"] == "chosen-model"


def test_incremental_cost_estimate(tmp_path, monkeypatch):
    embeddings = Embeddings()
    monkeypatch.setattr("server.make_embeddings", lambda settings: embeddings)
    vault = tmp_path / "Demo Book"
    vault.mkdir()
    note = vault / "notes.md"
    note.write_text("abcdefghijklmnop")
    settings = Settings(_env_file=None, search_backend="chroma", embedding_provider="gemini", vault_path=vault,
                        chunk_size=10, chunk_overlap=4, gemini_usd_per_million_tokens=2)
    client = TestClient(create_app(settings, tmp_path))
    estimate = client.post("/index/estimate").json()
    assert estimate["chunks_to_embed"] == 2
    assert estimate["estimated_tokens"] == 6
    assert estimate["estimated_cost_usd"] == pytest.approx(0.000012)
    assert embeddings.documents == []
    assert client.post("/index/update").json()["added"] == 1
    assert client.post("/index/estimate").json()["estimated_cost_usd"] == 0
    assert (tmp_path / "vectors" / "Demo Book.google").is_dir()
    note.unlink()
    estimate = client.post("/index/estimate").json()
    assert estimate["deleted"] == 1
    assert estimate["estimated_cost_usd"] == 0

@pytest.mark.parametrize("configured", [None, "", "missing", "file"])
def test_invalid_vault(tmp_path, monkeypatch, configured):
    (tmp_path / "A Book").mkdir()
    (tmp_path / "file").touch()
    monkeypatch.delenv("VAULT_PATH", raising=False)
    if configured is not None:
        monkeypatch.setenv("VAULT_PATH", configured)
    with pytest.raises(ValueError, match="(?i)vault_path"):
        create_app(Settings(_env_file=None), tmp_path)
