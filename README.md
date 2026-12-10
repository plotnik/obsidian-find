# Obsidian Find

> [Source](https://plotnik.github.io/obsidian-find/)

Run from the server code directory. Set `VAULT_PATH` to an existing vault directory in the environment or in `.env`. Relative paths are resolved from the server working directory. Environment variables override the file.

Indexes are stored beside the vault in `vectors/<vault name>.tantivy`, `vectors/<vault name>.openai`, or `vectors/<vault name>.google`. Chroma keeps each embedding model in its own subdirectory.

Install with Python 3.11+ and start one local worker:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
.venv/bin/python -m uvicorn server:create_app --factory
```

Build the index before searching. Repeat the update after changing notes.

```sh
curl -X POST http://localhost:8000/index/update
curl http://localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"question":"How does retrieval work?","n":5}'
```

Tantivy runs locally. For semantic search set `SEARCH_BACKEND=chroma`, choose `EMBEDDING_PROVIDER=openai` or `gemini`, and supply the matching API key. Chroma stores vectors locally. The configured embedding service receives changed passages and search questions. Restart after configuration changes and run the update endpoint to index the selected vault and backend.

Run the integration tests with `pip install pytest httpx` followed by `python -m pytest`.

Preview the next update with `curl -X POST http://localhost:8000/index/estimate`. For Chroma, set `OPENAI_USD_PER_MILLION_TOKENS` or `GEMINI_USD_PER_MILLION_TOKENS` to your model's input rate. The response includes changed-note counts, chunks to embed, estimated tokens, and estimated USD. The estimate counts overlapping text in each chunk and assumes four UTF-8 bytes per token, rounded up per chunk. Accuracy varies with language and Markdown content. The estimate uses local files without sending embedding requests. Tantivy, unchanged notes, and deletions incur zero embedding cost.

## MCP clients

Start the same Uvicorn application and connect your MCP client using **Streamable HTTP** at `http://127.0.0.1:8000/mcp`. The server exposes one tool, `search`, which accepts `question` and an optional positive `n` and returns ranked chunks with source paths and positions.

