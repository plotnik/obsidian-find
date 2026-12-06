# Obsidian Find

Run from the directory containing your vault or set `VAULT_PATH` in `.env`. The first immediate directory ending in ` Book` in lexicographic order takes precedence. Environment variables override the file.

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

Start the same Uvicorn application and connect your MCP client using **Streamable HTTP** at `http://127.0.0.1:8000/mcp`. The client can discover three tools:

| Tool | Arguments | Result |
| --- | --- | --- |
| `index_estimate` | None | Pending note changes and estimated embedding cost |
| `index_update` | None | Counts of added, modified, and deleted notes |
| `search` | `question`, optional positive `n` | Ranked chunks with source paths and positions |

Both interfaces share the configured vault, backend, and index. Build the first index with `index_update` before calling `search`.
