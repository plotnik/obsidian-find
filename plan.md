# FastAPI search for an Obsidian vault

## API

Build an API-only service for the existing chat client. Each request searches the vault using the question as submitted and returns ranked Markdown passages.

- `POST /search` accepts `{"question": "How does indexing work?", "n": 5}`. Return a `chunks` array in relevance order. Each chunk contains `text`, the vault-relative `source` path, and its zero-based `chunk_index` within the note.
- `n` is optional and defaults to `TOP_K` from `.env`. Reject blank questions and nonpositive counts with HTTP 422. Return fewer than `n` chunks when fewer match.
- `POST /index/update` takes no body. It builds the configured index on first use and applies additions, edits, renames, and deletions on subsequent calls. Return counts of added, modified, and deleted notes. Before the first successful build, `/search` returns HTTP 503 with instructions to call the update endpoint.

## Indexing and configuration

- At update time, inspect immediate subdirectories of the server’s working directory. Select the first name ending in the literal ` Book` suffix, using lexicographic order to make “first” deterministic. Recursively index UTF-8 `.md` files. 
If no vault exists, take path to vault from config file.
Example: 
`VAULT_PATH=/Users/eabramovich/Documents/books/2026/26-03/udemy_langchain_code/Udemy LangChain Book`

- Adapt the file hashing, change detection, Markdown loading, and recursive splitting from the [local Obsidian Chat script](/Users/eabramovich/Documents/books/2026/26-03/udemy_langchain_code/ch04/37_document_loaders/o_chat_lc.py). Keep the script’s defaults of 1,000 characters per chunk and 200 characters of overlap.

- Load settings from `.env`, with environment variables taking precedence. Provide `.env.example` with `SEARCH_BACKEND=tantivy`, `EMBEDDING_PROVIDER=openai`, provider-specific model settings, `TOP_K=5`, `CHUNK_SIZE=1000`, and `CHUNK_OVERLAP=200`. Require only the selected provider’s API key when using Chroma.

- Use the Tantivy Python bindings for embedded full-text search. Index one document per chunk and rank with BM25. Treat chat input as plain text, including punctuation. Store the index under `vectors/tantivy/`.

- Use persistent Chroma with LangChain’s OpenAI or Google Gemini embedding adapter. Use the same configured model for documents and queries. Store indexes under `vectors/chroma/`, isolated by provider and model so switching configurations cannot mix embedding spaces.

- Track the vault identity and chunking settings with each index. Publish updates from a staged generation only after indexing succeeds. Serialize updates and keep the last successful generation searchable during updates or provider failures. Reuse unchanged embeddings on incremental updates.

## Verification and delivery

- Test with temporary vaults covering deterministic discovery, nested notes, overlapping chunks, first build, unchanged updates, edits, renames, deletions, and persistence after restart.

- Exercise `/search` against a real Tantivy index and a persistent Chroma index with deterministic test embeddings. Verify result order and source attribution. Test provider selection and failure recovery with mocked OpenAI and Gemini clients.

- Include setup and startup instructions, and `curl` examples for indexing and searching. Use a single local Uvicorn worker as the supported deployment default.
