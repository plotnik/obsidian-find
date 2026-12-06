Server
======

*Searching a Markdown vault*

The chat client retrieves passages from a published index. A scan of the
vault determines which passages need indexing and supplies the same chunk
data to the cost estimate.

::

  import hashlib
  import json
  import logging
  from contextlib import asynccontextmanager
  from dataclasses import dataclass
  from pathlib import Path
  from threading import Lock
  from typing import Annotated, Literal
  from uuid import uuid4

  from fastapi import FastAPI, HTTPException
  from langchain_text_splitters import RecursiveCharacterTextSplitter
  from mcp.server import MCPServer
  from starlette.concurrency import run_in_threadpool
  from pydantic import BaseModel, Field, SecretStr, StringConstraints, model_validator
  from pydantic_settings import BaseSettings, SettingsConfigDict

  from backends import ChromaStore, TantivyStore


Configuration
-------------

Environment variables override the local ``.env`` file. Chunk size and overlap
determine passage boundaries. Keeping overlap smaller than the chunk size
lets consecutive passages share context while advancing through the note.

::

  class Settings(BaseSettings):
      model_config = SettingsConfigDict(env_file=".env", extra="ignore")
      search_backend: Literal["tantivy", "chroma"] = "tantivy"
      embedding_provider: Literal["openai", "gemini"] = "openai"
      openai_model: str = "text-embedding-3-small"
      gemini_model: str = "gemini-embedding-001"
      openai_api_key: SecretStr | None = None
      gemini_api_key: SecretStr | None = None
      openai_usd_per_million_tokens: float | None = Field(None, ge=0, allow_inf_nan=False)
      gemini_usd_per_million_tokens: float | None = Field(None, ge=0, allow_inf_nan=False)
      vault_path: Path | None = None
      top_k: int = Field(5, gt=0)
      chunk_size: int = Field(1000, gt=0)
      chunk_overlap: int = Field(200, ge=0)

      @model_validator(mode="after")
      def check_overlap(self):
          if self.chunk_overlap >= self.chunk_size:
              raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
          return self


Choosing the embedding model
----------------------------

Chroma uses the selected provider for both notes and questions so their
vectors share one coordinate space. Constructing the adapter checks the
corresponding credential.

::

  def make_embeddings(settings):
      provider = settings.embedding_provider
      key = getattr(settings, f"{provider}_api_key")
      if not key:
          raise ValueError(f"{provider.upper()}_API_KEY is required for Chroma")
      if provider == "openai":
          from langchain_openai import OpenAIEmbeddings
          return OpenAIEmbeddings(model=settings.openai_model, api_key=key)
      from langchain_google_genai import GoogleGenerativeAIEmbeddings
      return GoogleGenerativeAIEmbeddings(model=settings.gemini_model, google_api_key=key)


Describing an update
--------------------

The changed list holds replacement chunks. The removed set includes
modified notes as well as deleted ones because a shorter replacement could
otherwise leave stale chunks behind.

::

  @dataclass
  class IndexChanges:
      config: list
      hashes: dict[str, str]
      changed: list[tuple[str, list[str]]]
      removed: set[str]
      counts: dict[str, int]
      compatible: bool
      previous: str | None


Locating the index
------------------

Each backend has its own manifest. Chroma also partitions storage by
provider and model so changing models cannot reuse incompatible vectors.
The manifest names the generation available to readers.

::

  class IndexService:
      def __init__(self, settings, root):
          self.settings = settings
          self.root = root
          folder = root / "vectors" / settings.search_backend
          if settings.search_backend == "chroma":
              provider = settings.embedding_provider
              model = getattr(settings, f"{provider}_model")
              folder = folder / provider / hashlib.sha256(model.encode()).hexdigest()
              self.store = ChromaStore(folder, make_embeddings(settings))
          else:
              self.store = TantivyStore(folder)
          self.manifest = folder / "manifest.json"
          self.update_lock = Lock()
          self.reader_lock = Lock()

Selecting the vault
-------------------

Sorting immediate subdirectories makes discovery repeatable when several
names end in “ Book”. The configured vault path provides a fallback. Once
the service selects a vault, it uses relative paths to identify notes.

::

      def vault(self):
          for path in sorted(self.root.iterdir()):
              if path.name.endswith(" Book") and path.is_dir():
                  return path.resolve()
          fallback = self.settings.vault_path
          if fallback and (self.root / fallback.expanduser()).is_dir():
              return (self.root / fallback.expanduser()).resolve()
          raise HTTPException(503, 'No vault found. Set VAULT_PATH or add a directory ending in " Book".')

      def state(self):
          if self.manifest.exists():
              return json.loads(self.manifest.read_text())
          return {}

      def discard(self, generation):
          try:
              self.store.discard(generation)
          except Exception:
              logging.exception("Could not clean up generation %s", generation)

Finding changed passages
------------------------

The manifest records the vault, chunking settings, and content hashes from
the last successful update. A different vault or different chunk boundaries
require a fresh index. Otherwise a matching hash lets the scan skip
splitting that note. A rename appears as one deletion and one addition.

::

      def scan(self):
          vault = self.vault()
          config = [str(vault), self.settings.chunk_size, self.settings.chunk_overlap]
          state = self.state()
          previous = state.get("generation")
          compatible = config == state.get("config")
          old = state["hashes"] if compatible else {}
          hashes = {}
          changed = []
          splitter = RecursiveCharacterTextSplitter(chunk_size=config[1], chunk_overlap=config[2])
          for path in sorted(vault.rglob("*.md")):
              if not path.is_file():
                  continue
              source = path.relative_to(vault).as_posix()
              data = path.read_bytes()
              hashes[source] = hashlib.sha256(data).hexdigest()
              if old.get(source) != hashes[source]:
                  changed.append((source, splitter.split_text(data.decode("utf-8"))))
          deleted = old.keys() - hashes.keys()
          modified = {source for source, _ in changed if source in old}
          counts = dict(added=len(changed) - len(modified), modified=len(modified), deleted=len(deleted))
          return IndexChanges(config, hashes, changed, deleted | modified, counts, compatible, previous)

Estimating embedding cost
-------------------------

Only new and replacement chunks require fresh embeddings. The estimate
rounds up at four UTF-8 bytes per token for each chunk, so overlapping text
contributes once per occurrence. Pricing is in USD per million input
tokens. Tantivy indexing incurs zero embedding cost.

::

      def estimate(self):
          with self.update_lock:
              plan = self.scan()
          provider = model = rate = None
          tokens = chunks = 0
          method = "none"
          if self.settings.search_backend == "chroma":
              provider = self.settings.embedding_provider
              model = getattr(self.settings, f"{provider}_model")
              rate = getattr(self.settings, f"{provider}_usd_per_million_tokens")
              chunks = sum(len(texts) for _, texts in plan.changed)
              if chunks and rate is None:
                  raise HTTPException(503, f"Set {provider.upper()}_USD_PER_MILLION_TOKENS in .env.")
              if chunks:
                  method = "4_utf8_bytes_per_token"
                  tokens = sum((len(text.encode("utf-8")) + 3) // 4
                               for _, texts in plan.changed for text in texts)
          return dict(**plan.counts, backend=self.settings.search_backend, provider=provider,
                      model=model, chunks_to_embed=chunks, estimated_tokens=tokens,
                      token_estimation_method=method, usd_per_million_tokens=rate,
                      estimated_cost_usd=tokens * (rate or 0) / 1_000_000)

Publishing a generation
-----------------------

Within one server process the update lock serializes writers. The backend
builds a separate generation while readers can still search the current
one. Replacing the manifest under the reader lock publishes the completed
build after any current search finishes. A failed build leaves the previous
manifest in place.

::

      def update(self):
          with self.update_lock:
              plan = self.scan()
              if plan.compatible and not any(plan.counts.values()):
                  return plan.counts
              self.manifest.parent.mkdir(parents=True, exist_ok=True)
              generation = uuid4().hex
              try:
                  self.store.build(generation, plan.previous if plan.compatible else None, plan.changed, plan.removed)
                  temp = self.manifest.with_suffix(".tmp")
                  temp.write_text(json.dumps(dict(generation=generation, config=plan.config, hashes=plan.hashes)))
                  with self.reader_lock:
                      temp.replace(self.manifest)
              except Exception:
                  self.discard(generation)
                  raise
              if plan.previous:
                  self.discard(plan.previous)
              return plan.counts

      def search(self, question, n):
          with self.reader_lock:
              generation = self.state().get("generation")
              if not generation:
                  raise HTTPException(503, "Build the index with POST /index/update.")
              return self.store.search(generation, question, n or self.settings.top_k)


Serving the chat client
-----------------------

The request model trims the question and validates an optional result
count. The application factory shares one index service across the three
routes. Before the first update, search returns HTTP 503 with instructions
for building the index.

::

  class SearchRequest(BaseModel):
      question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
      n: int | None = Field(None, gt=0)


Sharing the index with MCP clients
----------------------------------

The HTTP routes and MCP tools use one service so both interfaces see the
same published generation and coordinate updates through the same lock.
Tool calls run blocking vault and provider operations in a worker thread.
The parent application owns the MCP transport lifespan. Mounting the
transport after the REST routes leaves its native /mcp path available.

::

  def create_app(settings=None, root=None):
      service = IndexService(settings or Settings(), root or Path.cwd())
      mcp = MCPServer("Obsidian Find")

      @mcp.tool()
      async def search(question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)],
                       n: Annotated[int, Field(gt=0)] | None = None) -> dict:
          """Search indexed Markdown chunks and return their source paths and positions."""
          request = SearchRequest(question=question, n=n)
          return await run_in_threadpool(search_notes, request)

      @mcp.tool()
      async def index_estimate() -> dict:
          """Estimate changes and embedding cost for the next index update."""
          return await run_in_threadpool(service.estimate)

      @mcp.tool()
      async def index_update() -> dict:
          """Update the local index. Chroma may incur embedding charges for changed notes."""
          return await run_in_threadpool(service.update)

      transport = mcp.streamable_http_app(stateless_http=True, json_response=True)

      @asynccontextmanager
      async def lifespan(app):
          async with mcp.session_manager.run():
              yield

      api = FastAPI(title="Obsidian Find", lifespan=lifespan)

      @api.post("/search")
      def search_notes(request: SearchRequest):
          return {"chunks": service.search(request.question, request.n)}

      @api.post("/index/estimate")
      def estimate():
          return service.estimate()

      @api.post("/index/update")
      def update():
          return service.update()

      api.mount("/", transport)
      return api
