Backends
========

*Two ways to rank a passage*

Both stores accept a note path and its ordered chunks. Each builds a named
generation and returns ranked passages with source paths and positions. The
server decides when a generation becomes visible and when it can be
discarded.

::

  from pathlib import Path
  import re
  import shutil


Indexing words with Tantivy
---------------------------

Each chunk becomes a searchable document. The text field supports word
matching, while the raw source field preserves the entire path as one term
for exact deletion. Storing both fields and the chunk position lets search
return the passage directly from the index.

::

  class TantivyStore:
      def __init__(self, path: Path):
          import tantivy

          self.tv = tantivy
          self.path = path

Replacing notes in a keyword index
----------------------------------

An incremental build starts from a copy of the published directory.
Removing documents by source clears all old chunks of a modified note
before its replacements are added. The writer commits and finishes segment
merges before publication.

::

      def build(self, generation, previous, changed, removed):
          dest = self.path / generation
          tv = self.tv
          if previous:
              shutil.copytree(self.path / previous, dest)
              index = tv.Index.open(str(dest))
          else:
              dest.mkdir()
              builder = tv.SchemaBuilder()
              builder.add_text_field("text", stored=True)
              builder.add_text_field("source", stored=True, tokenizer_name="raw")
              builder.add_unsigned_field("chunk_index", stored=True)
              index = tv.Index(builder.build(), path=str(dest))
          writer = index.writer()
          for source in removed:
              writer.delete_documents("source", source)
          for source, texts in changed:
              for i, text in enumerate(texts):
                  doc = tv.Document(text=text, source=source)
                  doc.add_unsigned("chunk_index", i)
                  writer.add_document(doc)
          writer.commit()
          writer.wait_merging_threads()

Finding matching words
----------------------

The query builder extracts words from the question and quotes each one.
Joining them with OR lets a passage match part of the question. Tantivy
ranks matching documents with BM25 and the stored fields supply the
response in rank order.

::

      def search(self, generation, question, n):
          index = self.tv.Index.open(str(self.path / generation))
          # Quote each word so chat punctuation and operators are literal input.
          terms = re.findall(r"[^\W_]+", question, re.UNICODE)
          if not terms:
              return []
          query = index.parse_query(" OR ".join(f'"{term}"' for term in terms), ["text"])
          searcher = index.searcher()
          if not searcher.num_docs:
              return []
          result = searcher.search(query, min(n, searcher.num_docs))
          chunks = []
          for _, address in result.hits:
              doc = searcher.doc(address)
              chunks.append({key: doc.get_first(key) for key in ("text", "source", "chunk_index")})
          return chunks

      def discard(self, generation):
          shutil.rmtree(self.path / generation, ignore_errors=True)


Indexing vectors with Chroma
----------------------------

One persistent database holds a collection per generation. Each collection
uses cosine distance. The embedding adapter supplied by the server encodes
both documents and queries.

::

  class ChromaStore:
      def __init__(self, path, embeddings):
          import chromadb

          self.db = chromadb.PersistentClient(path=str(path))
          self.embeddings = embeddings

Reusing embeddings
------------------

An incremental build copies retained documents, metadata, and vectors
together from the previous collection in pages of 128. Changed notes are
embedded in groups of up to 64 chunks. Positions count from the start of
the note so chunk identifiers remain consistent across batches.

::

      def build(self, generation, previous, changed, removed):
          collection = self.db.create_collection(generation, embedding_function=None,
                                                 metadata={"hnsw:space": "cosine"})
          if previous:
              old = self.db.get_collection(previous, embedding_function=None)
              for offset in range(0, old.count(), 128):
                  batch = old.get(limit=128, offset=offset, include=["embeddings", "documents", "metadatas"])
                  keep = [i for i, meta in enumerate(batch["metadatas"]) if meta["source"] not in removed]
                  if keep:
                      collection.add(**{key: [batch[key][i] for i in keep]
                                        for key in ("ids", "documents", "metadatas", "embeddings")})
          for source, texts in changed:
              for start in range(0, len(texts), 64):
                  group = texts[start:start + 64]
                  indices = range(start, start + len(group))
                  collection.add(ids=[f"{source}:{i}" for i in indices], documents=group,
                                 metadatas=[{"source": source, "chunk_index": i} for i in indices],
                                 embeddings=self.embeddings.embed_documents(group))

Retrieving nearby passages
--------------------------

An empty collection can answer immediately. Otherwise the adapter embeds
the question once and Chroma retrieves the nearest stored vectors. Pairing
each returned document with its metadata preserves rank order and
identifies the original passage.

::

      def search(self, generation, question, n):
          collection = self.db.get_collection(generation, embedding_function=None)
          count = collection.count()
          if not count:
              return []
          result = collection.query(query_embeddings=[self.embeddings.embed_query(question)],
                                    n_results=min(n, count), include=["documents", "metadatas"])
          return [dict(meta, text=text) for text, meta in zip(result["documents"][0], result["metadatas"][0])]

      def discard(self, generation):
          self.db.delete_collection(generation)
