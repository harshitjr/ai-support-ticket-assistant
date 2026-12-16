"""Builds the search index. Repeatable: same input files -> same output files (no timestamps)."""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .kb import Chunk, dev_terms, load_kb


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding  # imported lazily: slow import

    return TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.CACHE_DIR / "fastembed"))


def embed_passages(texts: list[str]) -> np.ndarray:
    vecs = np.array(list(embedder().passage_embed(texts)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def embed_query(text: str) -> np.ndarray:
    v = np.array(next(iter(embedder().query_embed([text]))), dtype=np.float32)
    return v / np.linalg.norm(v)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(config.ROOT).as_posix()
    except ValueError:
        return path.name


def build(tickets_path: Path, index_dir: Path = config.INDEX_DIR) -> dict:
    tickets_path = Path(tickets_path)
    chunks = load_kb(tickets_path)
    vecs = embed_passages([c.search_text for c in chunks])

    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    np.save(index_dir / "embeddings.npy", np.round(vecs, 6))
    (index_dir / "dev_terms.json").write_text(json.dumps(dev_terms(chunks), indent=1), encoding="utf-8")
    manifest = {
        "embed_model": config.EMBED_MODEL,
        "n_chunks": len(chunks),
        "n_sources": len({c.source_id for c in chunks}),
        "inputs": {_rel(p): _sha(p) for p in [tickets_path, *sorted(config.MODULES_DIR.glob("*.txt"))]},
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return manifest


def load(index_dir: Path = config.INDEX_DIR) -> tuple[list[Chunk], np.ndarray, list[str]]:
    if not (index_dir / "chunks.json").exists():
        print(f"[index] no index in {index_dir}; building it from {config.DEFAULT_TICKETS}", file=sys.stderr)
        build(config.DEFAULT_TICKETS, index_dir)
    chunks = [Chunk(**d) for d in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
    vecs = np.load(index_dir / "embeddings.npy")
    terms = json.loads((index_dir / "dev_terms.json").read_text(encoding="utf-8"))
    return chunks, vecs, terms
