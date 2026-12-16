"""Hybrid retrieval: BM25 + dense embeddings + exact error-code / version links, fused with RRF.

Each sentence of the ticket is also searched on its own, so a ticket that reports
two problems can find a source for each (multi-query retrieval).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .index import embed_query, load
from .ingest import TicketFeatures, tokenize
from .kb import Chunk

K = config.RRF_K
MAX_RRF = 3.0 / (K + 1)          # best possible: top in BM25, top in dense, error-code hit


@dataclass
class Candidate:
    source_id: str
    source_type: str
    score: float                  # fused score, 0..1
    dense: float                  # best cosine similarity of any chunk of this source
    code_match: bool
    chunks: list[Chunk] = field(default_factory=list)   # best chunks of this source, best first

    @property
    def best(self) -> Chunk:
        return self.chunks[0]


@dataclass
class Retrieval:
    candidates: list[Candidate]
    queries: list[str]

    def get(self, source_id: str) -> Candidate | None:
        return next((c for c in self.candidates if c.source_id == source_id), None)


class Retriever:
    def __init__(self, index_dir=config.INDEX_DIR):
        self.chunks, self.vecs, self.dev_terms = load(index_dir)
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in self.chunks])
        self.source_ids = {c.source_id for c in self.chunks}

    def warm_up(self) -> None:
        embed_query("warm up")

    def _rrf(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        bm = self.bm25.get_scores(tokenize(query))
        dense = self.vecs @ embed_query(query)
        rrf = np.zeros(len(self.chunks))
        for scores, require_positive in ((bm, True), (dense, False)):
            order = np.argsort(-scores, kind="stable")
            for rank, i in enumerate(order, start=1):
                if require_positive and scores[i] <= 0:
                    break
                rrf[i] += 1.0 / (K + rank)
        return rrf, dense

    def search(self, f: TicketFeatures, n_sources: int = 10) -> Retrieval:
        queries = [f.text]
        if len(f.sentences) > 1:
            queries += f.sentences
        fused = np.zeros(len(self.chunks))
        best_dense = np.full(len(self.chunks), -1.0)
        for q in queries:
            rrf, dense = self._rrf(q)
            fused = np.maximum(fused, rrf)
            best_dense = np.maximum(best_dense, dense)

        codes = set(f.error_codes)
        low_text = f.text.lower()
        code_hit = np.zeros(len(self.chunks), dtype=bool)
        for i, c in enumerate(self.chunks):
            if codes and codes & set(c.error_codes):
                fused[i] += 1.0 / (K + 1)
                code_hit[i] = True
            if f.versions and any(v in c.search_text for v in f.versions):
                fused[i] += 0.5 / (K + 1)
            if c.meta.get("subject") and c.meta["subject"].lower() in low_text:
                fused[i] += 0.25 / (K + 1)

        by_source: dict[str, Candidate] = {}
        for i in np.argsort(-fused, kind="stable"):
            c = self.chunks[i]
            cand = by_source.get(c.source_id)
            if cand is None:
                by_source[c.source_id] = Candidate(
                    source_id=c.source_id, source_type=c.source_type,
                    score=float(min(1.0, fused[i] / MAX_RRF)), dense=float(best_dense[i]),
                    code_match=bool(code_hit[i]), chunks=[c])
            else:
                cand.dense = max(cand.dense, float(best_dense[i]))
                cand.code_match = cand.code_match or bool(code_hit[i])
                if len(cand.chunks) < 3 and fused[i] > 0.5 * cand.score * MAX_RRF:
                    cand.chunks.append(c)
        ranked = sorted(by_source.values(), key=lambda c: (-c.score, c.source_id))[:n_sources]
        return Retrieval(candidates=ranked, queries=queries)
