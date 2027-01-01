#!/usr/bin/env python3
"""Repeatable offline benchmark for HorizonKV's retrieval modes."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from horizonkv import IntelligentRetrievalIndex, RetrievalHit


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("Synthetic benchmark generated an invalid embedding.")
    return np.asarray(vector / norm, dtype=np.float32)


def _rank_metrics(hits: Sequence[RetrievalHit], relevant: set[str], top_k: int) -> tuple[float, float]:
    ranked = [hit.item_id for hit in hits[:top_k]]
    recall = len(set(ranked) & relevant) / max(len(relevant), 1)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item_id in enumerate(ranked, 1) if item_id in relevant)
    ideal_count = min(top_k, len(relevant))
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = 0.0 if ideal_dcg == 0.0 else dcg / ideal_dcg
    return recall, ndcg


def _measure_mode(
    index: IntelligentRetrievalIndex,
    mode: str,
    queries: Sequence[tuple[str, np.ndarray, set[str], np.ndarray]],
    *,
    top_k: int,
    candidate_pool: int,
) -> dict[str, float | int]:
    recall_values: list[float] = []
    ndcg_values: list[float] = []
    latency_values: list[float] = []
    planner_calls = 0
    cpu_started = time.process_time()
    for query_text, query_vector, relevant, target_vector in queries:
        started = time.perf_counter()
        if mode == "vector":
            hits = index.search(
                query_vector,
                top_k=top_k,
                graph_hops=0,
                vector_pool=candidate_pool,
            )
        elif mode == "hybrid":
            hits = index.search(
                query_vector,
                query_text=query_text,
                top_k=top_k,
                graph_hops=0,
                vector_pool=candidate_pool,
            )
        elif mode == "graph":
            hits = index.search(
                query_vector,
                top_k=top_k,
                graph_hops=2,
                max_graph_nodes=max(16, top_k * 4),
                vector_pool=1,
            )
        elif mode in ("agentic_gated", "agentic_forced"):
            def planner(
                query: np.ndarray,
                current_hits: tuple[RetrievalHit, ...],
                remaining: int,
            ) -> np.ndarray:
                return target_vector

            options = (
                {"confidence_threshold": 1.0, "ambiguity_threshold": 1.0}
                if mode == "agentic_forced"
                else {}
            )
            result = index.retrieve(
                query_vector,
                query_text=query_text,
                top_k=top_k,
                planner=planner,
                max_refinements=1,
                graph_hops=0,
                vector_pool=candidate_pool,
                **options,
            )
            hits = result.hits
            if result.trace is not None:
                planner_calls += result.trace.planner_calls
        else:
            raise ValueError(f"Unknown benchmark mode {mode!r}.")
        latency_values.append((time.perf_counter() - started) * 1000.0)
        recall, ndcg = _rank_metrics(hits, relevant, top_k)
        recall_values.append(recall)
        ndcg_values.append(ndcg)
    cpu_seconds = time.process_time() - cpu_started
    latencies = np.asarray(latency_values, dtype=np.float64)
    return {
        "recall_at_k": float(np.mean(recall_values)),
        "ndcg_at_k": float(np.mean(ndcg_values)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "cpu_seconds": float(cpu_seconds),
        "query_count": len(queries),
        "planner_calls": planner_calls,
    }


def run_benchmark(
    *,
    seed: int = 1701,
    topic_count: int = 8,
    documents_per_topic: int = 8,
    query_count: int = 16,
    dimension: int = 32,
    top_k: int = 5,
) -> dict[str, object]:
    values = (topic_count, documents_per_topic, query_count, dimension, top_k)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in values
    ):
        raise ValueError("topic_count, documents_per_topic, query_count, dimension, and top_k must be positive integers.")
    if dimension < topic_count:
        raise ValueError("dimension must be at least topic_count.")
    if documents_per_topic < top_k:
        raise ValueError("documents_per_topic must be at least top_k.")

    rng = np.random.default_rng(seed)
    centers = np.asarray([_unit(row) for row in rng.standard_normal((topic_count, dimension))])
    docs_per_topic = documents_per_topic
    with tempfile.TemporaryDirectory(prefix="hkv-retrieval-bench-") as directory:
        database = Path(directory) / "retrieval.sqlite"
        with IntelligentRetrievalIndex(database, embedding_dim=dimension) as index:
            if not index.fts5_available:
                raise RuntimeError("The retrieval benchmark requires SQLite FTS5.")
            topic_docs: list[list[str]] = []
            relevant_docs: list[set[str]] = []
            for topic, center in enumerate(centers):
                ids = [f"topic-{topic}-doc-{doc}" for doc in range(docs_per_topic)]
                topic_docs.append(ids)
                relevant_count = max(1, docs_per_topic // 2)
                relevant_docs.append(set(ids[:relevant_count]))
                for doc, item_id in enumerate(ids):
                    noise_scale = (
                        (0.0 if doc == 0 else 0.22)
                        if doc < relevant_count
                        else 0.32
                    )
                    noise = rng.standard_normal(dimension).astype(np.float32) * np.float32(noise_scale)
                    text = f"topickeyword{topic} record {doc} evidence for retrieval"
                    metadata = {"links": [ids[doc + 1]]} if doc + 1 < len(ids) else None
                    index.add_document(
                        item_id,
                        text,
                        _unit(center + noise) if doc < relevant_count else _unit(center * 0.55 + noise),
                        metadata=metadata,
                    )

            queries: list[tuple[str, np.ndarray, set[str], np.ndarray]] = []
            for query_num in range(query_count):
                topic = query_num % topic_count
                center = centers[topic]
                noise = rng.standard_normal(dimension).astype(np.float32) * np.float32(0.18)
                queries.append(
                    (
                        f"topickeyword{topic} retrieval evidence",
                        _unit(center + noise),
                        relevant_docs[topic],
                        center,
                    )
                )

            candidate_pool = max(top_k * 4, top_k)
            results = {
                mode: _measure_mode(
                    index,
                    mode,
                    queries,
                    top_k=top_k,
                    candidate_pool=candidate_pool,
                )
                for mode in (
                    "vector",
                    "hybrid",
                    "graph",
                    "agentic_gated",
                    "agentic_forced",
                )
            }
            index_bytes = sum(
                path.stat().st_size
                for path in (database, Path(f"{database}-wal"), Path(f"{database}-shm"))
                if path.exists()
            )
    return {
        "seed": seed,
        "topics": topic_count,
        "documents": topic_count * docs_per_topic,
        "queries": query_count,
        "dimension": dimension,
        "top_k": top_k,
        "index_bytes": index_bytes,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--topics", type=int, default=8)
    parser.add_argument("--documents-per-topic", type=int, default=8)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    result = run_benchmark(
        seed=args.seed,
        topic_count=args.topics,
        documents_per_topic=args.documents_per_topic,
        query_count=args.queries,
        dimension=args.dimension,
        top_k=args.top_k,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
