import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarity(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(query: str, chunks: list[str], top_k: int = 2) -> list[tuple[float, str]]:
    q_vec = Counter(tokenize(query))
    scored = [(cosine_similarity(q_vec, Counter(tokenize(c))), c) for c in chunks]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    docs = [
        "Redis stores data in memory for sub-millisecond read and write latency.",
        "Kubernetes readiness probes control when a pod receives Service traffic.",
        "B-tree indexes speed up range queries in PostgreSQL tables.",
    ]
    for score, text in retrieve("How does Redis achieve low latency?", docs):
        print(f"{score:.3f} | {text}")
