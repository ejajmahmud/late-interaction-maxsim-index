"""Pure-Python ColBERT-style late-interaction MaxSim multi-vector indexer."""
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize_code(text: str) -> List[str]:
    """Splits identifiers (camelCase, snake_case) and prose into normalized tokens."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [tok.lower() for tok in TOKEN_RE.findall(expanded) if len(tok) > 1]


def token_vector(token: str, dim: int = 32) -> List[float]:
    """Deterministically maps a token + character n-grams to an L2-normalized vector."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    vec = [0.0] * dim
    grams = [token] + [token[i : i + 3] for i in range(max(0, len(token) - 2))]
    for weight_idx, gram in enumerate(grams):
        digest = hashlib.sha256(gram.encode("utf-8")).digest()
        weight = 2.0 if weight_idx == 0 else 0.7
        for b_idx in range(0, min(len(digest), dim)):
            slot = digest[b_idx] % dim
            sign = 1.0 if (digest[(b_idx + 1) % len(digest)] % 2 == 0) else -1.0
            vec[slot] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class MaxSimHit:
    doc_id: str
    score: float
    text: str
    token_matches: Dict[str, Tuple[str, float]] = field(default_factory=dict)


class MaxSimIndex:
    """In-memory multi-vector late-interaction index using MaxSim scoring."""

    def __init__(self, dim: int = 32):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._docs: Dict[str, str] = {}
        self._doc_tokens: Dict[str, List[str]] = {}
        self._doc_vecs: Dict[str, List[List[float]]] = {}

    def add_document(self, doc_id: str, text: str, custom_vectors: Optional[List[List[float]]] = None) -> None:
        if not doc_id:
            raise ValueError("doc_id must be non-empty")
        tokens = tokenize_code(text)
        if custom_vectors is not None:
            if not custom_vectors or any(len(v) != self.dim for v in custom_vectors):
                raise ValueError(f"custom_vectors must be non-empty with dimension {self.dim}")
            vecs = []
            for v in custom_vectors:
                norm = math.sqrt(sum(x * x for x in v)) or 1.0
                vecs.append([x / norm for x in v])
            if len(tokens) != len(vecs):
                tokens = [f"vec_{i}" for i in range(len(vecs))]
        else:
            vecs = [token_vector(t, self.dim) for t in tokens]
        self._docs[doc_id] = text
        self._doc_tokens[doc_id] = tokens
        self._doc_vecs[doc_id] = vecs

    def score_document(self, query_tokens: List[str], query_vecs: List[List[float]], doc_id: str) -> MaxSimHit:
        d_vecs = self._doc_vecs[doc_id]
        d_tokens = self._doc_tokens[doc_id]
        if not d_vecs or not query_vecs:
            return MaxSimHit(doc_id=doc_id, score=0.0, text=self._docs[doc_id])

        total = 0.0
        matches: Dict[str, Tuple[str, float]] = {}
        for qt, qv in zip(query_tokens, query_vecs):
            best_sim = -1.0
            best_dt = ""
            for dt, dv in zip(d_tokens, d_vecs):
                sim = _dot(qv, dv)
                if sim > best_sim:
                    best_sim = sim
                    best_dt = dt
            total += best_sim
            matches[qt] = (best_dt, round(best_sim, 4))
        normalized_score = total / len(query_vecs)
        return MaxSimHit(doc_id=doc_id, score=round(normalized_score, 6), text=self._docs[doc_id], token_matches=matches)

    def search(self, query: str, top_k: int = 5) -> List[MaxSimHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        q_tokens = tokenize_code(query)
        if not q_tokens:
            return []
        q_vecs = [token_vector(t, self.dim) for t in q_tokens]
        hits = [self.score_document(q_tokens, q_vecs, doc_id) for doc_id in self._docs]
        hits.sort(key=lambda h: (h.score, h.doc_id), reverse=True)
        return hits[:top_k]
