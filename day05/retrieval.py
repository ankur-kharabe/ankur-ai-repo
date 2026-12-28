"""Day 5: retrieval, the R in RAG. Three ways to find the right passage for a question.

  bm25    keyword search (the classic search-engine score). Wins on exact codes: SOP-BG-07, VNO, PIR.
  vector  semantic search with embeddings + cosine similarity. Wins on paraphrases: "food" vs "meals".
  hybrid  both, fused with Reciprocal Rank Fusion (RRF). Usually the safest default.

Data-engineering view: handbook.md is bronze, passages are silver (one row per passage, with an id),
the BM25 statistics and the vectors are the gold index you query. Building the index is a batch job;
answering a question is a cheap lookup.

Embedding providers (EMBED_PROVIDER, or --mock on the command line):
  fastembed  real open-weight embedding model on CPU, no API key (default: BAAI/bge-small-en-v1.5,
             about 70 MB, downloaded once). Other model: EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
  hash       NO model: words and letter triples hashed into a vector. Only for tests and offline
             practice. It cannot understand meaning, so its "vector" scores say nothing about real
             semantic search (the same lesson as the Day 3 mock v4 score).
"""
import hashlib
import json
import math
import os
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HANDBOOK = HERE / "handbook.md"
QUESTIONS = HERE / "questions.jsonl"
CACHE = HERE / ".cache"

if "--mock" in sys.argv:
    os.environ["EMBED_PROVIDER"] = "hash"

STOP = set("""a an the and or of to in on at for by with from is are was were be been it its this that
these those as if then than so do does did i me my we our you your they them their he she his her
what which who how when where can could will would should may might must not no any all
am but have has had get got""".split())


# ---- 1. Bronze -> silver: split the handbook into passages ---------------------------------------
def load_passages(path=HANDBOOK):
    """One passage per '## ID · Title' heading. Returns a list of dicts: id, title, text."""
    passages, current = [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\w+) · (.+)$", line)
        if m:
            current = {"id": m.group(1), "title": m.group(2).strip(), "text": ""}
            passages.append(current)
        elif current is not None and line.strip():
            current["text"] += (" " if current["text"] else "") + line.strip()
    return passages


def load_questions(path=QUESTIONS):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize(text):
    """Lowercase words; keeps codes like 'sop-bg-07' as ONE token; drops stop words."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOP]


# ---- 2. Keyword search: BM25 -----------------------------------------------------------------------
class BM25:
    """score(q, d) = sum over query words w of  idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

    idf: rare words count more ("sop-bg-07" in 1 passage beats "passenger" in 15).
    tf with k1: the 2nd and 3rd mention of a word add less than the 1st (saturation).
    b: long passages are penalised a little, so they don't win just by containing more words.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.avg_len = sum(map(len, self.docs)) / self.n if self.n else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(w for d in self.docs for w in set(d))
        self.idf = {w: math.log((self.n - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}

    def scores(self, query):
        out = []
        for tf, doc in zip(self.tf, self.docs):
            s = 0.0
            for w in tokenize(query):
                if w not in tf:
                    continue
                f = tf[w]
                s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len))
            out.append(s)
        return out


# ---- 3. Semantic search: embeddings + cosine -----------------------------------------------------
def cosine(a, b):
    """1.0 = same direction (same meaning), 0 = unrelated. On normalised vectors it is just a dot product."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


class HashEmbedder:
    """Mock embedder: hashes words and letter triples into DIM numbers. Deterministic, no download.
    It only sees spelling, never meaning: 'food' and 'meals' share nothing here."""

    name = "hash-mock"
    DIM = 512

    def _vec(self, text):
        v = np.zeros(self.DIM)
        for w in tokenize(text):
            v[zlib.crc32(w.encode()) % self.DIM] += 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                v[zlib.crc32(padded[i:i + 3].encode()) % self.DIM] += 0.3
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.DIM))

    def embed_query(self, text):
        return self._vec(text)


class FastEmbedder:
    """Real embeddings with fastembed (ONNX, CPU only). The first run downloads the model once."""

    def __init__(self, model=None):
        from fastembed import TextEmbedding  # pip install fastembed

        self.name = model or os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self.model = TextEmbedding(self.name)

    def embed_passages(self, texts):
        return np.vstack([np.asarray(v, dtype=float) for v in self.model.passage_embed(list(texts))])

    def embed_query(self, text):
        # Questions go through query_embed, passages through passage_embed: models that treat the two
        # differently (some want a prefix on queries) get the right treatment from fastembed.
        return np.asarray(next(iter(self.model.query_embed(text))), dtype=float)


def get_embedder():
    provider = os.getenv("EMBED_PROVIDER", "fastembed").strip().lower()
    return HashEmbedder() if provider == "hash" else FastEmbedder()


def cached_passage_vectors(embedder, texts):
    """Building the index is the slow batch step: cache it, keyed on model + exact passage text.
    Change one passage and the key changes, so stale vectors are never used (like a Delta checkpoint)."""
    key = hashlib.sha256((embedder.name + "\n" + "\n".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    vecs = embedder.embed_passages(texts)
    try:
        CACHE.mkdir(exist_ok=True)
        np.save(path, vecs)
    except OSError:
        pass
    return vecs


# ---- 4. Fusion: Reciprocal Rank Fusion -------------------------------------------------------------
def rank(scores, ids):
    """ids sorted best first (ties keep handbook order)."""
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    return [ids[i] for i in order]


def rrf(rankings, k=60):
    """Each list votes 1 / (k + position). Uses ranks, not raw scores, so BM25 scores (0 to 20)
    and cosine scores (0 to 1) never have to be put on the same scale."""
    fused = Counter()
    for ranking in rankings:
        for pos, doc_id in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + pos)
    return [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]


class Searcher:
    """Build once (the batch step), then search many times."""

    def __init__(self, passages=None, embedder=None, rrf_k=60):
        self.passages = passages or load_passages()
        self.ids = [p["id"] for p in self.passages]
        texts = [p["title"] + ". " + p["text"] for p in self.passages]
        self.bm25 = BM25(texts)
        self.embedder = embedder or get_embedder()
        self.vectors = cached_passage_vectors(self.embedder, texts)
        self.rrf_k = rrf_k

    def bm25_ranking(self, query):
        """Only passages that contain at least one query word. A score of 0 is 'no match', not
        'rank 12': letting zero-score passages into the fusion would give them free RRF votes."""
        scores = self.bm25.scores(query)
        return [d for d in rank(scores, self.ids) if scores[self.ids.index(d)] > 0]

    def vector_scores(self, query):
        q = self.embedder.embed_query(query)
        return [cosine(q, v) for v in self.vectors]

    def vector_ranking(self, query):
        return rank(self.vector_scores(query), self.ids)

    def search(self, query, mode="hybrid", k=3):
        if mode == "bm25":
            ranking = self.bm25_ranking(query)
        elif mode == "vector":
            ranking = self.vector_ranking(query)
        elif mode == "hybrid":
            ranking = rrf([self.bm25_ranking(query), self.vector_ranking(query)], k=self.rrf_k)
        else:
            raise ValueError(f"unknown mode: {mode} (use bm25, vector or hybrid)")
        return ranking[:k]


# ---- 5. Measuring retrieval ------------------------------------------------------------------------
def hit_at_k(ranking, relevant, k):
    """1 if ANY relevant passage is in the top k, else 0. Averaged over questions = recall@k (hit rate)."""
    return int(any(d in relevant for d in ranking[:k]))


def reciprocal_rank(ranking, relevant):
    """1 / position of the first relevant passage (1st = 1.0, 2nd = 0.5, 3rd = 0.33), 0 if not found.
    Averaged over questions = MRR: rewards putting the right passage FIRST."""
    for pos, d in enumerate(ranking, start=1):
        if d in relevant:
            return 1.0 / pos
    return 0.0
