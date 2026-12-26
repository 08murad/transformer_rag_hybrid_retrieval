import re
from pathlib import Path
from threading import RLock
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[\w\u0980-\u09FF]+", re.UNICODE)


def tokenize_bilingual(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


class HybridRetriever:
    def __init__(
        self,
        storage,
        model,
        index_path: Path,
        candidate_k: int = 30,
        rrf_k: int = 60,
    ):
        self.storage = storage
        self.model = model
        self.index_path = Path(index_path)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self._lock = RLock()

        self._chunks: list[dict] = []
        self._faiss_index = None
        self._bm25 = None
        self.rebuild_index()

    def rebuild_index(self):
        with self._lock:
            records = self.storage.fetch_all_chunks()
            self._chunks = []
            if not records:
                self._faiss_index = None
                self._bm25 = None
                if self.index_path.exists():
                    self.index_path.unlink(missing_ok=True)
                return

            matrix = np.vstack([r["embedding"] for r in records]).astype(np.float32)
            dim = matrix.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(matrix)
            faiss.write_index(index, str(self.index_path))

            corpus_tokens = []
            for r in records:
                clean_rec = {k: v for k, v in r.items() if k != "embedding"}
                self._chunks.append(clean_rec)
                corpus_tokens.append(tokenize_bilingual(r["text"]))

            self._faiss_index = index
            self._bm25 = BM25Okapi(corpus_tokens)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        with self._lock:
            if not self._chunks or self._faiss_index is None or self._bm25 is None:
                return []

            total = len(self._chunks)
            k_cand = min(self.candidate_k, total)

            # 1. Dense Semantic Search (LaBSE + FAISS Cosine Similarity)
            q_vec = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)

            sem_scores_raw, sem_indices = self._faiss_index.search(q_vec, k_cand)
            sem_ranks: dict[int, int] = {}
            sem_scores: dict[int, float] = {}
            for rank, (idx, score) in enumerate(
                zip(sem_indices[0], sem_scores_raw[0]), start=1
            ):
                if idx >= 0:
                    sem_ranks[int(idx)] = rank
                    sem_scores[int(idx)] = round(float(score), 4)

            # 2. Sparse Lexical Search (BM25)
            q_tokens = tokenize_bilingual(query)
            bm25_raw = (
                self._bm25.get_scores(q_tokens)
                if q_tokens
                else np.zeros(total, dtype=np.float64)
            )
            bm25_sorted = np.argsort(bm25_raw)[::-1][:k_cand]
            bm25_ranks: dict[int, int] = {}
            bm25_scores: dict[int, float] = {}
            for rank, idx in enumerate(bm25_sorted, start=1):
                sc = float(bm25_raw[idx])
                if sc > 0:
                    bm25_ranks[int(idx)] = rank
                    bm25_scores[int(idx)] = round(sc, 4)

            # 3. Reciprocal Rank Fusion (RRF)
            candidate_ids = set(sem_ranks.keys()) | set(bm25_ranks.keys())
            fused = []
            for idx in candidate_ids:
                rrf = 0.0
                if idx in sem_ranks:
                    rrf += 1.0 / (self.rrf_k + sem_ranks[idx])
                if idx in bm25_ranks:
                    rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])

                item = dict(self._chunks[idx])
                item["hybrid_score"] = round(rrf, 6)
                item["semantic_score"] = sem_scores.get(idx)
                item["bm25_score"] = bm25_scores.get(idx, 0.0)
                fused.append(item)

            fused.sort(key=lambda x: x["hybrid_score"], reverse=True)
            return fused[:top_k]