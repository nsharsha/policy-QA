"""BM25, dense (MiniLM) and hybrid (reciprocal rank fusion) retrieval over section chunks."""
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi

EMB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings.npy")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
STOP = set("a an and are as at be by can do does for from how i if in is it may of on or my that the to what when which who will with you your".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class Retriever:
    def __init__(self, chunks, use_dense=True):
        self.chunks = chunks
        # the section title is part of the searchable text
        self.bm25 = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in chunks])
        self.dense = None
        if use_dense:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME)
            if os.path.exists(EMB_PATH) and np.load(EMB_PATH).shape[0] == len(chunks):
                self.dense = np.load(EMB_PATH)
            else:
                self.dense = self.model.encode([c["title"] + ". " + c["text"] for c in chunks],
                                               normalize_embeddings=True, show_progress_bar=False)
                np.save(EMB_PATH, self.dense)

    def _bm25_scores(self, q):
        return self.bm25.get_scores(tokenize(q))

    def _dense_scores(self, q):
        v = self.model.encode([q], normalize_embeddings=True)[0]
        return self.dense @ v

    def search(self, question, k=5, mode="dense"):
        """Return up to k chunks, at most one per section, best first."""
        if mode == "bm25":
            score = self._bm25_scores(question)
        elif mode == "dense":
            score = self._dense_scores(question)
        else:  # reciprocal rank fusion, k0=60
            score = np.zeros(len(self.chunks))
            for s in (self._bm25_scores(question), self._dense_scores(question)):
                for rank, i in enumerate(np.argsort(-s)):
                    score[i] += 1.0 / (60 + rank + 1)
        out, seen = [], set()
        for i in np.argsort(-score):
            c = self.chunks[i]
            if c["section_id"] in seen:
                continue
            seen.add(c["section_id"])
            out.append({**c, "score": float(score[i])})
            if len(out) == k:
                break
        return out
