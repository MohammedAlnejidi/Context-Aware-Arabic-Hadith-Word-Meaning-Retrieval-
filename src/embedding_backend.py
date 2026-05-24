"""Embedding backends for contextual meaning matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class EmbeddingResult:
    vectors: np.ndarray
    backend_name: str


class ArabicEmbedder:
    """Use sentence-transformers when available, otherwise fall back to TF-IDF."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.model_name = model_name
        self.backend_name = "tfidf-fallback"
        self._model = None
        self._load_sentence_transformer()

    def _load_sentence_transformer(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
            self.backend_name = self.model_name
        except Exception:
            self._model = None
            self.backend_name = "tfidf-fallback"

    def encode_pairwise(self, context_text: str, candidate_texts: list[str]) -> EmbeddingResult:
        texts = [context_text, *candidate_texts]

        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return EmbeddingResult(vectors=np.asarray(vectors), backend_name=self.backend_name)

        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
        vectors = vectorizer.fit_transform(texts).toarray()
        return EmbeddingResult(vectors=vectors, backend_name=self.backend_name)
