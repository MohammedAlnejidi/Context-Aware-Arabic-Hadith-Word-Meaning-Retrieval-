"""Contextual word meaning selection for Arabic hadith text."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from arabic_nlp import clean_for_display, normalize_arabic, normalize_token, tokenize_arabic
from data_loader import LexicalInventory, LexicalSense
from embedding_backend import ArabicEmbedder
from lexical_resources import ArabicMorphologyHelper, ArabicWordNetProvider


@dataclass
class MeaningScore:
    lemma: str
    meaning: str
    similarity_score: float
    final_score: float
    source: str
    domain: str = ""
    examples: list[str] | None = None


@dataclass
class MeaningSelectionResult:
    original_hadith: str
    cleaned_hadith: str
    tokens: list[str]
    selected_word: str
    normalized_selected_word: str
    candidate_meanings: list[MeaningScore]
    best_meaning: str
    explanation: str
    embedding_backend: str
    morphology_backend: str
    lexical_backends: list[str]


class HadithMeaningRetriever:
    """Select the most contextually suitable meaning for a target word inside a hadith."""

    def __init__(self, lexical_inventory: LexicalInventory, embedder: ArabicEmbedder | None = None) -> None:
        self.lexical_inventory = lexical_inventory
        self.curated_lemmas = {
            lemma
            for lemma, senses in lexical_inventory.senses_by_lemma.items()
            if any(sense.source == "curated-hadith" for sense in senses)
        }
        self.embedder = embedder or ArabicEmbedder()
        self.morphology_helper = ArabicMorphologyHelper()
        self.wordnet_provider = ArabicWordNetProvider()

    def get_available_meanings(self, word: str) -> list[LexicalSense]:
        local_senses = self.lexical_inventory.lookup(self._candidate_lookup_keys(word))
        combined_senses = list(local_senses)
        seen = {(sense.lemma, sense.meaning, sense.source) for sense in combined_senses}

        morphology = self.morphology_helper.analyze_word(word)
        for meaning in self.wordnet_provider.get_candidate_meanings(morphology.expanded_forms):
            normalized_meaning = normalize_token(meaning)
            lemma = normalize_token(word)
            key = (lemma, normalized_meaning, self.wordnet_provider.backend_name)
            if not normalized_meaning or key in seen:
                continue
            seen.add(key)
            combined_senses.append(
                LexicalSense(
                    lemma=lemma,
                    meaning=normalized_meaning,
                    source=self.wordnet_provider.backend_name,
                    priority=25,
                    domain="شبكة دلالية",
                    examples=[],
                    surface_forms=morphology.expanded_forms,
                )
            )

        return combined_senses

    def analyze(self, hadith_text: str, target_word: str) -> MeaningSelectionResult:
        original_hadith = clean_for_display(hadith_text)
        cleaned_hadith = normalize_arabic(hadith_text)
        tokens = tokenize_arabic(hadith_text)
        normalized_target_word = normalize_token(target_word)

        if not cleaned_hadith:
            raise ValueError("Hadith text is empty after preprocessing.")
        if not normalized_target_word:
            raise ValueError("Target word is empty after preprocessing.")
        if not any(self._token_matches_target(token, normalized_target_word) for token in tokens):
            raise ValueError("The selected word was not found in the hadith after normalization.")

        candidate_senses = self.get_available_meanings(target_word)
        if not candidate_senses:
            raise ValueError(self._build_missing_meanings_message(target_word))

        context_text = self._build_context_text(tokens, normalized_target_word)
        candidate_texts = [self._sense_to_embedding_text(sense) for sense in candidate_senses]

        embedding_result = self.embedder.encode_pairwise(context_text, candidate_texts)
        context_vector = embedding_result.vectors[0:1]
        meaning_vectors = embedding_result.vectors[1:]

        raw_similarity_scores = cosine_similarity(context_vector, meaning_vectors).ravel()
        similarity_scores = raw_similarity_scores.copy()
        if embedding_result.backend_name == "tfidf-fallback":
            similarity_scores = self._apply_fallback_bias(
                normalized_target_word=normalized_target_word,
                candidate_meanings=[sense.meaning for sense in candidate_senses],
                similarity_scores=similarity_scores,
            )
        similarity_scores = self._apply_inventory_priors(candidate_senses, similarity_scores)

        scored_candidates = [
            MeaningScore(
                lemma=sense.lemma,
                meaning=sense.meaning,
                similarity_score=float(raw_score),
                final_score=float(score),
                source=sense.source,
                domain=sense.domain,
                examples=sense.examples,
            )
            for sense, raw_score, score in zip(
                candidate_senses,
                raw_similarity_scores,
                similarity_scores,
                strict=False,
            )
        ]
        scored_candidates.sort(key=lambda item: item.final_score, reverse=True)

        best_meaning = scored_candidates[0].meaning
        explanation = self._build_explanation(target_word=target_word, best_meaning=best_meaning)

        lexical_backends = list(self.lexical_inventory.sources or ["curated-hadith"])
        if self.wordnet_provider.backend_name not in lexical_backends and self.wordnet_provider.backend_name != "unavailable":
            lexical_backends.append(self.wordnet_provider.backend_name)

        return MeaningSelectionResult(
            original_hadith=original_hadith,
            cleaned_hadith=cleaned_hadith,
            tokens=tokens,
            selected_word=target_word,
            normalized_selected_word=normalized_target_word,
            candidate_meanings=scored_candidates,
            best_meaning=best_meaning,
            explanation=explanation,
            embedding_backend=embedding_result.backend_name,
            morphology_backend=self.morphology_helper.backend_name,
            lexical_backends=lexical_backends,
        )

    def _build_context_text(self, tokens: list[str], normalized_target_word: str) -> str:
        context_without_target = " ".join(
            token for token in tokens if not self._token_matches_target(token, normalized_target_word)
        )
        context_with_target = " ".join(tokens)
        return (
            f"الكلمة {normalized_target_word} في السياق {context_with_target} "
            f"والمعنى المحتمل يعتمد على {context_without_target}"
        )

    def _build_explanation(self, target_word: str, best_meaning: str) -> str:
        return f"في هذا الحديث، أقرب معنى للكلمة '{target_word}' هو '{best_meaning}' بناء على سياق الجملة."

    def _build_missing_meanings_message(self, target_word: str) -> str:
        suggestions = self._suggest_dictionary_words(target_word)
        if suggestions:
            suggestion_text = "، ".join(suggestions)
            return (
                f"لا توجد معانٍ مسجلة للكلمة '{target_word}' في القاموس المحلي أو Arabic WordNet المتاح حاليا. "
                f"جرّب إحدى الكلمات القريبة التالية: {suggestion_text}"
            )
        return f"لا توجد معانٍ مسجلة للكلمة '{target_word}' في القاموس المحلي أو Arabic WordNet المتاح حاليا."

    def _suggest_dictionary_words(self, target_word: str, limit: int = 5) -> list[str]:
        normalized_target_word = normalize_token(target_word)
        scored_words: list[tuple[float, str]] = []

        for normalized_word in self.lexical_inventory.senses_by_lemma:
            score = self._lexical_similarity(normalized_target_word, normalized_word)
            scored_words.append((score, normalized_word))

        scored_words.sort(key=lambda item: item[0], reverse=True)
        filtered_words = [word for score, word in scored_words if score > 0.2]
        return filtered_words[:limit]

    def _token_matches_target(self, token: str, normalized_target_word: str) -> bool:
        if token == normalized_target_word:
            return True

        stripped_forms = set(self.morphology_helper.analyze_word(token).expanded_forms)
        return normalized_target_word in stripped_forms

    def _candidate_lookup_keys(self, word: str) -> list[str]:
        morphology = self.morphology_helper.analyze_word(word)
        normalized_word = normalize_token(word)
        lookup_keys = [normalized_word, *morphology.expanded_forms, *morphology.lemmas]

        deduped_keys: list[str] = []
        for key in lookup_keys:
            normalized_key = normalize_token(key)
            if normalized_key and normalized_key not in deduped_keys:
                deduped_keys.append(normalized_key)

        target_stem = self._light_stem(normalized_word)
        for normalized_key in self.curated_lemmas:
            if (
                len(target_stem) >= 3
                and self._light_stem(normalized_key) == target_stem
                and normalized_key not in deduped_keys
            ):
                deduped_keys.append(normalized_key)
        return deduped_keys

    def _sense_to_embedding_text(self, sense: LexicalSense) -> str:
        example_text = " ".join(sense.examples[:2])
        domain_text = f" المجال {sense.domain}" if sense.domain else ""
        return f"{sense.meaning}{domain_text} {example_text}".strip()

    def _apply_fallback_bias(
        self,
        normalized_target_word: str,
        candidate_meanings: list[str],
        similarity_scores,
    ):
        lexical_scores = []
        for meaning in candidate_meanings:
            meaning_tokens = meaning.split()
            comparison_units = meaning_tokens if meaning_tokens else [meaning]
            token_scores = [self._lexical_similarity(normalized_target_word, token) for token in comparison_units]
            lexical_scores.append(max(token_scores, default=0.0))

        lexical_scores = np.asarray(lexical_scores, dtype=float)
        return (0.35 * similarity_scores) + (0.65 * lexical_scores)

    def _apply_inventory_priors(self, candidate_senses: list[LexicalSense], similarity_scores):
        adjusted_scores = np.asarray(similarity_scores, dtype=float).copy()
        for index, sense in enumerate(candidate_senses):
            source_bias = {
                "curated-hadith": 0.24,
                "modern-arabic-lexicon": 0.08,
            }.get(sense.source, 0.0)
            priority_bias = max(0.0, 0.12 - (0.01 * max(sense.priority - 1, 0)))
            example_bias = 0.06 if sense.examples else 0.0
            adjusted_scores[index] += source_bias + priority_bias + example_bias
        return adjusted_scores

    def _lexical_similarity(self, source_word: str, target_word: str) -> float:
        if self._light_stem(source_word) == self._light_stem(target_word):
            return 1.0

        lexical_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        lexical_vectors = lexical_vectorizer.fit_transform([source_word, target_word]).toarray()
        return float(cosine_similarity(lexical_vectors[0:1], lexical_vectors[1:2]).ravel()[0])

    def _light_stem(self, word: str) -> str:
        stem = word
        removable_prefixes = ("ال", "وال", "فال", "بال", "كال", "لل", "و", "ف", "ب", "ك", "ل")
        removable_suffixes = ("يات", "ات", "ون", "ين", "ان", "ه", "ها", "هم", "نا", "ي", "ة")

        changed = True
        while changed:
            changed = False
            for prefix in removable_prefixes:
                if stem.startswith(prefix) and len(stem) > len(prefix) + 1:
                    stem = stem[len(prefix):]
                    changed = True
                    break

        for suffix in removable_suffixes:
            if stem.endswith(suffix) and len(stem) > len(suffix) + 1:
                stem = stem[: -len(suffix)]
                break

        return stem
