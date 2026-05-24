"""Optional Arabic lexical-resource integrations for morphology and WordNet lookup."""

from __future__ import annotations

from dataclasses import dataclass

from arabic_nlp import normalize_token


@dataclass
class MorphologyAnalysis:
    backend_name: str
    expanded_forms: list[str]
    lemmas: list[str]


class ArabicMorphologyHelper:
    """Expand Arabic word forms using CAMeL Tools when available, else use light heuristics."""

    def __init__(self) -> None:
        self.backend_name = "light-normalizer"
        self._analyzer = None
        self._load_camel_tools()

    def analyze_word(self, word: str) -> MorphologyAnalysis:
        normalized_word = normalize_token(word)
        expanded_forms: list[str] = []

        for form in [normalized_word, *self._strip_prefixes(normalized_word), self._light_stem(normalized_word)]:
            if form and form not in expanded_forms:
                expanded_forms.append(form)

        lemmas: list[str] = []
        for lemma in self._camel_lemmas(normalized_word):
            if lemma and lemma not in lemmas:
                lemmas.append(lemma)
            if lemma and lemma not in expanded_forms:
                expanded_forms.append(lemma)

        return MorphologyAnalysis(
            backend_name=self.backend_name,
            expanded_forms=expanded_forms,
            lemmas=lemmas,
        )

    def _load_camel_tools(self) -> None:
        try:
            from camel_tools.morphology.analyzer import Analyzer
            from camel_tools.morphology.database import MorphologyDB

            db = MorphologyDB.builtin_db("calima-msa-r13")
            self._analyzer = Analyzer(db)
            self.backend_name = "camel-tools"
        except Exception:
            self._analyzer = None
            self.backend_name = "light-normalizer"

    def _camel_lemmas(self, word: str) -> list[str]:
        if self._analyzer is None or not word:
            return []

        lemmas: list[str] = []
        try:
            analyses = self._analyzer.analyze(word)
        except Exception:
            return []

        for analysis in analyses:
            raw_lemma = str(analysis.get("lex") or analysis.get("stem") or "").strip()
            if not raw_lemma:
                continue
            normalized_lemma = normalize_token(raw_lemma.split("_", 1)[0])
            if normalized_lemma and normalized_lemma not in lemmas:
                lemmas.append(normalized_lemma)
        return lemmas

    def _strip_prefixes(self, token: str) -> list[str]:
        forms = {token}
        prefixes = ("و", "ف", "ب", "ك", "ل", "ال", "وال", "فال", "بال", "كال", "لل")

        changed = True
        while changed:
            changed = False
            current_forms = list(forms)
            for form in current_forms:
                for prefix in prefixes:
                    if form.startswith(prefix) and len(form) > len(prefix) + 1:
                        stripped = form[len(prefix):]
                        if stripped not in forms:
                            forms.add(stripped)
                            changed = True
        return sorted(forms)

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


class ArabicWordNetProvider:
    """Retrieve candidate glosses from Arabic WordNet through the wn package when available."""

    def __init__(self) -> None:
        self.backend_name = "unavailable"
        self.lexicon_id = ""
        self._wordnet = None
        self._load_wordnet()

    def get_candidate_meanings(self, forms: list[str], limit: int = 12) -> list[str]:
        if self._wordnet is None:
            return []

        meanings: list[str] = []
        seen: set[str] = set()

        for form in forms:
            try:
                synsets = self._wordnet.synsets(form)
            except Exception:
                continue

            for synset in synsets:
                for candidate in self._synset_candidates(synset, form):
                    cleaned = normalize_token(candidate)
                    if not cleaned or cleaned in seen:
                        continue
                    seen.add(cleaned)
                    meanings.append(cleaned)
                    if len(meanings) >= limit:
                        return meanings
        return meanings

    def _load_wordnet(self) -> None:
        try:
            import wn
        except Exception:
            self.backend_name = "wn-package-missing"
            return

        for lexicon_id in ("omw-arb:2.0", "omw-arb:1.4"):
            try:
                self._wordnet = wn.Wordnet(lexicon=lexicon_id, lang="arb")
                self.lexicon_id = lexicon_id
                self.backend_name = f"wordnet:{lexicon_id}"
                return
            except Exception:
                continue

        self.backend_name = "wordnet-data-missing"

    def _synset_candidates(self, synset, original_form: str) -> list[str]:
        candidates: list[str] = []

        try:
            definitions = [definition for definition in synset.definitions() if definition]
        except Exception:
            definitions = []

        for definition in definitions:
            candidates.append(definition)

        if candidates:
            return candidates

        try:
            lemmas = list(synset.lemmas())
        except Exception:
            lemmas = []

        normalized_original = normalize_token(original_form)
        normalized_lemmas = []
        for lemma in lemmas:
            normalized_lemma = normalize_token(lemma)
            if normalized_lemma and normalized_lemma != normalized_original and normalized_lemma not in normalized_lemmas:
                normalized_lemmas.append(normalized_lemma)

        if normalized_lemmas:
            return ["مرادفات قريبة " + " ".join(normalized_lemmas[:5])]

        return []
