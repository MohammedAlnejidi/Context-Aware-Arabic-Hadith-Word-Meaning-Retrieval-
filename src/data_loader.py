"""Data loading helpers for the hadith meaning project."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from arabic_nlp import normalize_token


@dataclass(slots=True)
class LexicalSense:
    lemma: str
    meaning: str
    source: str
    priority: int = 3
    domain: str = ""
    examples: list[str] = field(default_factory=list)
    surface_forms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["examples"] = [example for example in self.examples if example]
        payload["surface_forms"] = [form for form in self.surface_forms if form]
        return payload


@dataclass(slots=True)
class LexicalInventory:
    senses_by_lemma: dict[str, list[LexicalSense]]
    surface_to_lemmas: dict[str, list[str]]
    sources: list[str]
    metadata: dict[str, object] = field(default_factory=dict)

    def lookup(self, normalized_forms: list[str]) -> list[LexicalSense]:
        matched: list[LexicalSense] = []
        seen: set[tuple[str, str, str]] = set()

        for form in normalized_forms:
            if not form:
                continue

            candidate_lemmas = [form, *self.surface_to_lemmas.get(form, [])]
            for lemma in candidate_lemmas:
                for sense in self.senses_by_lemma.get(lemma, []):
                    key = (sense.lemma, sense.meaning, sense.source)
                    if key in seen:
                        continue
                    seen.add(key)
                    matched.append(sense)
        return matched


def load_lexical_inventory(json_path: str | Path) -> LexicalInventory:
    with open(json_path, "r", encoding="utf-8") as file:
        raw_payload = json.load(file)

    if not isinstance(raw_payload, dict):
        raise ValueError("Lexical inventory must be a JSON object.")

    if "entries" not in raw_payload:
        raw_payload = _upgrade_legacy_dictionary(raw_payload)

    entries = raw_payload.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("Lexical inventory must contain an 'entries' object.")

    senses_by_lemma: dict[str, list[LexicalSense]] = {}
    surface_to_lemmas: dict[str, list[str]] = {}

    for raw_lemma, raw_senses in entries.items():
        lemma = normalize_token(raw_lemma)
        if not lemma:
            continue
        if not isinstance(raw_senses, list):
            raise ValueError(f"Entry '{raw_lemma}' must contain a list of senses.")

        parsed_senses: list[LexicalSense] = []
        for index, raw_sense in enumerate(raw_senses, start=1):
            parsed_sense = _parse_sense(raw_sense=raw_sense, fallback_lemma=lemma, fallback_priority=index)
            if parsed_sense is None:
                continue
            parsed_senses.append(parsed_sense)

            for form in [parsed_sense.lemma, *parsed_sense.surface_forms]:
                normalized_form = normalize_token(form)
                if not normalized_form:
                    continue
                linked_lemmas = surface_to_lemmas.setdefault(normalized_form, [])
                if parsed_sense.lemma not in linked_lemmas:
                    linked_lemmas.append(parsed_sense.lemma)

        if parsed_senses:
            senses_by_lemma[lemma] = parsed_senses

    sources = raw_payload.get("sources", [])
    if not isinstance(sources, list):
        sources = []

    metadata = raw_payload.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    return LexicalInventory(
        senses_by_lemma=senses_by_lemma,
        surface_to_lemmas=surface_to_lemmas,
        sources=[str(source) for source in sources],
        metadata=metadata,
    )


def serialize_inventory(
    senses_by_lemma: dict[str, list[LexicalSense]],
    *,
    metadata: dict[str, object] | None = None,
    sources: list[str] | None = None,
) -> dict[str, object]:
    ordered_entries: dict[str, list[dict[str, object]]] = {}
    for lemma in sorted(senses_by_lemma):
        ordered_entries[lemma] = [sense.to_dict() for sense in senses_by_lemma[lemma]]

    return {
        "metadata": metadata or {},
        "sources": sources or [],
        "entries": ordered_entries,
    }


def _parse_sense(raw_sense: object, fallback_lemma: str, fallback_priority: int) -> LexicalSense | None:
    if isinstance(raw_sense, str):
        meaning = normalize_token(raw_sense)
        if not meaning:
            return None
        return LexicalSense(
            lemma=fallback_lemma,
            meaning=meaning,
            source="curated-hadith",
            priority=fallback_priority,
            surface_forms=[fallback_lemma],
        )

    if not isinstance(raw_sense, dict):
        raise ValueError(f"Sense for '{fallback_lemma}' must be a string or object.")

    meaning = normalize_token(str(raw_sense.get("meaning", "")))
    if not meaning:
        return None

    lemma = normalize_token(str(raw_sense.get("lemma", fallback_lemma))) or fallback_lemma
    examples = [
        str(example).strip()
        for example in raw_sense.get("examples", [])
        if isinstance(example, str) and str(example).strip()
    ]
    surface_forms = [
        str(form).strip()
        for form in raw_sense.get("surface_forms", [])
        if isinstance(form, str) and str(form).strip()
    ]
    if lemma not in surface_forms:
        surface_forms.insert(0, lemma)

    return LexicalSense(
        lemma=lemma,
        meaning=meaning,
        source=str(raw_sense.get("source", "curated-hadith")),
        priority=int(raw_sense.get("priority", fallback_priority)),
        domain=str(raw_sense.get("domain", "")).strip(),
        examples=examples,
        surface_forms=surface_forms,
    )


def _upgrade_legacy_dictionary(legacy_payload: dict[str, object]) -> dict[str, object]:
    upgraded_entries: dict[str, list[dict[str, object]]] = {}

    for raw_word, raw_meanings in legacy_payload.items():
        if not isinstance(raw_word, str):
            raise ValueError("Dictionary keys must be strings.")
        if not isinstance(raw_meanings, list) or not all(isinstance(item, str) for item in raw_meanings):
            raise ValueError(f"Meanings for '{raw_word}' must be a list of strings.")

        lemma = normalize_token(raw_word)
        if not lemma:
            continue

        upgraded_entries[lemma] = [
            {
                "lemma": lemma,
                "meaning": normalize_token(meaning),
                "source": "curated-hadith",
                "priority": index + 1,
                "domain": "حديث",
                "examples": [],
                "surface_forms": [raw_word, lemma],
            }
            for index, meaning in enumerate(raw_meanings)
            if normalize_token(meaning)
        ]

    return {
        "metadata": {"schema_version": 2, "upgraded_from_legacy": True},
        "sources": ["curated-hadith"],
        "entries": upgraded_entries,
    }
