"""Load large hadith corpora from local dataset directories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from arabic_nlp import clean_for_display


@dataclass
class HadithRecord:
    dataset: str
    book: str
    hadith_id: str
    arabic_text: str
    english_text: str = ""
    grade: str = ""


def load_local_corpus_records(base_dir: str | Path) -> list[HadithRecord]:
    base_path = Path(base_dir)
    records: list[HadithRecord] = []

    records.extend(_load_hadith_json_records(base_path / "hadith-json"))
    records.extend(_load_hadith_data_sets_records(base_path / "hadith-data-sets"))
    return records


def summarize_corpus(records: list[HadithRecord]) -> dict[str, object]:
    per_dataset: dict[str, int] = {}
    per_book: dict[str, int] = {}

    for record in records:
        per_dataset[record.dataset] = per_dataset.get(record.dataset, 0) + 1
        book_key = f"{record.dataset} :: {record.book}"
        per_book[book_key] = per_book.get(book_key, 0) + 1

    return {
        "total_records": len(records),
        "datasets": dict(sorted(per_dataset.items())),
        "books": dict(sorted(per_book.items())),
    }


def _load_hadith_json_records(dataset_dir: Path) -> list[HadithRecord]:
    if not dataset_dir.exists():
        return []

    records: list[HadithRecord] = []
    for json_file in sorted(dataset_dir.rglob("*.json")):
        if json_file.name == "manifest.json":
            continue

        with open(json_file, "r", encoding="utf-8") as file:
            payload = json.load(file)

        if isinstance(payload, dict):
            payload = payload.get("hadiths", [])

        if not isinstance(payload, list):
            continue

        book_name = json_file.stem
        for item in payload:
            arabic_text = clean_for_display(str(item.get("arabic", "")).strip())
            if not arabic_text:
                continue

            english = item.get("english", {})
            english_text = ""
            if isinstance(english, dict):
                english_text = clean_for_display(str(english.get("text", "")).strip())

            records.append(
                HadithRecord(
                    dataset="hadith-json",
                    book=book_name,
                    hadith_id=str(item.get("id", "")),
                    arabic_text=arabic_text,
                    english_text=english_text,
                )
            )
    return records


def _load_hadith_data_sets_records(dataset_dir: Path) -> list[HadithRecord]:
    if not dataset_dir.exists():
        return []

    records: list[HadithRecord] = []
    selected_files = _select_hadith_data_sets_files(dataset_dir)
    for file_path in selected_files:
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        if suffix == ".json":
            records.extend(_load_hadith_data_sets_json(file_path))
        elif suffix == ".csv":
            records.extend(_load_hadith_data_sets_text_dump(file_path))
    return records


def _select_hadith_data_sets_files(dataset_dir: Path) -> list[Path]:
    all_files = sorted(path for path in dataset_dir.rglob("*") if path.is_file())
    existing_names = {path.name for path in all_files}
    selected: list[Path] = []

    for file_path in all_files:
        if "without_tashkel" in file_path.stem.lower():
            selected.append(file_path)
            continue

        without_tashkel_name = f"{file_path.stem} Without_Tashkel{file_path.suffix}"
        if without_tashkel_name in existing_names:
            continue
        selected.append(file_path)

    return selected


def _load_hadith_data_sets_json(file_path: Path) -> list[HadithRecord]:
    with open(file_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        return []

    book_name = file_path.stem
    records: list[HadithRecord] = []
    for index, item in enumerate(payload, start=1):
        arabic_text = clean_for_display(
            str(item.get("without_tashkeel") or item.get("hadith") or item.get("arabic") or "").strip()
        )
        if not arabic_text:
            continue

        records.append(
            HadithRecord(
                dataset="hadith-data-sets",
                book=book_name,
                hadith_id=str(item.get("id", index)),
                arabic_text=arabic_text,
            )
        )
    return records


def _load_hadith_data_sets_text_dump(file_path: Path) -> list[HadithRecord]:
    with open(file_path, "r", encoding="utf-8") as file:
        lines = [clean_for_display(line) for line in file.read().splitlines()]

    lines = [line for line in lines if line]
    if not lines:
        return []

    title_line = lines[0]
    book_name = file_path.stem
    records: list[HadithRecord] = []
    for index, line in enumerate(lines[1:], start=1):
        if line == title_line:
            continue

        records.append(
            HadithRecord(
                dataset="hadith-data-sets",
                book=book_name,
                hadith_id=str(index),
                arabic_text=line,
            )
        )
    return records
