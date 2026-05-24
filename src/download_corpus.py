"""Download pinned large hadith corpora into the local data directory."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusSource:
    key: str
    label: str
    zip_url: str
    archive_root: str
    source_subdir: str
    destination_subdir: str
    notes: str


SOURCES = {
    "hadith-json": CorpusSource(
        key="hadith-json",
        label="AhmedBaset hadith-json v1.2.0",
        zip_url="https://github.com/AhmedBaset/hadith-json/archive/refs/tags/v1.2.0.zip",
        archive_root="hadith-json-1.2.0",
        source_subdir="db/by_book",
        destination_subdir="hadith-json",
        notes="Pinned GitHub tag containing 50,884 hadiths across 17 books.",
    ),
    "lk-hadith-corpus": CorpusSource(
        key="lk-hadith-corpus",
        label="Hadith-Data-Sets master snapshot",
        zip_url="https://github.com/abdelrahmaan/Hadith-Data-Sets/archive/refs/heads/master.zip",
        archive_root="Hadith-Data-Sets-master",
        source_subdir="All Hadith Books",
        destination_subdir="hadith-data-sets",
        notes="GitHub master snapshot containing 62,169 hadiths from nine books with Arabic text variants.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download large hadith corpora")
    parser.add_argument(
        "--source",
        action="append",
        choices=sorted(SOURCES.keys()),
        help="Corpus source to download. Repeat to download multiple corpora.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "corpora"),
        help="Destination directory for downloaded corpora.",
    )
    parser.add_argument("--list-sources", action="store_true", help="List available download sources and exit")
    return parser.parse_args()


def list_sources() -> None:
    for source in SOURCES.values():
        print(f"{source.key}: {source.label}")
        print(f"  {source.notes}")


def download_sources(selected_sources: list[str], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest = json.load(file)
    else:
        manifest = {}

    for source_key in selected_sources:
        source = SOURCES[source_key]
        destination = data_dir / source.destination_subdir
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_zip_path = Path(temp_dir) / f"{source.key}.zip"
            print(f"Downloading {source.label}...")
            urllib.request.urlretrieve(source.zip_url, temp_zip_path)

            with zipfile.ZipFile(temp_zip_path, "r") as archive:
                members = archive.namelist()
                prefix = f"{source.archive_root}/{source.source_subdir}".rstrip("/")
                matching_members = [member for member in members if member.startswith(prefix)]

                for member in matching_members:
                    relative_member = member[len(prefix):].lstrip("/")
                    if not relative_member:
                        continue
                    target_path = destination / relative_member
                    if member.endswith("/"):
                        target_path.mkdir(parents=True, exist_ok=True)
                        continue

                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        manifest[source.key] = {
            "label": source.label,
            "zip_url": source.zip_url,
            "destination": str(destination),
            "notes": source.notes,
        }
        print(f"Saved {source.label} to {destination}")

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    print(f"Wrote manifest to {manifest_path}")


def main() -> None:
    args = parse_args()
    if args.list_sources:
        list_sources()
        return

    selected_sources = args.source or ["hadith-json"]
    download_sources(selected_sources=selected_sources, data_dir=Path(args.data_dir))


if __name__ == "__main__":
    main()
