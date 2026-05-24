"""CLI prototype for Arabic hadith contextual meaning selection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from data_loader import load_lexical_inventory
from retriever import HadithMeaningRetriever


def configure_utf8_output() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def build_retriever() -> HadithMeaningRetriever:
    base_dir = Path(__file__).resolve().parent.parent
    inventory_path = base_dir / "data" / "lexical_inventory.json"
    if not inventory_path.exists():
        inventory_path = base_dir / "data" / "word_meanings.json"
    return HadithMeaningRetriever(load_lexical_inventory(inventory_path))


def print_analysis(hadith_text: str, target_word: str) -> None:
    retriever = build_retriever()
    result = retriever.analyze(hadith_text=hadith_text, target_word=target_word)

    print(f"Hadith: {result.original_hadith}")
    print(f"Selected word: {result.selected_word}")
    print(f"Tokens: {', '.join(result.tokens)}")
    print(f"Embedding backend: {result.embedding_backend}")
    print(f"Morphology backend: {result.morphology_backend}")
    print(f"Lexical backends: {', '.join(result.lexical_backends)}")
    print("Candidate meanings:")
    for candidate in result.candidate_meanings:
        domain = f" | domain={candidate.domain}" if candidate.domain else ""
        print(
            f"  - {candidate.meaning} [lemma={candidate.lemma} | {candidate.source}{domain}]"
            f": similarity={candidate.similarity_score:.4f}, final={candidate.final_score:.4f}"
        )
    print(f"Best meaning: {result.best_meaning}")
    print(f"Explanation: {result.explanation}")


def interactive_mode() -> None:
    print("Arabic Hadith Meaning System")
    print("Enter a hadith text and a target word, or type exit to quit.\n")

    while True:
        hadith_text = input("Hadith text: ").strip()
        if hadith_text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        target_word = input("Target word: ").strip()
        if target_word.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        try:
            print_analysis(hadith_text=hadith_text, target_word=target_word)
        except ValueError as error:
            print(f"Error: {error}")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arabic Hadith Meaning System")
    parser.add_argument("--hadith", type=str, help="Arabic hadith text")
    parser.add_argument("--word", type=str, help="Target word to disambiguate")
    return parser.parse_args()


def main() -> None:
    configure_utf8_output()
    args = parse_args()
    if args.hadith and args.word:
        print_analysis(hadith_text=args.hadith, target_word=args.word)
        return
    interactive_mode()


if __name__ == "__main__":
    main()
