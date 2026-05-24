# Arabic Hadith Meaning System

This project analyzes a selected word inside a Hadith and ranks its possible meanings based on context.

## Pipeline

1. Input Hadith text
2. Arabic preprocessing
3. Tokenization
4. Target-word selection
5. Candidate-meaning retrieval
6. Context embedding
7. Meaning embedding
8. Cosine-similarity ranking
9. Best-meaning selection with explanation

## Meaning Sources

The system can now combine multiple lexical sources:

- local Arabic meanings dictionary in `data/word_meanings.json`
- Arabic WordNet through the `wn` package when installed
- CAMeL Tools morphology expansion when available

The current environment is configured with:

- Arabic WordNet installed locally through `wn`
- large local hadith corpora loaded under `data/corpora/`
- fallback morphology still active because CAMeL Tools could not be built on this Windows Python 3.13 setup without extra native build tooling

## Project Structure

```text
Hadith Meaning Retrieval System/
  data/
    corpora/
    word_meanings.json
  src/
    app.py
    arabic_nlp.py
    corpus_loader.py
    data_loader.py
    download_corpus.py
    embedding_backend.py
    install_lexical_resources.py
    lexical_resources.py
    retriever.py
    web_app.py
  requirements.txt
  README.md
```

## Install

```powershell
cd "Hadith Meaning Retrieval System"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional lexical-resource setup commands:

```powershell
python src/install_lexical_resources.py
```

That prints:

```powershell
pip install wn
python -m wn download omw-arb:2.0
pip install camel-tools
```

## Large Hadith Datasets

List supported corpus sources:

```powershell
python src/download_corpus.py --list-sources
```

Download the supported corpora:

```powershell
python src/download_corpus.py --source hadith-json --source lk-hadith-corpus
```

The project currently loads over `118,000` local hadith records from the downloaded corpora in this workspace.

## Run The CLI

```powershell
python src/app.py --hadith "إنما الأعمال بالنيات" --word "النيات"
```

## Run The Web App

```powershell
python src/web_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Current Behavior

- The app always uses the local dictionary first.
- It now also tries Arabic WordNet candidate meanings when available.
- It expands lookup forms with a built-in Arabic normalizer.
- If CAMeL Tools becomes available later, the code will automatically use it for stronger morphology-aware lookup.
- If the transformer embedding model is unavailable, the ranking falls back to a local TF-IDF similarity backend.

## Notes

- Arabic WordNet improves coverage, but it still does not cover every Hadith word.
- Some Arabic WordNet entries provide better lexical alternatives than full glosses, so coverage quality varies by word.
- CAMeL Tools integration is coded, but the package itself failed to build in this environment because native dependencies such as C++ build tools and related compiled packages were missing.
