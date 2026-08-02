# Bemba–English Offline Translation and Conversational AI

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Research software](https://img.shields.io/badge/status-research%20prototype-C98552)](#research-status)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-0D766E)](LICENSE)

A resource-conscious neural machine translation and conversational AI system
for Bemba and English, developed as part of a Master of Information Systems
research project in Zambia.

The project is designed around a practical question: **can useful African
language technology run locally on modest hardware, without sending a user's
text to a cloud service?**

[Try the verified public demonstration](https://lavumweemba.com/#translator)
· [View the researcher's profile](https://lavumweemba.com/)
· [Hugging Face profile](https://huggingface.co/lavumweemba)

## Research contribution

- A curated Bemba–English corpus of approximately **350,000 parallel
  sentences**.
- Parameter-efficient adaptation of multilingual sequence-to-sequence models.
- A local inference application supporting translation and conversation.
- Quantisation experiments intended for constrained computing environments.
- Automatic evaluation complemented by ratings from **50 native Bemba
  speakers**.

| Evaluation signal | Reported result |
| --- | ---: |
| BLEU | 35.9 |
| METEOR | 52.4 |
| Perplexity | 6.76 |
| Native-speaker cultural-fit rating | 4.1 / 5 |

These are thesis-stage results from the project's documented evaluation setup.
They should not be treated as universal performance guarantees or compared
directly with scores produced on different test sets.

## What the application does

- Translates Bemba to English with a fine-tuned mBART model.
- Translates English to Bemba with a locally stored MarianMT model.
- Supports Bemba conversation with a fine-tuned encoder–decoder model.
- Supports English conversation by translating through Bemba locally.
- Provides a lightweight Flask interface and keeps conversation history on the
  device.
- Selects Apple Silicon, CUDA or CPU execution automatically.

## System architecture

```mermaid
flowchart LR
    UI["Local Flask interface"] --> MODE{"Selected task"}
    MODE -->|"Bemba → English"| MBART["Fine-tuned mBART"]
    MODE -->|"English → Bemba"| MARIAN["MarianMT"]
    MODE -->|"Conversation"| CHAT["Bemba dialogue model"]
    MARIAN --> CHAT
    CHAT --> MBART
    MBART --> OUT["Local response"]
    MARIAN --> OUT
```

The application enables `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` before
loading inference libraries. Once model artifacts have been downloaded, normal
application use does not require a network connection.

## Repository map

```text
app.py                         Flask application and local JSON API
translation_model.py           Bidirectional translation pipeline
bemba_chat_model.py            Local conversational-model pipeline
templates/ and static/         Browser interface
Bemba mBART Training.ipynb     Training and evaluation workflow
download_models.py             One-time model download helper
OFFLINE_README.md              End-user offline setup notes
```

Large weights, training datasets and local conversation state are deliberately
excluded from Git. Model artifacts are maintained separately on Hugging Face.

## Installation

Python 3.9 or later is recommended.

```bash
git clone https://github.com/lavu1/BembaTranslationOffline.git
cd BembaTranslationOffline

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The author's fine-tuned checkpoints are currently access-controlled while
their documentation and release terms are finalised. Researchers can request
access through the contact details on the
[academic portfolio](https://lavumweemba.com/#contact). After access is
granted, authenticate once and download the required artifacts:

```bash
.venv/bin/hf auth login
.venv/bin/python download_models.py
```

## Run locally

On macOS, double-click `Start Bemba Assistant.command`, or run:

```bash
.venv/bin/python app.py
```

Then open <http://127.0.0.1:5000>.

Command-line translation is also available:

```bash
.venv/bin/python translation_model.py --interactive
```

## Privacy and responsible use

- Inference and saved conversation state remain local after model setup.
- User messages are limited in length by the local API.
- The interface is a research prototype, not a certified interpreter for
  medical, legal, emergency or other high-stakes communication.
- Bemba contains regional and contextual variation; native-speaker review
  remains essential.
- Generated dialogue may be incorrect or inappropriate and should be evaluated
  accordingly.

## Reproducibility notes

The notebook records the training workflow and corpus split used during the
research. Notebook outputs have been removed from the public repository to
avoid publishing transient runtime logs, machine paths or authentication
prompts. Dataset documentation and a formal model card will accompany any
wider release of the research artifacts.

## Research status

This repository is a working research-software release. It supports inspection
of the architecture and training workflow, but the fine-tuned checkpoints and
underlying dataset are governed separately from the MIT-licensed application
source.

## Citation

If this software contributes to academic work, cite the repository using the
metadata in [`CITATION.cff`](CITATION.cff). Please contact the author before
redistributing model artifacts or datasets.

## Author

**Lavu Mweemba** — Zambian low-resource NLP researcher and systems engineer<br>
[Academic portfolio](https://lavumweemba.com/) ·
[Google Scholar](https://scholar.google.com/citations?user=XB-8kQ8AAAAJ&hl=en) ·
[Hugging Face](https://huggingface.co/lavumweemba)

## Licence

Application source code is released under the [MIT License](LICENSE). Model
weights, datasets and third-party checkpoints are not covered by this licence.
