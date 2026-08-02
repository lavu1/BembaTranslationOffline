# Bemba Translation Offline

An offline Bemba-English translation and conversational assistant developed as
a Master of Information Systems project. After the model files have been
downloaded once, all inference runs locally: prompts and conversation history
are not sent to a cloud service.

## What it does

- Translates Bemba to English with a fine-tuned mBART model.
- Translates English to Bemba with a locally stored MarianMT model.
- Supports Bemba conversation with a fine-tuned mT5 model.
- Supports English conversation by translating through Bemba locally.
- Provides a lightweight Flask web interface and stores history on the device.
- Automatically uses Apple Silicon, CUDA, or CPU when available.

## Architecture

```mermaid
flowchart LR
    UI["Flask web interface"] --> MODE{"Selected mode"}
    MODE -->|"Bemba to English"| MBART["Fine-tuned mBART"]
    MODE -->|"English to Bemba"| MARIAN["MarianMT"]
    MODE -->|"Bemba conversation"| MT5["Fine-tuned mT5"]
    MODE -->|"English conversation"| MARIAN
    MARIAN --> MT5
    MT5 --> MBART
```

## Model storage

The large model weights are intentionally excluded from Git. They are stored
in private Hugging Face repositories while the research project is being
prepared for wider release:

- `lavumweemba/bemba-translation-offline` - Bemba-to-English mBART model
- `lavumweemba/bemba-conversation-mt5` - Bemba conversational mT5 model
- `Helsinki-NLP/opus-mt-en-bem` - English-to-Bemba MarianMT model

This keeps the Git repository small and prevents multi-gigabyte binary files
from being duplicated in its history.

## Installation

Python 3.9 or later is recommended.

```bash
git clone https://github.com/lavu1/BembaTranslationOffline.git
cd BembaTranslationOffline

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The two project model repositories are private. After access has been granted,
authenticate with Hugging Face and download the models:

```bash
.venv/bin/hf auth login
.venv/bin/python download_models.py
```

## Run locally

On macOS, double-click `Start Bemba Assistant.command`, or run:

```bash
.venv/bin/python app.py
```

Open <http://127.0.0.1:5000>. The application sets Transformers and Hugging
Face to offline mode before loading the models.

## Project structure

```text
app.py                         Flask application and local API
translation_model.py           Bemba-English translation pipeline
bemba_chat_model.py            Local conversational model pipeline
templates/ and static/         Browser user interface
Bemba mBART Training.ipynb     Training workflow
download_models.py             One-time model download helper
```

The downloaded model directories (`trained350k/`, `conv/`, and `models/`) and
the original training datasets are excluded from Git.

## Privacy

Runtime inference is local-only. The application sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`, and conversation state is stored locally in
`data/app_state.json`.

## Research status

This repository contains working research software. Model cards, evaluation
results, dataset documentation, and release licensing will be expanded before
any public model release.

