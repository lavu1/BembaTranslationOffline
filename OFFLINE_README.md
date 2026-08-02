# Bemba Translation Assistant - Offline

For installation, model download, architecture, and project details, see
`README.md`.

This copy runs entirely on this Mac. It does not use Google Drive or contact
Hugging Face while the app is running.

## Start

Double-click `Start Bemba Assistant.command`.

Your browser will open at <http://127.0.0.1:5000>. Keep the Terminal window
open while using the assistant. Press Control-C in that window to stop it.

## Features

- Bemba conversation uses the bundled local conversation model.
- English conversation translates through Bemba and returns the reply in English.
- Translation supports both Bemba to English and English to Bemba.
- Conversation history is stored locally in `data/app_state.json`.

The first message after starting can take longer because the required model is
loaded into memory at that point.
