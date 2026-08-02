import argparse
import json
import os
import threading
import webbrowser
from pathlib import Path

# Never allow Transformers to contact Hugging Face while this app is running.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from flask import Flask, jsonify, render_template, request

from bemba_chat_model import load_chat_model, respond
from translation_model import (
    DEFAULT_EN2BEM_LOCAL_PATH,
    DEFAULT_MODEL_PATH,
    translate_text,
)


BASE_DIR = Path(__file__).resolve().parent
CHAT_MODEL_PATH = BASE_DIR / "conv"
STATE_PATH = BASE_DIR / "data" / "app_state.json"
VALID_MODES = {"english", "bemba", "translate"}

app = Flask(__name__)

_state_lock = threading.RLock()
_chat_lock = threading.RLock()
_chat_model = None


def _fresh_state():
    return {
        "current_mode": "bemba",
        "active": False,
        "histories": {"english": [], "bemba": [], "translate": []},
        "chat_histories": {"english": [], "bemba": []},
    }


def _load_state():
    state = _fresh_state()
    if not STATE_PATH.exists():
        return state

    try:
        stored = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return state

    if stored.get("current_mode") in VALID_MODES:
        state["current_mode"] = stored["current_mode"]
    state["active"] = bool(stored.get("active", False))

    for mode in VALID_MODES:
        history = stored.get("histories", {}).get(mode)
        if isinstance(history, list):
            state["histories"][mode] = history[-100:]

    for mode in ("english", "bemba"):
        history = stored.get("chat_histories", {}).get(mode)
        if isinstance(history, list):
            state["chat_histories"][mode] = [
                str(message) for message in history[-20:]
            ]
    return state


_state = _load_state()


def _save_state():
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = STATE_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(_state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(STATE_PATH)


def _append_message(mode, role, message):
    _state["histories"][mode].append({"role": role, "message": message})
    _state["histories"][mode] = _state["histories"][mode][-100:]


def _device_name():
    if torch.cuda.is_available():
        return "CUDA"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "Apple Silicon"
    return "CPU"


def _english_model_available():
    if DEFAULT_EN2BEM_LOCAL_PATH.exists():
        return True

    cache_root = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
            / "hub",
        )
    )
    return (cache_root / "models--Helsinki-NLP--opus-mt-en-bem").exists()


def _resource_status():
    resources = {
        "conversation": (CHAT_MODEL_PATH / "model.safetensors").exists(),
        "bemba_to_english": (DEFAULT_MODEL_PATH / "model.safetensors").exists(),
        "english_to_bemba": _english_model_available(),
    }
    return resources, all(resources.values())


def _get_chat_model():
    global _chat_model
    if _chat_model is None:
        with _chat_lock:
            if _chat_model is None:
                _chat_model = load_chat_model(str(CHAT_MODEL_PATH), device="auto")
    return _chat_model


def _bemba_greeting(user):
    normalized = user.lower().strip()
    if any(phrase in normalized for phrase in ("mulishani", "muli shani", "mwaiseni")):
        return "Ndi bwino sana. Imwe mulishani?"
    if "natotela" in normalized:
        return "Mukwai, mwatotela."
    return None


def _conversation_reply(message, mode):
    with _state_lock:
        history = list(_state["chat_histories"][mode])

    if mode == "english":
        bemba_message = translate_text(message, "English", "Bemba")
        history.append(bemba_message)
        with _chat_lock:
            bemba_reply = respond(_get_chat_model(), history)
        history.append(bemba_reply)
        reply = translate_text(bemba_reply, "Bemba", "English")
    else:
        bemba_message = message
        history.append(bemba_message)
        reply = _bemba_greeting(message)
        if reply is None:
            with _chat_lock:
                reply = respond(_get_chat_model(), history)
        history.append(reply)

    with _state_lock:
        _state["chat_histories"][mode] = history[-20:]
    return reply


def _translation_reply(message, source_lang, target_lang):
    source = str(source_lang or "").strip().lower()
    target = str(target_lang or "").strip().lower()
    valid_pairs = {
        ("bemba", "english"): ("Bemba", "English"),
        ("english", "bemba"): ("English", "Bemba"),
    }
    pair = valid_pairs.get((source, target))
    if pair is None:
        raise ValueError("Choose Bemba to English or English to Bemba.")
    return translate_text(message, pair[0], pair[1])


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/model_status")
def model_status():
    resources, ready = _resource_status()
    return jsonify(
        {
            "model_loaded": ready,
            "device": _device_name(),
            "offline": True,
            "resources": resources,
        }
    )


@app.post("/api/set_mode")
def set_mode():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode")
    if mode not in VALID_MODES:
        return jsonify({"status": "error", "error": "Invalid mode."}), 400

    with _state_lock:
        _state["current_mode"] = mode
        _state["active"] = False
        _save_state()
    return jsonify({"status": "success", "current_mode": mode})


@app.post("/api/send_message")
def send_message():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Enter a message first."}), 400
    if len(message) > 500:
        return jsonify({"error": "Messages are limited to 500 characters."}), 400

    with _state_lock:
        mode = _state["current_mode"]

    command = message.lower()
    if command == "start" and mode != "translate":
        response = (
            "Welcome. You can start chatting in English."
            if mode == "english"
            else "Mwaiseni. Mulelanda nane mu Bemba."
        )
        active = True
    elif command in {"stop", "quit", "exit"} and mode != "translate":
        response = (
            "Conversation ended."
            if mode == "english"
            else "Twalekelesha ukulanda. Natotela."
        )
        active = False
    else:
        try:
            if mode == "translate":
                response = _translation_reply(
                    message,
                    payload.get("source_lang", "Bemba"),
                    payload.get("target_lang", "English"),
                )
                active = False
            else:
                response = _conversation_reply(message, mode)
                active = True
        except Exception as error:
            app.logger.exception("Local inference failed")
            return jsonify(
                {
                    "error": (
                        "Local model inference failed. "
                        f"{error.__class__.__name__}: {error}"
                    )
                }
            ), 500

    with _state_lock:
        _state["active"] = active
        _append_message(mode, "user", message)
        _append_message(mode, "bot", response)
        _save_state()

    return jsonify(
        {
            "response": response,
            "conversation_active": active,
            "current_mode": mode,
        }
    )


@app.get("/api/conversation_history")
def conversation_history():
    with _state_lock:
        mode = _state["current_mode"]
        return jsonify(
            {
                "history": list(_state["histories"][mode]),
                "active": _state["active"],
                "current_mode": mode,
            }
        )


@app.post("/api/clear_history")
def clear_history():
    with _state_lock:
        mode = _state["current_mode"]
        _state["histories"][mode] = []
        if mode in _state["chat_histories"]:
            _state["chat_histories"][mode] = []
        _state["active"] = False
        _save_state()
    return jsonify({"status": "success"})


def main():
    parser = argparse.ArgumentParser(description="Offline Bemba assistant")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    resources, ready = _resource_status()
    missing = [name for name, available in resources.items() if not available]
    if not ready:
        raise SystemExit(
            "Missing local model resources: "
            + ", ".join(missing)
            + ". Run make_offline_copy.py while connected to the internet and Google Drive."
        )

    url = f"http://{args.host}:{args.port}"
    print(f"Offline Bemba Assistant: {url}")
    print("All inference stays on this computer. Press Control-C to stop.")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
