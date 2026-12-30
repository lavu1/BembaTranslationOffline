import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

try:
    import torch
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency 'torch'.\n"
        "You are likely running this file with the wrong Python interpreter.\n\n"
        "Use the project virtualenv:\n"
        "  .venv/bin/python translation_model.py\n\n"
        "Or activate it first:\n"
        "  source .venv/bin/activate\n"
        "  python translation_model.py\n\n"
        "If you haven't installed dependencies yet:\n"
        "  python3 -m venv .venv\n"
        "  .venv/bin/python -m pip install -r requirements.txt\n"
    ) from e

try:
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        MBart50TokenizerFast,
        MBartForConditionalGeneration,
    )
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency 'transformers'.\n"
        "Install deps into the project virtualenv:\n"
        "  .venv/bin/python -m pip install -r requirements.txt\n"
    ) from e

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "trained350k"
DEFAULT_EN2BEM_LOCAL_PATH = Path(__file__).resolve().parent / "models" / "en-bem"
DEFAULT_EN2BEM_MODEL = "Helsinki-NLP/opus-mt-en-bem"

_tokenizer = None
_model = None
_device = None
_loaded_model_path = None

_en2bem_tokenizer = None
_en2bem_model = None
_en2bem_device = None
_loaded_en2bem_model = None


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def load_model(model_path: str = None, device: str = "auto"):
    global _tokenizer, _model, _device, _loaded_model_path

    resolved_model_path = (
        Path(model_path or os.environ.get("BEMBA_MODEL_PATH") or DEFAULT_MODEL_PATH)
        .expanduser()
        .resolve()
    )

    resolved_device = _resolve_device(device)

    if (
        _tokenizer is not None
        and _model is not None
        and _device == resolved_device
        and _loaded_model_path == resolved_model_path
    ):
        return _tokenizer, _model, _device

    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {resolved_model_path}")

    tokenizer = MBart50TokenizerFast.from_pretrained(
        str(resolved_model_path), local_files_only=True
    )
    model = MBartForConditionalGeneration.from_pretrained(
        str(resolved_model_path), local_files_only=True
    )
    model.eval()
    model.to(resolved_device)

    _tokenizer = tokenizer
    _model = model
    _device = resolved_device
    _loaded_model_path = resolved_model_path
    return tokenizer, model, resolved_device


def load_en2bem_model(model_id: str = None, device: str = "auto"):
    global _en2bem_tokenizer, _en2bem_model, _en2bem_device, _loaded_en2bem_model

    configured_model = model_id or os.environ.get("EN2BEM_MODEL")
    if configured_model:
        configured_path = Path(configured_model).expanduser()
        resolved_model_id = (
            str(configured_path.resolve())
            if configured_path.exists()
            else configured_model
        )
    elif DEFAULT_EN2BEM_LOCAL_PATH.exists():
        resolved_model_id = str(DEFAULT_EN2BEM_LOCAL_PATH.resolve())
    else:
        # This identifier is resolved from the local Hugging Face cache only.
        resolved_model_id = DEFAULT_EN2BEM_MODEL
    resolved_device = _resolve_device(device)

    if (
        _en2bem_tokenizer is not None
        and _en2bem_model is not None
        and _en2bem_device == resolved_device
        and _loaded_en2bem_model == resolved_model_id
    ):
        return _en2bem_tokenizer, _en2bem_model, _en2bem_device

    tokenizer = AutoTokenizer.from_pretrained(
        resolved_model_id, local_files_only=True
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        resolved_model_id, local_files_only=True
    )
    model.eval()
    model.to(resolved_device)

    _en2bem_tokenizer = tokenizer
    _en2bem_model = model
    _en2bem_device = resolved_device
    _loaded_en2bem_model = resolved_model_id
    return tokenizer, model, resolved_device


def translate_text(
    text,
    source_lang: str = "Bemba",
    target_lang: str = "English",
    *,
    model_path: str = None,
    device: str = "auto",
    max_length: int = 128,
    num_beams: int = 4,
    en2bem_model: str = None,
):
    """Translate text from source language to target language"""
    source = source_lang.strip().lower()
    target = target_lang.strip().lower()

    if source in {"english", "en"} and target in {"bemba", "bem"}:
        tokenizer, model, torch_device = load_en2bem_model(
            model_id=en2bem_model, device=device
        )
        inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True)
        inputs = {k: v.to(torch_device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
            )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    tokenizer, model, torch_device = load_model(model_path=model_path, device=device)
    input_text = f"translate {source_lang} to {target_lang}: {text}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=max_length, truncation=True)
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def interactive_mode(
    *, model_path: str = None, device: str = "auto", en2bem_model: str = None
):
    """Interactive translation mode."""
    _, _, torch_device = load_model(model_path=model_path, device=device)

    print("🔤 Translation Mode")
    print("=" * 30)
    print("Type 'quit' to exit")
    print("=" * 30)
    print(f"Model: {model_path or DEFAULT_MODEL_PATH}")
    print(f"EN→Bemba model: {en2bem_model or os.environ.get('EN2BEM_MODEL') or DEFAULT_EN2BEM_MODEL}")
    print(f"Device: {torch_device}")

    while True:
        print("\nChoose translation direction:")
        print("1. Bemba to English")
        print("2. English to Bemba")
        print("3. Quit")

        choice = input("\nEnter choice (1-3): ").strip()

        if choice == '3' or choice.lower() == 'quit':
            print("Goodbye! 👋")
            break

        if choice == '1':
            source_lang = "Bemba"
            target_lang = "English"
        elif choice == '2':
            source_lang = "English"
            target_lang = "Bemba"
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")
            continue

        # Get text to translate
        text = input(f"\nEnter {source_lang} text: ").strip()

        if text.lower() == 'quit':
            print("Goodbye! 👋")
            break

        if text:
            try:
                translation = translate_text(
                    text,
                    source_lang,
                    target_lang,
                    model_path=model_path,
                    device=device,
                    en2bem_model=en2bem_model,
                )
                print(f"\n📝 {source_lang}: {text}")
                print(f"🔁 {target_lang}: {translation}")
            except Exception as e:
                print(f"Translation error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Bemba ⇄ English translation (mBART)")
    parser.add_argument(
        "--model-path",
        default=os.environ.get("BEMBA_MODEL_PATH") or str(DEFAULT_MODEL_PATH),
        help="Path to the local model directory (default: ./trained350k next to this file).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--text",
        help="Translate a single text and exit (if omitted, starts interactive mode).",
    )
    parser.add_argument("--source-lang", default="Bemba")
    # parser.add_argument("--target-lang", default="English")
    parser.add_argument(
        "--en2bem-model",
        default=os.environ.get("EN2BEM_MODEL") or DEFAULT_EN2BEM_MODEL,
        help="English→Bemba model (HF model id or local path). Default: Helsinki-NLP/opus-mt-en-bem",
    )
    args = parser.parse_args()

    if args.text:
        print(
            translate_text(
                args.text,
                args.source_lang,
                args.target_lang,
                model_path=args.model_path,
                device=args.device,
                en2bem_model=args.en2bem_model,
            )
        )
        return

    interactive_mode(
        model_path=args.model_path, device=args.device, en2bem_model=args.en2bem_model
    )


if __name__ == "__main__":
    main()
