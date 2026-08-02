import warnings

# macOS system Python is often built against LibreSSL; urllib3 v2 emits a warning that
# is noisy but not actionable for local/offline model inference.
warnings.filterwarnings(
    "ignore",
    message=r".*urllib3 v2 only supports OpenSSL.*",
)

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@dataclass(frozen=True)
class ChatModel:
    model_path: Path
    tokenizer: object
    model: object
    device: torch.device
    kind: str  # "seq2seq" | "causal"
    pipe: object = None  # only used for causal generation convenience


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def default_chat_model_path() -> Path:
    env = os.environ.get("BEMBA_CHAT_MODEL_PATH")
    if env:
        return Path(env).expanduser().resolve()

    # Prefer a local folder that actually exists in this repo.
    for p in (Path("conv"), Path("model") / "conv"):
        if p.exists():
            return p.resolve()

    # Fall back to repo-relative path; callers will error nicely if it's missing.
    return Path("conv").resolve()


def detect_model_kind(model_path: Path) -> str:
    cfg_path = model_path / "config.json"
    if not cfg_path.exists():
        # Default to seq2seq since this repo commonly uses mT5/mBART-style models.
        return "seq2seq"

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return "seq2seq"

    if cfg.get("is_encoder_decoder") is True:
        return "seq2seq"

    arch = cfg.get("architectures") or []
    if any("ConditionalGeneration" in a for a in arch):
        return "seq2seq"

    return "causal"


def load_chat_model(model_path: Optional[str] = None, *, device: str = "auto") -> ChatModel:
    resolved_path = Path(model_path).expanduser().resolve() if model_path else default_chat_model_path()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Chat model directory not found: {resolved_path}")

    kind = detect_model_kind(resolved_path)
    torch_device = _resolve_device(device)

    tokenizer = AutoTokenizer.from_pretrained(
        str(resolved_path), use_fast=True, local_files_only=True
    )

    if kind == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(resolved_path), local_files_only=True
        )
        model.eval()
        model.to(torch_device)
        return ChatModel(model_path=resolved_path, tokenizer=tokenizer, model=model, device=torch_device, kind=kind)

    # Causal model (e.g. Mistral/LLaMA style)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(resolved_path),
        local_files_only=True,
        device_map="auto" if device == "auto" else None,
        torch_dtype=torch.float16 if torch_device.type in {"cuda", "mps"} else None,
        low_cpu_mem_usage=True,
    )
    model.eval()

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto" if device == "auto" else None)
    return ChatModel(
        model_path=resolved_path,
        tokenizer=tokenizer,
        model=model,
        device=torch_device,
        kind=kind,
        pipe=pipe,
    )


def _format_history(history: List[str], *, max_messages: int = 8) -> str:
    """
    Generic role-tagged history prompt.
    Assumes history is an alternating list of user/bot utterances, starting with user.
    """
    if not history:
        return "You: \nBot:"

    slice_ = history[-max_messages:]
    base_index = len(history) - len(slice_)

    lines: List[str] = []
    for i, msg in enumerate(slice_):
        role = "You" if (base_index + i) % 2 == 0 else "Bot"
        lines.append(f"{role}: {msg}".strip())

    # If the caller is asking for a bot response, ensure the prompt ends with "Bot:".
    if (len(history) % 2) == 1:
        lines.append("Bot:")

    return "\n".join(lines).strip()


def respond(
    chat: ChatModel,
    history: List[str],
    *,
    max_new_tokens: int = 96,
    num_beams: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> str:
    """
    Generate a response given a conversation history.
    Works with either seq2seq or causal models.
    """
    if chat.kind == "seq2seq":
        prompt = _format_history(history)
        inputs = chat.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(chat.device) for k, v in inputs.items()}

        with torch.inference_mode():
            out = chat.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                early_stopping=True,
            )

        text = chat.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        # Some fine-tunes echo the prompt; keep only the last "Bot:" section if present.
        if "Bot:" in text:
            text = text.split("Bot:")[-1].strip()
        if (not text) or ("<extra_id_" in text):
            return "Nshumfwako bwino. Landeni fye kabili."
        return text

    # Causal model: prefer chat template when available, otherwise fallback to the same role-tag format.
    prompt_text = None
    if hasattr(chat.tokenizer, "apply_chat_template"):
        # Convert history into HF chat messages.
        msgs = []
        for i, msg in enumerate(history):
            role = "user" if i % 2 == 0 else "assistant"
            msgs.append({"role": role, "content": msg})
        prompt_text = chat.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = _format_history(history)

    out = chat.pipe(
        prompt_text,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=40,
        repetition_penalty=1.15,
    )
    full = out[0].get("generated_text", "")
    reply = full.split("[/INST]")[-1].strip()
    return reply or "Nshumfwako bwino. Landeni fye kabili."
