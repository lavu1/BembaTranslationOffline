"""Download all model artifacts required for offline inference.

Run this script once while connected to the internet. The application itself
forces Hugging Face and Transformers into offline mode.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download


BASE_DIR = Path(__file__).resolve().parent
MODEL_DOWNLOADS = (
    ("lavumweemba/bemba-translation-offline", BASE_DIR / "trained350k"),
    ("lavumweemba/bemba-conversation-mt5", BASE_DIR / "conv"),
    ("Helsinki-NLP/opus-mt-en-bem", BASE_DIR / "models" / "en-bem"),
)


def main() -> None:
    # The application sets these flags, but the download helper must be online.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    for repo_id, destination in MODEL_DOWNLOADS:
        destination.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo_id} to {destination}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=destination,
            token=True if repo_id.startswith("lavumweemba/") else None,
        )

    print("All models are ready. You can now run the assistant offline.")


if __name__ == "__main__":
    main()

