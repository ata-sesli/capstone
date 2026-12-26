import os
from pathlib import Path

# Keep downloads inside the project folder. This must run before any Hugging Face import.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache" / "huggingface"))


def main() -> None:
    print("Hello from capstone!")
