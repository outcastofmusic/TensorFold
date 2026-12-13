"""The CUDA server's app for this family: the stock app, reading its text files from ``text_dir``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tensorfold.cuda.server import App

from .. import text_dir


class FlashNextApp(App):
    """``App`` over ``text_dir(model_dir)``: the checkpoint folder itself for Flash Next, the tokenizer-compat view
    for Qwen4-35B-A3B."""

    def __init__(self, engine, model_dir: Path, served: str, **options: Any):
        super().__init__(engine, text_dir(Path(model_dir)), served, **options)
