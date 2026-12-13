"""capacity.headers reads an index whose shards sit in a subfolder (FP4-Local's tensors/): the index's path decides
which file's copy counts, spelled as the index spells it (13 Dec review: e3771994f compared it with the bare file
name, so FP4-Local's estimate counted no weights at all)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from tensorfold.cuda import capacity


def _shard(path: Path, names: list[str]) -> None:
    header, offset = {}, 0
    for name in names:
        header[name] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(capacity, "_HEADERS", [])


def test_shards_in_a_subfolder_count_every_tensor_the_index_names(tmp_path):
    _shard(tmp_path / "tensors" / "a.safetensors", ["x", "y"])
    _shard(tmp_path / "tensors" / "b.safetensors", ["z"])
    where = {"x": "tensors/a.safetensors", "y": "tensors/a.safetensors", "z": "tensors/b.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    assert set(capacity.headers(tmp_path)) == {"x", "y", "z"}


def test_a_tensor_two_files_hold_counts_only_where_the_index_puts_it(tmp_path):
    _shard(tmp_path / "src.safetensors", ["x", "y"])
    _shard(tmp_path / "fp8.safetensors", ["y"])
    where = {"x": "src.safetensors", "y": "fp8.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    assert set(capacity.headers(tmp_path)) == {"x", "y"}


def test_the_real_fp4_local_folder_counts_every_tensor():
    folder = Path(os.environ.get("MODELS", Path.home() / "models")) / "Qwen3.8-Flash-Next-FP4-Local"
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"no {folder}")
    assert set(capacity.headers(folder)) == set(json.loads(index.read_text())["weight_map"])
