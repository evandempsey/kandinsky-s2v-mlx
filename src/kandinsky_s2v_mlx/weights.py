"""Weight resolution (local paths & Hugging Face Hub) and selective safetensors loading."""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open

REFERENCE = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?$")

# DiT keys that must stay in fp32 for AdaLN / normalization numerical parity.
FP32_KEY_PARTS = ("time_embeddings", "norm")


def resolve_path(reference: str) -> str:
    """Return local path if it exists, otherwise download from Hugging Face Hub."""
    if Path(reference).exists():
        return reference
    if not REFERENCE.match(reference):
        raise FileNotFoundError(f"No such path and not a Hub reference: {reference}")

    from huggingface_hub import hf_hub_download, snapshot_download

    owner, name, *rest = reference.split("/")
    repo_id = f"{owner}/{name}"
    inside = "/".join(rest)
    if not inside:
        return snapshot_download(
            repo_id,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "pytorch_model.bin"],
        )
    if Path(inside).suffix:
        return hf_hub_download(repo_id, inside)
    return str(Path(snapshot_download(repo_id, allow_patterns=f"{inside}/*")) / inside)


def resolve_qwen_omni_selective(reference: str) -> Path:
    """Download only config/tokenizer files and Thinker text + audio_tower shards.

    Avoids downloading Talker, token2wav, visual tower, and lm_head shards when
    they live in separate safetensors files.
    """
    if Path(reference).exists():
        return Path(reference)

    from huggingface_hub import hf_hub_download, snapshot_download

    repo_id = reference
    # First fetch small config/tokenizer/index files
    root = Path(
        snapshot_download(
            repo_id,
            allow_patterns=[
                "*.json",
                "*.txt",
                "*.tiktoken",
                "*.model",
                "merges.txt",
                "vocab.json",
            ],
        )
    )
    index_file = root / "model.safetensors.index.json"
    if not index_file.is_file():
        return Path(snapshot_download(repo_id, ignore_patterns=["*.msgpack", "*.h5"]))

    index = json.loads(index_file.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    needed_shards = sorted(
        {
            shard
            for key, shard in weight_map.items()
            if key.startswith("thinker.model.") or key.startswith("thinker.audio_tower.")
        }
    )
    for shard in needed_shards:
        hf_hub_download(repo_id, shard)
    return root


def load_safetensors_filtered(
    root: Path,
    prefixes: tuple[str, ...],
    dtype: mx.Dtype,
    fp32_substrings: tuple[str, ...] = (),
) -> dict[str, mx.array]:
    """Load only keys matching ``prefixes`` from single or sharded safetensors."""
    index_file = root / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map: dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if any(key.startswith(p) for p in prefixes):
                shard_to_keys.setdefault(shard, []).append(key)
        files = [(root / shard, keys) for shard, keys in sorted(shard_to_keys.items())]
    else:
        sf = root / "model.safetensors" if root.is_dir() else root
        with safe_open(str(sf), framework="numpy") as f:
            keys = [k for k in f.keys() if any(k.startswith(p) for p in prefixes)]  # noqa: SIM118
        files = [(sf, keys)]

    weights: dict[str, mx.array] = {}
    for sf_path, keys in files:
        # Load shard via MLX native mmap loader (fast, zero-copy bf16/fp16/fp32 support)
        shard_dict = mx.load(str(sf_path))
        for k in keys:
            arr = shard_dict[k]
            target = mx.float32 if any(sub in k for sub in fp32_substrings) else dtype
            weights[k] = arr.astype(target) if arr.dtype != target else arr
        del shard_dict
    return weights


def eval_weights_chunked(params: dict, chunk_bytes: int = 4 * 1024**3) -> None:
    """Evaluate a parameter tree in <=4 GiB batches to stay clear of Metal watchdog."""
    flat = []

    def _collect(node):
        if isinstance(node, mx.array):
            flat.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                _collect(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _collect(v)

    _collect(params)
    batch: list[mx.array] = []
    acc = 0
    for arr in flat:
        nbytes = arr.nbytes
        if batch and acc + nbytes > chunk_bytes:
            mx.eval(*batch)
            batch = []
            acc = 0
        batch.append(arr)
        acc += nbytes
    if batch:
        mx.eval(*batch)
