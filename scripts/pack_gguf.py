#!/usr/bin/env python3
"""POCKET offline GGUF packer (Slice 1).

Parses a llama-architecture GGUF file using only the Python standard library,
inspects its metadata/tensors/quantization types, and exports:

  - config.json    Architecture hyperparameters + tensor manifest
  - tokenizer.json Compact GPT-2 byte-level BPE vocab/merges/token types
  - pocket.bin     Aligned flat concatenation of raw quantized tensor bytes

Usage:
  python3 scripts/pack_gguf.py inspect <model.gguf>
  python3 scripts/pack_gguf.py pack <model.gguf> --out-dir artifacts
  python3 scripts/pack_gguf.py verify <model.gguf> --out-dir artifacts

No third-party packages are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple


GGUF_MAGIC = b"GGUF"
GGUF_VERSION_MIN = 2
GGUF_VERSION_MAX = 3
DEFAULT_ALIGNMENT = 32
POCKET_ALIGNMENT = 64
POCKET_FORMAT = "pocket-config-v1"
TOKENIZER_FORMAT = "pocket-tokenizer-v1"

# GGUF metadata value type IDs.
GGUF_VALUE_TYPES = {
    0: ("UINT8", "<B"),
    1: ("INT8", "<b"),
    2: ("UINT16", "<H"),
    3: ("INT16", "<h"),
    4: ("UINT32", "<I"),
    5: ("INT32", "<i"),
    6: ("FLOAT32", "<f"),
    7: ("BOOL", "<B"),
    8: ("STRING", None),
    9: ("ARRAY", None),
    10: ("UINT64", "<Q"),
    11: ("INT64", "<q"),
    12: ("FLOAT64", "<d"),
}

# ggml_type enum -> (name, block_elems, bytes_per_block).
# Source: ggml.h / gguf-py constants.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}

# GGUF tokenizer.ggml.token_type values.
TOKEN_TYPE_NAMES = {
    1: "NORMAL",
    2: "UNKNOWN",
    3: "CONTROL",
    4: "USER_DEFINED",
    5: "UNUSED",
    6: "BYTE",
}

# GGUF general.file_type enum (llama.cpp llama_ftype).
FILE_TYPE_NAMES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    33: "MOSTLY_Q4_0_4_4",
    34: "MOSTLY_Q4_0_4_8",
    35: "MOSTLY_Q4_0_8_8",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
}


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_slice(handle: BinaryIO, offset: int, size: int, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    handle.seek(offset)
    remaining = size
    while remaining > 0:
        chunk = handle.read(min(chunk_size, remaining))
        if not chunk:
            raise IOError(f"Unexpected EOF while reading {size} bytes at offset {offset}")
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


class GGUFError(Exception):
    pass


class BinaryReader:
    def __init__(self, handle: BinaryIO):
        self.handle = handle

    def tell(self) -> int:
        return self.handle.tell()

    def read_exact(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise GGUFError(f"Unexpected EOF: wanted {size} bytes, got {len(data)}")
        return data

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read_exact(size))[0]

    def u8(self) -> int:
        return self.unpack("<B")

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def read_string(self) -> str:
        length = self.u64()
        raw = self.read_exact(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError(f"Invalid UTF-8 in GGUF string: {exc}") from exc

    def read_value(self, value_type: int) -> Any:
        if value_type not in GGUF_VALUE_TYPES:
            raise GGUFError(f"Unsupported GGUF value type {value_type}")
        name, fmt = GGUF_VALUE_TYPES[value_type]
        if name == "STRING":
            return self.read_string()
        if name == "ARRAY":
            element_type = self.u32()
            count = self.u64()
            return [self.read_value(element_type) for _ in range(count)]
        assert fmt is not None
        return self.unpack(fmt)


@dataclass
class TensorInfo:
    name: str
    dims: List[int]  # GGUF order: dims[0] is the row length (fastest index)
    ggml_type: int
    offset: int  # Offset relative to the GGUF data section

    @property
    def type_info(self) -> Tuple[str, int, int]:
        if self.ggml_type not in GGML_TYPES:
            raise GGUFError(f"Unknown GGML tensor type {self.ggml_type} for {self.name}")
        return GGML_TYPES[self.ggml_type]

    @property
    def type_name(self) -> str:
        return self.type_info[0]

    @property
    def block_elems(self) -> int:
        return self.type_info[1]

    @property
    def type_size(self) -> int:
        return self.type_info[2]

    @property
    def n_elements(self) -> int:
        total = 1
        for dim in self.dims:
            total *= dim
        return total

    @property
    def n_rows(self) -> int:
        total = 1
        for dim in self.dims[1:]:
            total *= dim
        return total

    @property
    def blocks_per_row(self) -> int:
        row = self.dims[0]
        return (row + self.block_elems - 1) // self.block_elems

    @property
    def row_bytes(self) -> int:
        return self.blocks_per_row * self.type_size

    @property
    def nbytes(self) -> int:
        return self.row_bytes * self.n_rows

    @property
    def shape(self) -> List[int]:
        """Row-major shape (reversed GGUF dims)."""
        return list(reversed(self.dims))

    def manifest_entry(self) -> Dict[str, Any]:
        layer, role = classify_tensor(self.name)
        return {
            "name": self.name,
            "offset": 0,
            "nbytes": self.nbytes,
            "source_offset": self.offset,
            "dims": list(self.dims),
            "shape": self.shape,
            "type": self.type_name,
            "type_id": self.ggml_type,
            "block_elems": self.block_elems,
            "type_size": self.type_size,
            "blocks_per_row": self.blocks_per_row,
            "row_bytes": self.row_bytes,
            "n_rows": self.n_rows,
            "n_elements": self.n_elements,
            "layer": layer,
            "role": role,
        }


def classify_tensor(name: str) -> Tuple[Optional[int], str]:
    if name == "token_embd.weight":
        return None, "token_embd"
    if name == "output_norm.weight":
        return None, "output_norm"
    if name == "output.weight":
        return None, "output"
    match = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if match:
        layer = int(match.group(1))
        suffix = match.group(2)
        role_map = {
            "attn_norm.weight": "attn_norm",
            "attn_q.weight": "attn_q",
            "attn_k.weight": "attn_k",
            "attn_v.weight": "attn_v",
            "attn_output.weight": "attn_output",
            "ffn_norm.weight": "ffn_norm",
            "ffn_gate.weight": "ffn_gate",
            "ffn_up.weight": "ffn_up",
            "ffn_down.weight": "ffn_down",
        }
        return layer, role_map.get(suffix, suffix)
    return None, "other"


@dataclass
class GGUFFile:
    path: Path
    version: int
    metadata: Dict[str, Any]
    metadata_types: Dict[str, str]
    tensors: List[TensorInfo]
    alignment: int
    data_offset: int
    file_size: int


def read_gguf(path: Path) -> GGUFFile:
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        reader = BinaryReader(handle)
        magic = reader.read_exact(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"Not a GGUF file: magic={magic!r}")
        version = reader.u32()
        if version < GGUF_VERSION_MIN or version > GGUF_VERSION_MAX:
            raise GGUFError(
                f"Unsupported GGUF version {version} (expected {GGUF_VERSION_MIN}..{GGUF_VERSION_MAX})"
            )
        tensor_count = reader.u64()
        kv_count = reader.u64()

        metadata: Dict[str, Any] = {}
        metadata_types: Dict[str, str] = {}
        for _ in range(kv_count):
            key = reader.read_string()
            value_type = reader.u32()
            if value_type not in GGUF_VALUE_TYPES:
                raise GGUFError(f"Unsupported metadata value type {value_type} for key {key}")
            value = reader.read_value(value_type)
            metadata[key] = value
            metadata_types[key] = GGUF_VALUE_TYPES[value_type][0]

        tensors: List[TensorInfo] = []
        for _ in range(tensor_count):
            name = reader.read_string()
            n_dims = reader.u32()
            if n_dims == 0 or n_dims > 4:
                raise GGUFError(f"Invalid tensor rank {n_dims} for {name}")
            dims = [reader.u64() for _ in range(n_dims)]
            ggml_type = reader.u32()
            offset = reader.u64()
            tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))

        info_end = reader.tell()

    alignment = int(metadata.get("general.alignment", DEFAULT_ALIGNMENT))
    if alignment <= 0 or alignment & (alignment - 1) != 0:
        raise GGUFError(f"Invalid general.alignment {alignment}")
    data_offset = align_up(info_end, alignment)

    model = GGUFFile(
        path=path,
        version=version,
        metadata=metadata,
        metadata_types=metadata_types,
        tensors=tensors,
        alignment=alignment,
        data_offset=data_offset,
        file_size=file_size,
    )
    validate_tensor_layout(model)
    return model


def validate_tensor_layout(model: GGUFFile) -> None:
    names = set()
    for tensor in model.tensors:
        if tensor.name in names:
            raise GGUFError(f"Duplicate tensor name: {tensor.name}")
        names.add(tensor.name)
        tensor.nbytes  # raises on unknown type

    ordered = sorted(model.tensors, key=lambda t: t.offset)
    cursor = 0
    for tensor in ordered:
        expected_start = align_up(cursor, model.alignment)
        if tensor.offset < cursor:
            raise GGUFError(f"Tensor {tensor.name} overlaps previous tensor at offset {tensor.offset}")
        if tensor.offset != expected_start:
            # Some writers pack tensors contiguously without per-tensor alignment
            # padding even though offsets are still sorted. Allow that as long as
            # there is no overlap and the offset is inside the file/data section.
            if tensor.offset < expected_start:
                raise GGUFError(f"Tensor {tensor.name} has unaligned/overlapping offset {tensor.offset}")
        absolute_start = model.data_offset + tensor.offset
        absolute_end = absolute_start + tensor.nbytes
        if absolute_start < model.data_offset:
            raise GGUFError(f"Tensor {tensor.name} starts before data section")
        if absolute_end > model.file_size:
            raise GGUFError(
                f"Tensor {tensor.name} extends past EOF: {absolute_end} > {model.file_size} "
                f"(nbytes={tensor.nbytes}, type={tensor.type_name}, dims={tensor.dims})"
            )
        cursor = tensor.offset + tensor.nbytes

    trailing = model.file_size - (model.data_offset + cursor)
    if trailing < 0:
        raise GGUFError("Tensor data extends past EOF")
    if trailing >= model.alignment and ordered:
        # Small alignment padding is expected; large trailing regions are suspicious.
        raise GGUFError(f"Unexpected {trailing} trailing bytes after last tensor")


def metadata_preview(value: Any, max_strings: int = 6) -> str:
    if isinstance(value, list):
        if len(value) <= max_strings:
            text = ", ".join(repr(item) for item in value)
            return f"array[{len(value)}] = [{text}]"
        head = ", ".join(repr(item) for item in value[:max_strings])
        return f"array[{len(value)}] = [{head}, ...]"
    if isinstance(value, str):
        if len(value) > 120:
            return f"{value[:117]!r}... (len={len(value)})"
        return repr(value)
    return repr(value)


def get_arch_value(metadata: Dict[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    return metadata.get(f"{arch}.{suffix}", default)


def summarize_type_distribution(tensors: Sequence[TensorInfo]) -> List[Dict[str, Any]]:
    totals: Dict[str, Dict[str, Any]] = {}
    for tensor in tensors:
        entry = totals.setdefault(
            tensor.type_name,
            {
                "type": tensor.type_name,
                "type_id": tensor.ggml_type,
                "block_elems": tensor.block_elems,
                "type_size": tensor.type_size,
                "tensor_count": 0,
                "parameter_elements": 0,
                "bytes": 0,
            },
        )
        entry["tensor_count"] += 1
        entry["parameter_elements"] += tensor.n_elements
        entry["bytes"] += tensor.nbytes
    result = list(totals.values())
    for entry in result:
        entry["share_of_parameters"] = entry["parameter_elements"] / sum(
            item["parameter_elements"] for item in result
        )
    result.sort(key=lambda item: (-item["bytes"], item["type"]))
    return result


def format_table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = ["  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))]
    lines.append("  ".join("-" * widths[index] for index in range(len(headers))))
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))
    return "\n".join(lines)


def print_inspection(model: GGUFFile) -> Dict[str, Any]:
    metadata = model.metadata
    arch = str(metadata.get("general.architecture", "llama"))
    print("=" * 78)
    print(f"GGUF INSPECTION: {model.path.name}")
    print("=" * 78)
    print(f"GGUF version        : {model.version}")
    print(f"File size           : {model.file_size:,} bytes ({model.file_size / 1_000_000:.2f} MB)")
    print(f"Tensor count        : {len(model.tensors)}")
    print(f"Metadata KV count   : {len(metadata)}")
    print(f"Alignment           : {model.alignment}")
    print(f"Data section offset : {model.data_offset:,} bytes")
    print(f"Architecture        : {arch}")

    print("\n--- Selected metadata ---")
    scalar_items = [(key, value) for key, value in metadata.items() if not isinstance(value, list)]
    array_items = [(key, value) for key, value in metadata.items() if isinstance(value, list)]
    for key, value in scalar_items:
        print(f"  {key} = {metadata_preview(value)}")
    print("  Array metadata:")
    for key, value in array_items:
        print(f"    {key} [{model.metadata_types[key]}] = {metadata_preview(value)}")

    print("\n--- Architecture hyperparameters ---")
    def show(label: str, key: str, default: Any = "<missing>") -> None:
        value = get_arch_value(metadata, arch, key, default)
        print(f"  {label:<24}: {value}")

    show("block_count", "block_count")
    show("embedding_length", "embedding_length")
    show("feed_forward_length", "feed_forward_length")
    show("attention.head_count", "attention.head_count")
    show("attention.head_count_kv", "attention.head_count_kv")
    show("layer_norm_rms_epsilon", "attention.layer_norm_rms_epsilon")
    show("rope.freq_base", "rope.freq_base")
    show("rope.dimension_count", "rope.dimension_count")
    show("context_length", "context_length")
    show("vocab_size", "vocab_size")

    tokens = metadata.get("tokenizer.ggml.tokens")
    token_types = metadata.get("tokenizer.ggml.token_type")
    merges = metadata.get("tokenizer.ggml.merges")
    print("\n--- Tokenizer metadata ---")
    print(f"  tokenizer.ggml.model      : {metadata.get('tokenizer.ggml.model')!r}")
    print(f"  tokenizer.ggml.pre        : {metadata.get('tokenizer.ggml.pre')!r}")
    print(f"  vocab tokens              : {len(tokens) if isinstance(tokens, list) else 'missing'}")
    print(f"  token_type entries        : {len(token_types) if isinstance(token_types, list) else 'missing'}")
    print(f"  merges                    : {len(merges) if isinstance(merges, list) else 'missing'}")
    for key in sorted(k for k in metadata if "token" in k and k not in (
        "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"
    )):
        print(f"  {key:<26}: {metadata_preview(metadata[key])}")
    if isinstance(tokens, list) and tokens:
        print(f"  first tokens              : {tokens[:8]!r}")
    if isinstance(token_types, list) and tokens and len(tokens) == len(token_types):
        controls = [
            (index, tokens[index])
            for index, token_type in enumerate(token_types)
            if token_type in (2, 3, 4) or (isinstance(tokens[index], str) and tokens[index].startswith("<|") and tokens[index].endswith("|>"))
        ]
        print(f"  special/control tokens    : {controls[:24]!r}")

    print("\n--- Quantization type distribution ---")
    distribution = summarize_type_distribution(model.tensors)
    rows = []
    for entry in distribution:
        rows.append(
            [
                entry["type"],
                str(entry["type_id"]),
                f"{entry['block_elems']}x{entry['type_size']}B",
                str(entry["tensor_count"]),
                f"{entry['parameter_elements']:,}",
                f"{entry['bytes']:,}",
                f"{entry['bytes'] / 1_000_000:.2f} MB",
                f"{entry['share_of_parameters'] * 100:.2f}%",
            ]
        )
    print(format_table(rows, ["type", "id", "block", "tensors", "elements", "bytes", "size", "params%"]))

    print("\n--- Tensor table ---")
    tensor_rows = []
    for index, tensor in enumerate(model.tensors):
        tensor_rows.append(
            [
                str(index),
                tensor.name,
                "x".join(str(dim) for dim in tensor.dims),
                tensor.type_name,
                f"{tensor.nbytes:,}",
                f"{tensor.offset:,}",
            ]
        )
    print(format_table(tensor_rows, ["#", "name", "dims(GGUF)", "type", "bytes", "gguf_offset"]))

    print("\n--- Layout sanity ---")
    ordered = sorted(model.tensors, key=lambda t: t.offset)
    contiguous = all(
        ordered[i].offset + ordered[i].nbytes == ordered[i + 1].offset
        for i in range(len(ordered) - 1)
    )
    last = ordered[-1] if ordered else None
    print(f"  Tensors contiguous (no gaps) : {contiguous}")
    if last is not None:
        last_end = last.offset + last.nbytes
        print(f"  Last tensor end (relative)   : {last_end:,} bytes")
        print(f"  Data section end             : {model.data_offset + last_end:,} bytes")
        print(f"  Trailing bytes               : {model.file_size - model.data_offset - last_end}")

    return {
        "file": str(model.path),
        "file_size": model.file_size,
        "version": model.version,
        "tensor_count": len(model.tensors),
        "metadata_kv_count": len(metadata),
        "alignment": model.alignment,
        "data_offset": model.data_offset,
        "architecture": arch,
        "distribution": distribution,
    }


def require_metadata(metadata: Dict[str, Any], key: str) -> Any:
    if key not in metadata:
        raise GGUFError(f"Required GGUF metadata key missing: {key}")
    return metadata[key]


def normalize_kv_heads(value: Any, n_layers: int) -> Tuple[int, Optional[List[int]]]:
    if isinstance(value, list):
        if not value:
            raise GGUFError("attention.head_count_kv array is empty")
        if len(value) == n_layers and len(set(value)) == 1:
            return int(value[0]), None
        return int(value[0]), [int(item) for item in value]
    return int(value), None


def build_config(model: GGUFFile, source_sha256: str) -> Dict[str, Any]:
    metadata = model.metadata
    arch = str(metadata.get("general.architecture", "llama"))
    n_layers = int(require_metadata(metadata, f"{arch}.block_count"))
    dim = int(require_metadata(metadata, f"{arch}.embedding_length"))
    hidden_dim = int(require_metadata(metadata, f"{arch}.feed_forward_length"))
    n_heads = int(require_metadata(metadata, f"{arch}.attention.head_count"))
    kv_raw = get_arch_value(metadata, arch, "attention.head_count_kv", n_heads)
    n_kv_heads, per_layer_kv = normalize_kv_heads(kv_raw, n_layers)
    norm_eps = float(require_metadata(metadata, f"{arch}.attention.layer_norm_rms_epsilon"))
    rope_theta = float(get_arch_value(metadata, arch, "rope.freq_base", 10000.0))
    head_dim = int(get_arch_value(metadata, arch, "rope.dimension_count", dim // n_heads))
    context_length = int(get_arch_value(metadata, arch, "context_length", 8192))

    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise GGUFError("Missing tokenizer.ggml.tokens array")
    vocab_size = len(tokens)
    meta_vocab = get_arch_value(metadata, arch, "vocab_size")
    if meta_vocab is not None and int(meta_vocab) != vocab_size:
        raise GGUFError(
            f"Vocab size mismatch: metadata {meta_vocab} vs tokenizer tokens {vocab_size}"
        )

    tensor_names = {tensor.name for tensor in model.tensors}
    has_output_weight = "output.weight" in tensor_names
    tied_embeddings = not has_output_weight
    if "token_embd.weight" not in tensor_names:
        raise GGUFError("Missing required tensor token_embd.weight")

    required_roles = {
        "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
        "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
    }
    missing: List[str] = []
    for layer in range(n_layers):
        roles = {classify_tensor(name)[1] for name in tensor_names if name.startswith(f"blk.{layer}.")}
        for role in sorted(required_roles - roles):
            missing.append(f"blk.{layer}.{role}")
    if "output_norm.weight" not in tensor_names:
        missing.append("output_norm.weight")
    if missing:
        raise GGUFError(f"Missing required tensors: {', '.join(missing[:12])}")

    file_type_id = metadata.get("general.file_type")
    file_type_name = FILE_TYPE_NAMES.get(int(file_type_id), f"UNKNOWN({file_type_id})") if file_type_id is not None else None

    special_tokens: Dict[str, int] = {}
    token_types = metadata.get("tokenizer.ggml.token_type")
    if isinstance(token_types, list) and len(token_types) == len(tokens):
        for index, (token, token_type) in enumerate(zip(tokens, token_types)):
            if not isinstance(token, str):
                continue
            if token_type in (2, 3, 4) or (token.startswith("<|") and token.endswith("|>")):
                special_tokens[token] = index

    def token_id(key: str) -> Optional[int]:
        value = metadata.get(key)
        return int(value) if value is not None else None

    config_tensors: List[Dict[str, Any]] = []
    for tensor in model.tensors:
        config_tensors.append(tensor.manifest_entry())

    config: Dict[str, Any] = {
        "format": POCKET_FORMAT,
        "model_name": metadata.get("general.name"),
        "architecture": arch,
        "n_layers": n_layers,
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_kv_heads_per_layer": per_layer_kv,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "vocab_size": vocab_size,
        "rope_theta": rope_theta,
        "rope_dim": head_dim,
        "norm_eps": norm_eps,
        "context_length": context_length,
        "tied_embeddings": tied_embeddings,
        "has_output_weight": has_output_weight,
        "bos_token_id": token_id("tokenizer.ggml.bos_token_id"),
        "eos_token_id": token_id("tokenizer.ggml.eos_token_id"),
        "unknown_token_id": token_id("tokenizer.ggml.unknown_token_id"),
        "padding_token_id": token_id("tokenizer.ggml.padding_token_id"),
        "add_bos_token": metadata.get("tokenizer.ggml.add_bos_token"),
        "add_eos_token": metadata.get("tokenizer.ggml.add_eos_token"),
        "add_space_prefix": metadata.get("tokenizer.ggml.add_space_prefix"),
        "tokenizer_model": metadata.get("tokenizer.ggml.model"),
        "tokenizer_pre": metadata.get("tokenizer.ggml.pre"),
        "tokenizer": {
            "file": "tokenizer.json",
            "vocab_size": vocab_size,
            "merges_count": len(metadata.get("tokenizer.ggml.merges", [])),
            "special_tokens": special_tokens,
        },
        "chat_template": metadata.get("tokenizer.chat_template"),
        "source": {
            "file": model.path.name,
            "size_bytes": model.file_size,
            "sha256": source_sha256,
            "gguf_version": model.version,
            "gguf_file_type": int(file_type_id) if file_type_id is not None else None,
            "gguf_file_type_name": file_type_name,
            "gguf_tensor_count": len(model.tensors),
        },
        "weights": {
            "file": "pocket.bin",
            "alignment": POCKET_ALIGNMENT,
            "total_bytes": 0,
            "sha256": "",
            "tensors": config_tensors,
        },
    }
    return config


# ---------------------------------------------------------------------------
# GPT-2 byte-level BPE tokenizer (used to export and self-test tokenizer.json)
# ---------------------------------------------------------------------------


def build_byte_encoder() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    next_extra = 0
    existing = set(bs)
    for byte in range(256):
        if byte not in existing:
            bs.append(byte)
            cs.append(256 + next_extra)
            next_extra += 1
    return dict(zip(bs, (chr(code) for code in cs)))


class GPT2Tokenizer:
    # Standard GPT-2 byte-level pre-tokenization pattern. The JS implementation
    # will use the Unicode-property form:
    #   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    # Python's stdlib `re` lacks \p{L}/\p{N}, so this is the closest equivalent.
    GPT2_PRE_TOKENIZE_RE = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""",
        re.UNICODE,
    )
    DIGIT_SPLIT_RE = re.compile(r"(\d)")

    def __init__(
        self,
        vocab: Sequence[str],
        merges: Sequence[str],
        token_types: Optional[Sequence[int]] = None,
        pre: Optional[str] = None,
    ):
        self.vocab = list(vocab)
        self.token_to_id: Dict[str, int] = {token: index for index, token in enumerate(self.vocab)}
        self.token_types = list(token_types) if token_types is not None else None
        self.merges = list(merges)
        self.pre = pre
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, merge in enumerate(self.merges):
            parts = merge.split(" ")
            if len(parts) != 2:
                raise GGUFError(f"Malformed merge entry at index {rank}: {merge!r}")
            self.bpe_ranks[(parts[0], parts[1])] = rank
        self.byte_encoder = build_byte_encoder()
        self.byte_decoder = {char: byte for byte, char in self.byte_encoder.items()}
        self.control_tokens = {
            token for token, token_type in zip(self.vocab, self.token_types or [])
            if token_type in (2, 3, 4)
        }

    def _pretokenize(self, text: str) -> List[str]:
        # SmolLM2 uses a Digits(individual_digits=true) pre-tokenizer before
        # ByteLevel/GPT-2 splitting, so each digit becomes its own piece first.
        if self.pre == "smollm":
            chunks: List[str] = []
            for part in self.DIGIT_SPLIT_RE.split(text):
                if not part:
                    continue
                if part.isdigit():
                    chunks.extend(part)
                else:
                    chunks.extend(self.GPT2_PRE_TOKENIZE_RE.findall(part))
            return chunks
        return self.GPT2_PRE_TOKENIZE_RE.findall(text)

    def _bpe(self, token: str) -> List[str]:
        if len(token) <= 1:
            return [token]
        word = list(token)
        while len(word) > 1:
            best_rank: Optional[int] = None
            best_pair: Optional[Tuple[str, str]] = None
            for index in range(len(word) - 1):
                pair = (word[index], word[index + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: List[str] = []
            index = 0
            while index < len(word):
                if index < len(word) - 1 and word[index] == first and word[index + 1] == second:
                    merged.append(first + second)
                    index += 2
                else:
                    merged.append(word[index])
                    index += 1
            word = merged
        return word

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        ids: List[int] = []
        if allow_special and self.control_tokens:
            pattern = "(" + "|".join(re.escape(tok) for tok in sorted(self.control_tokens, key=len, reverse=True)) + ")"
            segments = re.split(pattern, text)
            for segment in segments:
                if not segment:
                    continue
                if segment in self.control_tokens:
                    ids.append(self.token_to_id[segment])
                    continue
                ids.extend(self._encode_plain(segment))
        else:
            ids.extend(self._encode_plain(text))
        return ids

    def _encode_plain(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in self._pretokenize(text):
            mapped = "".join(self.byte_encoder[byte] for byte in piece.encode("utf-8"))
            for bpe_token in self._bpe(mapped):
                token_id = self.token_to_id.get(bpe_token)
                if token_id is None:
                    raise GGUFError(f"BPE produced token not in vocab: {bpe_token!r}")
                ids.append(token_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        output = bytearray()
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.vocab):
                raise GGUFError(f"Token id out of range: {token_id}")
            token = self.vocab[token_id]
            if token in self.control_tokens:
                output.extend(token.encode("utf-8"))
                continue
            for char in token:
                byte = self.byte_decoder.get(char)
                if byte is None:
                    output.extend(char.encode("utf-8"))
                else:
                    output.append(byte)
        return output.decode("utf-8", errors="replace")


SAMPLE_PROMPTS = [
    "Hello, world!",
    "What happens when water reaches 100 C?",
    "2 + 2 = 4",
    "Café naïve — 日本語",
    "I'm sure it's 2026 and 12345.",
    "file_name _ test   spaced",
    "<|im_start|>user\nHello there<|im_end|>\n",
]

GPT2_JS_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


def build_tokenizer_document(model: GGUFFile) -> Dict[str, Any]:
    metadata = model.metadata
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise GGUFError("Missing tokenizer.ggml.tokens")
    if not all(isinstance(token, str) for token in tokens):
        raise GGUFError("Tokenizer vocab contains non-string entries")
    token_types = metadata.get("tokenizer.ggml.token_type", [])
    if not isinstance(token_types, list):
        raise GGUFError("tokenizer.ggml.token_type is not an array")
    if token_types and len(token_types) != len(tokens):
        raise GGUFError(
            f"token_type length {len(token_types)} does not match vocab length {len(tokens)}"
        )
    merges = metadata.get("tokenizer.ggml.merges", [])
    if not isinstance(merges, list):
        raise GGUFError("tokenizer.ggml.merges is not an array")

    special_tokens: Dict[str, int] = {}
    for index, (token, token_type) in enumerate(zip(tokens, token_types)):
        if token_type in (2, 3, 4) or (token.startswith("<|") and token.endswith("|>")):
            special_tokens[token] = index

    def token_id(key: str) -> Optional[int]:
        value = metadata.get(key)
        return int(value) if value is not None else None

    pre = metadata.get("tokenizer.ggml.pre")
    add_space_prefix = metadata.get("tokenizer.ggml.add_space_prefix")
    pre_tokenizer: Dict[str, Any] = {
        "type": pre or "gpt2",
        "digits_individual": pre == "smollm",
        "add_space_prefix": bool(add_space_prefix) if add_space_prefix is not None else None,
        "regex": GPT2_JS_REGEX,
    }
    return {
        "format": TOKENIZER_FORMAT,
        "model": metadata.get("tokenizer.ggml.model"),
        "pre": pre,
        "pre_tokenizer": pre_tokenizer,
        "vocab_size": len(tokens),
        "vocab": tokens,
        "token_type": token_types,
        "merges": merges,
        "special_tokens": special_tokens,
        "bos_token_id": token_id("tokenizer.ggml.bos_token_id"),
        "eos_token_id": token_id("tokenizer.ggml.eos_token_id"),
        "unknown_token_id": token_id("tokenizer.ggml.unknown_token_id"),
        "padding_token_id": token_id("tokenizer.ggml.padding_token_id"),
        "add_bos_token": metadata.get("tokenizer.ggml.add_bos_token"),
        "add_eos_token": metadata.get("tokenizer.ggml.add_eos_token"),
        "add_space_prefix": metadata.get("tokenizer.ggml.add_space_prefix"),
    }


def verify_tokenizer_document(document: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    vocab = document["vocab"]
    merges = document["merges"]
    token_types = document.get("token_type", [])
    if document.get("vocab_size") != len(vocab):
        problems.append("vocab_size does not match vocab length")
    if token_types and len(token_types) != len(vocab):
        problems.append("token_type length != vocab length")
    duplicates = len(vocab) - len(set(vocab))
    if duplicates:
        problems.append(f"vocab has {duplicates} duplicate token strings")

    tokenizer = GPT2Tokenizer(vocab, merges, token_types, pre=document.get("pre"))
    for prompt in SAMPLE_PROMPTS:
        ids = tokenizer.encode(prompt)
        decoded = tokenizer.decode(ids)
        if decoded != prompt:
            problems.append(f"round-trip failed for {prompt!r}: got {decoded!r} via ids {ids}")
        if not ids:
            problems.append(f"encode returned no ids for {prompt!r}")
    return problems


# ---------------------------------------------------------------------------
# Pack / verify
# ---------------------------------------------------------------------------


def copy_range(source: BinaryIO, dest: BinaryIO, offset: int, size: int,
               digest: "hashlib._Hash", chunk_size: int = 4 * 1024 * 1024) -> None:
    source.seek(offset)
    remaining = size
    while remaining > 0:
        chunk = source.read(min(chunk_size, remaining))
        if not chunk:
            raise IOError(f"Unexpected EOF reading {size} bytes at offset {offset}")
        dest.write(chunk)
        digest.update(chunk)
        remaining -= len(chunk)


def pack_model(model_path: Path, out_dir: Path) -> Dict[str, Any]:
    model = read_gguf(model_path)
    source_sha = sha256_file(model_path)
    config = build_config(model, source_sha)
    tokenizer_doc = build_tokenizer_document(model)

    tokenizer_problems = verify_tokenizer_document(tokenizer_doc)
    if tokenizer_problems:
        raise GGUFError("Tokenizer verification failed: " + "; ".join(tokenizer_problems))

    out_dir.mkdir(parents=True, exist_ok=True)
    pocket_path = out_dir / "pocket.bin"

    total_bytes = 0
    bin_digest = hashlib.sha256()
    manifest = config["weights"]["tensors"]
    entry_by_name = {entry["name"]: entry for entry in manifest}

    with model_path.open("rb") as source, pocket_path.open("wb") as dest:
        for tensor in model.tensors:
            padding = align_up(total_bytes, POCKET_ALIGNMENT) - total_bytes
            if padding:
                dest.write(b"\x00" * padding)
                bin_digest.update(b"\x00" * padding)
                total_bytes += padding
            entry = entry_by_name[tensor.name]
            entry["offset"] = total_bytes
            copy_range(source, dest, model.data_offset + tensor.offset, tensor.nbytes, bin_digest)
            total_bytes += tensor.nbytes

    config["weights"]["total_bytes"] = total_bytes
    config["weights"]["sha256"] = bin_digest.hexdigest()
    config["weights"]["tensor_count"] = len(manifest)
    config["weights"]["type_distribution"] = summarize_type_distribution(model.tensors)

    config_path = out_dir / "config.json"
    tokenizer_path = out_dir / "tokenizer.json"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tokenizer_path.write_text(
        json.dumps(tokenizer_doc, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    verification = verify_packed(model_path, out_dir)

    stats = {
        "config": {
            "path": str(config_path),
            "bytes": config_path.stat().st_size,
            "sha256": sha256_file(config_path),
        },
        "tokenizer": {
            "path": str(tokenizer_path),
            "bytes": tokenizer_path.stat().st_size,
            "sha256": sha256_file(tokenizer_path),
        },
        "pocket": {
            "path": str(pocket_path),
            "bytes": total_bytes,
            "sha256": config["weights"]["sha256"],
            "tensor_count": len(manifest),
            "alignment": POCKET_ALIGNMENT,
        },
        "verification": verification,
        "config_document": config,
    }
    return stats


def verify_packed(model_path: Path, out_dir: Path) -> Dict[str, Any]:
    config_path = out_dir / "config.json"
    tokenizer_path = out_dir / "tokenizer.json"
    pocket_path = out_dir / "pocket.bin"
    for required in (config_path, tokenizer_path, pocket_path):
        if not required.exists():
            raise GGUFError(f"Missing packed artifact: {required}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer_doc = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    model = read_gguf(model_path)

    problems: List[str] = []

    # 1. Source identity.
    source_sha = sha256_file(model_path)
    if config.get("source", {}).get("sha256") != source_sha:
        problems.append("config source sha256 does not match GGUF file")
    if config.get("source", {}).get("size_bytes") != model.file_size:
        problems.append("config source size_bytes does not match GGUF file")

    # 2. Tokenizer checks.
    problems.extend(verify_tokenizer_document(tokenizer_doc))

    # 3. Weight blob checks.
    weights = config.get("weights", {})
    manifest = weights.get("tensors", [])
    pocket_size = pocket_path.stat().st_size
    if pocket_size != weights.get("total_bytes"):
        problems.append(f"pocket.bin size {pocket_size} != config total_bytes {weights.get('total_bytes')}")
    if len(manifest) != len(model.tensors):
        problems.append(f"manifest has {len(manifest)} tensors, GGUF has {len(model.tensors)}")

    tensor_by_name = {tensor.name: tensor for tensor in model.tensors}
    manifest_by_name = {entry["name"]: entry for entry in manifest}
    missing = sorted(set(tensor_by_name) - set(manifest_by_name))
    extra = sorted(set(manifest_by_name) - set(tensor_by_name))
    if missing:
        problems.append(f"tensors missing from manifest: {missing[:8]}")
    if extra:
        problems.append(f"manifest tensors not in GGUF: {extra[:8]}")

    # Check no overlaps in pocket.bin and alignment.
    ordered_entries = sorted(manifest, key=lambda entry: entry["offset"])
    cursor = 0
    alignment = weights.get("alignment", POCKET_ALIGNMENT)
    for entry in ordered_entries:
        if entry["offset"] % alignment != 0:
            problems.append(f"tensor {entry['name']} offset {entry['offset']} not aligned to {alignment}")
        if entry["offset"] < cursor:
            problems.append(f"tensor {entry['name']} overlaps previous tensor in pocket.bin")
        if entry["offset"] + entry["nbytes"] > pocket_size:
            problems.append(f"tensor {entry['name']} extends past end of pocket.bin")
        cursor = entry["offset"] + entry["nbytes"]

    # Compare every tensor byte-for-byte against source GGUF.
    with model_path.open("rb") as source, pocket_path.open("rb") as pocket:
        source_digest = hashlib.sha256()
        pocket_digest = hashlib.sha256()
        while True:
            chunk = pocket.read(4 * 1024 * 1024)
            if not chunk:
                break
            pocket_digest.update(chunk)
        if pocket_digest.hexdigest() != weights.get("sha256"):
            problems.append("pocket.bin sha256 does not match config weights.sha256")

        for name in sorted(tensor_by_name):
            tensor = tensor_by_name[name]
            entry = manifest_by_name.get(name)
            if entry is None:
                continue
            expected_entry = tensor.manifest_entry()
            for key in (
                "nbytes", "dims", "shape", "type", "type_id", "block_elems",
                "type_size", "blocks_per_row", "row_bytes", "n_rows", "n_elements",
            ):
                if entry.get(key) != expected_entry.get(key):
                    problems.append(f"tensor {name} manifest field {key} mismatch")
            if entry["nbytes"] != tensor.nbytes:
                continue
            pocket_hash = sha256_slice(pocket, entry["offset"], entry["nbytes"])
            source_hash = sha256_slice(source, model.data_offset + tensor.offset, tensor.nbytes)
            if pocket_hash != source_hash:
                problems.append(f"tensor {name} bytes differ between GGUF and pocket.bin")

    # 4. Architecture shape consistency checks.
    n_layers = config.get("n_layers")
    dim = config.get("dim")
    vocab_size = config.get("vocab_size")
    for entry in manifest:
        role = entry.get("role")
        dims = entry.get("dims")
        if role in ("token_embd", "output") and dims and dims != [dim, vocab_size]:
            problems.append(f"unexpected dims for {entry['name']}: {dims} vs [{dim}, {vocab_size}]")

    if problems:
        raise GGUFError("Verification failed:\n  - " + "\n  - ".join(problems))

    return {
        "ok": True,
        "tensors_verified": len(manifest),
        "tokenizer_round_trips": len(SAMPLE_PROMPTS),
        "pocket_sha256": weights.get("sha256"),
        "pocket_bytes": pocket_size,
    }


def print_pack_stats(model_path: Path, out_dir: Path, stats: Dict[str, Any]) -> None:
    config = stats["config_document"]
    weights = config["weights"]

    print("=" * 78)
    print("POCKET SLICE 1 PACK COMPLETE")
    print("=" * 78)
    print(f"Source GGUF       : {model_path} ({config['source']['size_bytes']:,} bytes)")
    print(f"Source SHA-256    : {config['source']['sha256']}")
    print(f"GGUF file type    : {config['source']['gguf_file_type_name']} (id {config['source']['gguf_file_type']})")
    print(f"GGUF version      : {config['source']['gguf_version']}")
    print(f"Tensor count      : {len(weights['tensors'])}")
    print("\n--- Architecture (config.json) ---")
    for key in (
        "model_name", "architecture", "n_layers", "dim", "n_heads", "n_kv_heads",
        "n_kv_heads_per_layer", "head_dim", "hidden_dim", "vocab_size", "rope_theta",
        "rope_dim", "norm_eps", "context_length", "tied_embeddings", "bos_token_id",
        "eos_token_id", "tokenizer_model", "tokenizer_pre",
    ):
        print(f"  {key:<24}: {config.get(key)!r}")
    print(f"  special_tokens          : {config['tokenizer']['special_tokens']}")

    print("\n--- Output artifacts ---")
    for label in ("config", "tokenizer", "pocket"):
        item = stats[label]
        print(f"  {item['path']}")
        print(f"    bytes : {item['bytes']:,}")
        print(f"    sha256: {item['sha256']}")
    print(f"  pocket alignment : {stats['pocket']['alignment']} bytes")
    print(f"  pocket tensors   : {stats['pocket']['tensor_count']}")

    print("\n--- Quantization types in pocket.bin ---")
    rows = []
    for entry in weights["type_distribution"]:
        rows.append(
            [
                entry["type"],
                str(entry["type_id"]),
                f"{entry['block_elems']}x{entry['type_size']}B",
                str(entry["tensor_count"]),
                f"{entry['parameter_elements']:,}",
                f"{entry['bytes']:,}",
                f"{entry['share_of_parameters'] * 100:.2f}%",
            ]
        )
    print(format_table(rows, ["type", "id", "block", "tensors", "elements", "bytes", "params%"]))

    print("\n--- Verification ---")
    print(json.dumps(stats["verification"], indent=2, ensure_ascii=False))


def cmd_inspect(args: argparse.Namespace) -> int:
    model = read_gguf(Path(args.model))
    summary = print_inspection(model)
    print("\n--- Source checksums ---")
    print(f"  file   : {model.path}")
    print(f"  size   : {model.file_size:,} bytes")
    print(f"  sha256 : {sha256_file(model.path)}")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"  summary written to {args.json}")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    out_dir = Path(args.out_dir)
    stats = pack_model(model_path, out_dir)
    print_pack_stats(model_path, out_dir, stats)
    if not args.no_inspect:
        print()
        print_inspection(read_gguf(model_path))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    result = verify_packed(Path(args.model), Path(args.out_dir))
    print(json.dumps(result, indent=2))
    print("VERIFY OK: packed artifacts match the source GGUF byte-for-byte")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="POCKET Slice 1 GGUF inspector and packer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect GGUF metadata, tensors and quant types")
    inspect_parser.add_argument("model", help="Path to the GGUF file")
    inspect_parser.add_argument("--json", help="Optional path to write a JSON inspection summary")
    inspect_parser.set_defaults(func=cmd_inspect)

    pack_parser = subparsers.add_parser("pack", help="Export config.json, tokenizer.json and pocket.bin")
    pack_parser.add_argument("model", help="Path to the GGUF file")
    pack_parser.add_argument("--out-dir", default="artifacts", help="Output directory (default: artifacts)")
    pack_parser.add_argument("--no-inspect", action="store_true", help="Skip printing the full inspection report")
    pack_parser.set_defaults(func=cmd_pack)

    verify_parser = subparsers.add_parser("verify", help="Verify packed artifacts against the source GGUF")
    verify_parser.add_argument("model", help="Path to the source GGUF file")
    verify_parser.add_argument("--out-dir", default="artifacts", help="Artifacts directory (default: artifacts)")
    verify_parser.set_defaults(func=cmd_verify)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except GGUFError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
