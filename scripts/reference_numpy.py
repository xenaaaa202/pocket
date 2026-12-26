#!/usr/bin/env python3
"""Independent float32 numpy reference for POCKET Slice 2 parity checks.

Reads the source GGUF with the third-party `gguf` package (for an independent
implementation of GGML dequantization) and runs the SmolLM2-135M Llama
forward pass in numpy float32. Greedy argmax decoding is used, matching
test_native.c. Prompt token IDs are parsed from src/test_prompts.h so both
implementations consume identical inputs.

This script is a development/verification tool, not part of the PWA runtime.
Run with:
  uv run --python 3.12 --with numpy --with gguf python scripts/reference_numpy.py \
      --gguf models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
      --config artifacts/config.json --tokenizer artifacts/tokenizer.json \
      --prompts src/test_prompts.h --out artifacts/reference_outputs.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List

import gguf
import numpy as np


def parse_prompts_header(path: Path) -> List[Dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    arrays = {}
    for match in re.finditer(
        r"static const int POCKET_TEST_PROMPT_(\d+)_IDS\[(\d+)\]\s*=\s*\{([^}]*)\};",
        text,
        re.S,
    ):
        index = int(match.group(1))
        count = int(match.group(2))
        ids = [int(v.strip()) for v in match.group(3).replace("\n", " ").split(",") if v.strip()]
        if len(ids) != count:
            raise SystemExit(f"prompt {index}: declared {count} ids, found {len(ids)}")
        arrays[index] = ids
    labels = {}
    for match in re.finditer(r'\{\s*"([^"]+)",\s*POCKET_TEST_PROMPT_(\d+)_IDS,\s*(\d+)\s*\}', text):
        labels[int(match.group(2))] = match.group(1)
    return [{"index": index, "label": labels.get(index, f"prompt {index}"), "ids": arrays[index]} for index in sorted(arrays)]


class NumpyReference:
    def __init__(self, gguf_path: Path, config: dict):
        self.config = config
        self.n_layers = int(config["n_layers"])
        self.dim = int(config["dim"])
        self.n_heads = int(config["n_heads"])
        self.n_kv_heads = int(config["n_kv_heads"])
        self.head_dim = int(config["head_dim"])
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.hidden_dim = int(config["hidden_dim"])
        self.vocab_size = int(config["vocab_size"])
        self.norm_eps = float(config["norm_eps"])
        self.rope_theta = float(config["rope_theta"])
        self.max_seq = 256

        reader = gguf.GGUFReader(str(gguf_path))
        self.tensors: Dict[str, np.ndarray] = {}
        for tensor in reader.tensors:
            array = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
            self.tensors[tensor.name] = np.ascontiguousarray(array, dtype=np.float32)

        # Match the float32 RoPE inverse frequency table generated for C.
        self.inv_freq = np.array(
            [float(np.float32(self.rope_theta ** (-2.0 * i / self.head_dim))) for i in range(self.head_dim // 2)],
            dtype=np.float32,
        )
        self.attn_scale = np.float32(1.0 / math.sqrt(self.head_dim))
        self.kv_k = np.zeros((self.n_layers, self.max_seq, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self.kv_v = np.zeros((self.n_layers, self.max_seq, self.n_kv_heads, self.head_dim), dtype=np.float32)

    def reset_kv(self) -> None:
        self.kv_k.fill(0.0)
        self.kv_v.fill(0.0)

    @staticmethod
    def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        mean = np.mean(x.astype(np.float32) * x.astype(np.float32), dtype=np.float32)
        inv = np.float32(1.0) / np.sqrt(mean + np.float32(eps))
        return (x * inv) * weight

    def rope(self, vec: np.ndarray, pos: int) -> np.ndarray:
        # vec shape: (heads, head_dim). GGUF/llama.cpp LLAMA_ROPE_TYPE_NORMAL
        # pairs consecutive channels: (2*i, 2*i+1) with inverse frequency i.
        # (The GGUF conversion already permutes Q/K rows out of HF's
        # half-split rotate_half layout into this adjacent-pair layout.)
        angles = (np.float32(pos) * self.inv_freq).astype(np.float32)
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        x0 = vec[:, 0::2]
        x1 = vec[:, 1::2]
        out = np.empty_like(vec)
        out[:, 0::2] = x0 * cos - x1 * sin
        out[:, 1::2] = x0 * sin + x1 * cos
        return out.astype(np.float32)

    def eval_token(self, token_id: int, pos: int) -> np.ndarray:
        t = self.tensors
        x = t["token_embd.weight"][token_id].copy()  # (dim,)
        for layer in range(self.n_layers):
            prefix = f"blk.{layer}."
            xb = self.rms_norm(x, t[prefix + "attn_norm.weight"], self.norm_eps)
            q = (t[prefix + "attn_q.weight"] @ xb).astype(np.float32)
            k = (t[prefix + "attn_k.weight"] @ xb).astype(np.float32)
            v = (t[prefix + "attn_v.weight"] @ xb).astype(np.float32)

            q = self.rope(q.reshape(self.n_heads, self.head_dim), pos)
            k = self.rope(k.reshape(self.n_kv_heads, self.head_dim), pos)
            v = v.reshape(self.n_kv_heads, self.head_dim)

            self.kv_k[layer, pos] = k
            self.kv_v[layer, pos] = v

            group = self.n_heads // self.n_kv_heads
            attn_out = np.empty(self.dim, dtype=np.float32)
            keys = self.kv_k[layer, :pos + 1]  # (pos+1, kv_heads, head_dim)
            values = self.kv_v[layer, :pos + 1]
            for head in range(self.n_heads):
                kv_head = head // group
                scores = np.einsum("d,td->t", q[head], keys[:, kv_head, :], optimize=False) * self.attn_scale
                scores = scores.astype(np.float32)
                scores_max = np.max(scores)
                weights = np.exp(scores - scores_max).astype(np.float32)
                weights = weights / np.sum(weights, dtype=np.float32)
                head_out = np.einsum("t,td->d", weights, values[:, kv_head, :], optimize=False)
                attn_out[head * self.head_dim:(head + 1) * self.head_dim] = head_out.astype(np.float32)

            x = x + (t[prefix + "attn_output.weight"] @ attn_out).astype(np.float32)
            xb = self.rms_norm(x, t[prefix + "ffn_norm.weight"], self.norm_eps)
            gate = (t[prefix + "ffn_gate.weight"] @ xb).astype(np.float32)
            up = (t[prefix + "ffn_up.weight"] @ xb).astype(np.float32)
            # silu(gate) * up
            sig = (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate).astype(np.float32))).astype(np.float32)
            h = (gate * sig * up).astype(np.float32)
            x = x + (t[prefix + "ffn_down.weight"] @ h).astype(np.float32)

        xb = self.rms_norm(x, t["output_norm.weight"], self.norm_eps)
        logits = (t["token_embd.weight"] @ xb).astype(np.float32)
        return logits

    def run_prompt(self, prompt_ids: List[int], n_generate: int = 16) -> Dict[str, object]:
        self.reset_kv()
        logits = None
        for pos, token_id in enumerate(prompt_ids):
            logits = self.eval_token(token_id, pos)
        first_top = np.argsort(logits)[::-1][:5]
        first_top_logits = [float(logits[i]) for i in first_top]
        generated: List[int] = []
        pos = len(prompt_ids)
        for _ in range(n_generate):
            next_id = int(np.argmax(logits))
            generated.append(next_id)
            logits = self.eval_token(next_id, pos)
            pos += 1
        return {
            "prompt_ids": list(prompt_ids),
            "generated_ids": generated,
            "first_top5_ids": [int(i) for i in first_top],
            "first_top5_logits": first_top_logits,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    prompts = parse_prompts_header(args.prompts)
    model = NumpyReference(args.gguf, config)
    results = []
    for prompt in prompts:
        print(f"Running reference prompt {prompt['index']}: {prompt['label']!r} ({len(prompt['ids'])} prompt tokens)", flush=True)
        result = model.run_prompt(prompt["ids"], n_generate=16)
        result["index"] = prompt["index"]
        result["label"] = prompt["label"]
        results.append(result)
        print("  generated:", result["generated_ids"], flush=True)
        print("  top5 first:", list(zip(result["first_top5_ids"], [round(v, 4) for v in result["first_top5_logits"]])), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"prompts": results}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
