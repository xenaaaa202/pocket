#!/usr/bin/env python3
"""Generate deterministic scalar quantization test fixtures for Slice 2.

Writes src/quant_fixtures.h containing synthetic Q8_0, Q5_0, Q4_K, Q6_K and
F32 blocks plus expected dequantized vectors and dot products. Reference math
follows the GGML block layouts (ggml-quants.c / ggml-common.h).

Usage:
  python3 scripts/gen_quant_fixtures.py -o src/quant_fixtures.h
"""

from __future__ import annotations

import argparse
import math
import random
import struct
from pathlib import Path
from typing import List


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def half_bytes(value: float) -> bytes:
    return struct.pack("<e", value)


def c_float(value: float) -> str:
    text = f"{value:.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text + "f"


def c_bytes(data: bytes) -> List[str]:
    values = [f"0x{b:02x}" for b in data]
    lines = []
    for index in range(0, len(values), 12):
        lines.append("    " + ", ".join(values[index:index + 12]) + ",")
    return lines


def c_floats(values: List[float], per_line: int = 6) -> List[str]:
    lines = []
    for index in range(0, len(values), per_line):
        lines.append("    " + ", ".join(c_float(v) for v in values[index:index + per_line]) + ",")
    return lines


def make_x(n: int) -> List[float]:
    # Deterministic, varied, full-range inputs; rounded to float32.
    return [f32(math.sin(0.37 * i + 0.1) * 0.5 + 0.25 - 0.01 * (i % 7)) for i in range(n)]


def dequant_q8_0(block: bytes) -> List[float]:
    d = struct.unpack("<e", block[0:2])[0]
    qs = struct.unpack("<32b", block[2:34])
    return [f32(q * d) for q in qs]


def dequant_q5_0(block: bytes) -> List[float]:
    d = struct.unpack("<e", block[0:2])[0]
    qh = struct.unpack("<I", block[2:6])[0]
    qs = block[6:22]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> (j + 0)) << 4) & 0x10
        xh1 = ((qh >> (j + 12))) & 0x10
        q0 = ((qs[j] & 0x0F) | xh0) - 16
        q1 = ((qs[j] >> 4) | xh1) - 16
        out[j] = f32(q0 * d)
        out[j + 16] = f32(q1 * d)
    return out


def get_scale_min_k4(j: int, q: bytes):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4)
    return d, m


def dequant_q4_K(block: bytes) -> List[float]:
    d = struct.unpack("<e", block[0:2])[0]
    dmin = struct.unpack("<e", block[2:4])[0]
    scales = block[4:16]
    qs = block[16:144]
    out: List[float] = []
    qpos = 0
    is_index = 0
    for _j in range(0, 256, 64):
        sc1, m1 = get_scale_min_k4(is_index + 0, scales)
        sc2, m2 = get_scale_min_k4(is_index + 1, scales)
        d1, min1 = d * sc1, dmin * m1
        d2, min2 = d * sc2, dmin * m2
        for l in range(32):
            out.append(f32(d1 * (qs[qpos + l] & 0x0F) - min1))
        for l in range(32):
            out.append(f32(d2 * (qs[qpos + l] >> 4) - min2))
        qpos += 32
        is_index += 2
    return out


def dequant_q6_K(block: bytes) -> List[float]:
    ql = block[0:128]
    qh = block[128:192]
    scales = struct.unpack("<16b", block[192:208])
    d = struct.unpack("<e", block[208:210])[0]
    out = [0.0] * 256
    ypos = 0
    ql_base = 0
    qh_base = 0
    sc_base = 0
    for _n in range(0, 256, 128):
        for l in range(32):
            is_index = l // 16
            q1 = ((ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32
            out[ypos + l + 0] = f32(d * scales[sc_base + is_index + 0] * q1)
            out[ypos + l + 32] = f32(d * scales[sc_base + is_index + 2] * q2)
            out[ypos + l + 64] = f32(d * scales[sc_base + is_index + 4] * q3)
            out[ypos + l + 96] = f32(d * scales[sc_base + is_index + 6] * q4)
        ypos += 128
        ql_base += 64
        qh_base += 32
        sc_base += 8
    return out


def make_fixtures():
    rng = random.Random(0x50C4E7)
    fixtures = {}

    # Q8_0: d=0.5, 32 signed bytes.
    block = half_bytes(0.5) + struct.pack("<32b", *[rng.randint(-127, 127) for _ in range(32)])
    fixtures["Q8_0"] = (block, dequant_q8_0(block))

    # Q5_0: d=0.25, qh 4 bytes, qs 16 bytes.
    block = half_bytes(0.25) + bytes(rng.randint(0, 255) for _ in range(4)) + bytes(
        rng.randint(0, 255) for _ in range(16)
    )
    fixtures["Q5_0"] = (block, dequant_q5_0(block))

    # Q4_K: d=0.5, dmin=0.25, scales 12 bytes, qs 128 bytes.
    block = half_bytes(0.5) + half_bytes(0.25) + bytes(rng.randint(0, 255) for _ in range(12)) + bytes(
        rng.randint(0, 255) for _ in range(128)
    )
    fixtures["Q4_K"] = (block, dequant_q4_K(block))

    # Q6_K: ql 128 bytes, qh 64 bytes, scales 16 int8, d=0.5.
    block = (
        bytes(rng.randint(0, 255) for _ in range(128))
        + bytes(rng.randint(0, 255) for _ in range(64))
        + struct.pack("<16b", *[rng.randint(-64, 63) for _ in range(16)])
        + half_bytes(0.5)
    )
    fixtures["Q6_K"] = (block, dequant_q6_K(block))

    # F32: 8 element row.
    f32_values = [f32(rng.uniform(-2.0, 2.0)) for _ in range(8)]
    fixtures["F32"] = (struct.pack("<8f", *f32_values), f32_values)

    return fixtures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("src/quant_fixtures.h"))
    args = parser.parse_args()

    fixtures = make_fixtures()
    lines: List[str] = []
    lines.append("/* Auto-generated by scripts/gen_quant_fixtures.py. Do not edit by hand. */")
    lines.append("#ifndef POCKET_QUANT_FIXTURES_H")
    lines.append("#define POCKET_QUANT_FIXTURES_H")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")

    for name, (block, expected) in fixtures.items():
        n = len(expected)
        x = make_x(n)
        dot = sum(float(e) * float(xv) for e, xv in zip(expected, x))
        dot_f32 = f32(dot)
        lines.append(f"#define POCKET_FIXTURE_{name}_ELEMS {n}")
        lines.append(f"#define POCKET_FIXTURE_{name}_NBYTES {len(block)}")
        lines.append(f"static const uint8_t POCKET_FIXTURE_{name}_BYTES[{len(block)}] = {{")
        lines.extend(c_bytes(block))
        lines.append("};")
        lines.append(f"static const float POCKET_FIXTURE_{name}_X[{n}] = {{")
        lines.extend(c_floats(x))
        lines.append("};")
        lines.append(f"static const float POCKET_FIXTURE_{name}_EXPECTED[{n}] = {{")
        lines.extend(c_floats(expected))
        lines.append("};")
        lines.append(f"#define POCKET_FIXTURE_{name}_DOT {c_float(dot_f32)}")
        lines.append("")
        print(f"{name}: block {len(block)} B, elements {n}, expected dot {dot_f32:.9g}")

    lines.append("#endif /* POCKET_QUANT_FIXTURES_H */")
    lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.output} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
