"""Convert a .tflite flatbuffer to a C header containing a uint8_t array.

Output is suitable for `#include` in tflite-micro firmware:

    extern const unsigned char g_siren_model[];
    extern const unsigned int  g_siren_model_len;
"""

from __future__ import annotations
import argparse
from pathlib import Path


def to_c_array(data: bytes, var_name: str, line_width: int = 12) -> str:
    lines = [
        "// Auto-generated. Do not edit.",
        "#pragma once",
        "",
        f"alignas(8) const unsigned char {var_name}[] = {{",
    ]
    for i in range(0, len(data), line_width):
        chunk = data[i : i + line_width]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append(f"const unsigned int {var_name}_len = {len(data)};")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tflite", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--var-name", default="g_siren_model")
    args = p.parse_args()

    data = args.tflite.read_bytes()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_c_array(data, args.var_name))
    print(f"wrote {args.out} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
