"""Regenerate rolling_for_wasm.rs from the kernel source.

`include!` cannot carry inner doc comments (`//!`), so this strips ONLY those
lines; the code that executes is byte-identical to the kernel source.
Run from this directory:  python gen_include.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" / "series" / "rolling.rs"  # tools/ -> numfast-native/
DST = HERE / "rolling_for_wasm.rs"

lines = SRC.read_text(encoding="utf-8").splitlines()
DST.write_text("\n".join(l for l in lines if not l.startswith("//!")),
               encoding="utf-8")
print(f"wrote {DST} from {SRC}")
