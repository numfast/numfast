# rolling_proof - executable proof for the Rust Window kernels

Why WASM: native Windows `cargo test` is BLOCKED in the reference environment
(the zig linker shim cannot resolve msvcrt for the test executable). WASM + Node
executes the SAME kernel source, so this is a real execution of the algorithm,
but it is **not** a native Windows PASS and it proves nothing about native
performance.

Run:

```
python gen_include.py
rustc --target wasm32-unknown-unknown --crate-type=cdylib -O runner.rs -o runner.wasm
node run_tests.js
```

`gen_include.py` strips only inner doc comments (`//!`) from
`src/series/rolling.rs`; the executable code is identical. `runner.rs` contains
the scenarios and the independent oracles; each export returns 0 on success or
a positive failure code. `run_tests.js` runs every scenario and prints the
measured maximum ULP errors.

Native Windows linking remains a separate blocking issue.
