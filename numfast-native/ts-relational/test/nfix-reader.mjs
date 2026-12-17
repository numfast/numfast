// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// NFIX v1 reader - the Node side of test/nfix.py. Same bytes, same schema:
// values are exact (int64 via BigInt, floats as IEEE bit patterns), NULL lives
// in the validity sidecar.

const MAGIC = "NFIX";
const DTYPE_CODES = ["int32", "int64", "float32", "float64", "bool", "text", "timestamp"];
const WIDTH = { int32: 4, int64: 8, float32: 4, float64: 8, bool: 1, text: 4, timestamp: 8 };
const OPS = [
  "identity", "map_scalar", "map_array", "compare_scalar", "compare_array",
  "mask", "where", "filter", "gather", "sort", "cumsum", "shift", "slice",
  "reduce", "group", "join", "lookup", "rolling", "text", "unique", "isin",
  "is_null", "cast", "datetime",
];

export function readNFix(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== MAGIC) {
    throw new Error("NFIX: bad magic");
  }
  let at = 4;
  const u8 = () => bytes[at++];
  const u16 = () => { const v = dv.getUint16(at, true); at += 2; return v; };
  const u32 = () => { const v = dv.getUint32(at, true); at += 4; return v; };
  const version = u16();
  if (version !== 1) throw new Error(`NFIX: unsupported version ${version}`);
  if (u8() !== 1) throw new Error("NFIX: only little-endian is defined");
  u8(); // reserved
  const nIn = u16();
  const nOut = u16();
  const opId = u32();
  const plen = u32();
  const params = JSON.parse(new TextDecoder().decode(bytes.subarray(at, at + plen)));
  at += plen;

  function column() {
    const nameLen = u16();
    const name = new TextDecoder().decode(bytes.subarray(at, at + nameLen));
    at += nameLen;
    const dtype = DTYPE_CODES[u8()];
    const rows = u32();
    const hasValid = u8();
    let validity = null;
    if (hasValid) { validity = bytes.slice(at, at + rows); at += rows; }
    const values = new Array(rows);
    for (let i = 0; i < rows; i++) {
      switch (dtype) {
        case "int32": case "text": values[i] = dv.getInt32(at, true); at += 4; break;
        case "int64": case "timestamp":
          values[i] = dv.getBigInt64(at, true); at += 8; break;
        case "float32": values[i] = dv.getFloat32(at, true); at += 4; break;
        case "float64": values[i] = dv.getFloat64(at, true); at += 8; break;
        default: values[i] = bytes[at++]; // bool
      }
    }
    let dictionary = null;
    if (dtype === "text") {
      const n = u32();
      dictionary = [];
      for (let i = 0; i < n; i++) {
        const len = u16();
        dictionary.push(new TextDecoder().decode(bytes.subarray(at, at + len)));
        at += len;
      }
    }
    return { name, dtype, values, validity, dictionary };
  }

  const inputs = Array.from({ length: nIn }, column);
  const outputs = Array.from({ length: nOut }, column);
  if (at !== bytes.length) throw new Error(`NFIX: ${bytes.length - at} trailing bytes`);
  return { op: OPS[opId], params, inputs, outputs };
}
