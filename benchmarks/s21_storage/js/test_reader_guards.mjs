// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//
// Negative checks for the JavaScript reference reader: CRC-valid mutations
// must be refused by the same policy the Python reader enforces.
//
//   node benchmarks/s21_storage/js/test_reader_guards.mjs
//
// Covered: header/trailer/footer checksums, header and footer
// metadata_version, min_reader, required_features. Each case is one mutation
// of a golden file; the harness recomputes every checksum it invalidates, so
// the reader has to refuse on SEMANTICS, not on a stale CRC.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { crc32, openNfs } from "./nfs_reader.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FILE = path.join(HERE, "golden", "sample-fast.nfs");
const BASE = new Uint8Array(fs.readFileSync(FILE));
const TRAILER_LEN = 32;
const HEADER_LEN = 64;

function clone() {
  return Uint8Array.from(BASE);
}

// Rewrite the footer JSON (sample-fast has an uncompressed footer), then fix
// the trailer, header footer fields and both CRCs.
function rewriteFooter(mutateMeta) {
  const out = clone();
  const dv = new DataView(out.buffer);
  const footerOffset = Number(dv.getBigUint64(20, true));
  const footerStored = Number(dv.getBigUint64(28, true));
  if (dv.getUint8(12) !== 0) throw new Error("guard test needs an uncompressed footer");
  const meta = JSON.parse(new TextDecoder().decode(
    out.subarray(footerOffset, footerOffset + footerStored)));
  mutateMeta(meta);
  const raw = new TextEncoder().encode(JSON.stringify(meta));
  const file = new Uint8Array(footerOffset + raw.length + TRAILER_LEN);
  file.set(out.subarray(0, footerOffset), 0);
  file.set(raw, footerOffset);
  const t = new DataView(file.buffer, footerOffset + raw.length, TRAILER_LEN);
  file.set([0x4e, 0x46, 0x53, 0x31, 0x45, 0x4e, 0x44, 0x0a], footerOffset + raw.length);
  t.setBigUint64(8, BigInt(footerOffset), true);
  t.setBigUint64(16, BigInt(raw.length), true);
  t.setUint32(24, crc32(raw), true);
  t.setUint32(28, crc32(file.subarray(footerOffset + raw.length,
    footerOffset + raw.length + TRAILER_LEN - 4)), true);
  const h = new DataView(file.buffer, 0, HEADER_LEN);
  h.setBigUint64(28, BigInt(raw.length), true);
  h.setBigUint64(36, BigInt(raw.length), true);
  h.setUint32(44, crc32(raw), true);
  h.setUint32(60, crc32(file.subarray(0, HEADER_LEN - 4)), true);
  return file;
}

// Mutate header fields only, then fix the header CRC (footer untouched).
function rewriteHeader(mutate) {
  const out = clone();
  const dv = new DataView(out.buffer);
  mutate(dv, out);
  dv.setUint32(60, crc32(out.subarray(0, HEADER_LEN - 4)), true);
  return out;
}

const cases = [
  ["header-magic", () => {
    const b = clone();
    b[3] = 0x32; // second identity byte flipped: "NFS1" is the only magic
    return b;
  }, /bad header magic/],
  ["header-major", () => rewriteHeader((dv) => {
    dv.setUint16(8, 2, true); // a future major must be refused by number
  }), /major 2 unsupported/],
  ["footer-raw-limit", () => rewriteHeader((dv) => {
    dv.setBigUint64(36, 1n << 40n, true); // footer_raw
  }), /footer raw size/],
  ["footer-stored-limit", () => {
    const out = clone();
    const dv = new DataView(out.buffer);
    dv.setBigUint64(28, 1n << 40n, true); // header footer_stored
    const t = new DataView(out.buffer, out.length - TRAILER_LEN, TRAILER_LEN);
    t.setBigUint64(16, 1n << 40n, true); // trailer footer_stored
    t.setUint32(28, crc32(out.subarray(out.length - TRAILER_LEN,
      out.length - 4)), true);
    dv.setUint32(60, crc32(out.subarray(0, HEADER_LEN - 4)), true);
    return out;
  }, /footer stored size/],
  ["header-checksum", () => {
    const b = clone();
    b[20] ^= 0xff; // footer_offset byte, CRC left stale
    return b;
  }, /header checksum/],
  ["header-metadata-version", () => {
    const b = clone();
    const dv = new DataView(b.buffer);
    dv.setUint16(14, 2, true);
    dv.setUint32(60, crc32(b.subarray(0, 60)), true);
    return b;
  }, /metadata_version/],
  ["trailer-checksum", () => {
    const b = clone();
    b[b.length - 5] ^= 0xff; // inside the trailer CRC field
    return b;
  }, /trailer checksum/],
  ["footer-checksum", () => {
    const b = clone();
    const dv = new DataView(b.buffer);
    b[Number(dv.getBigUint64(20, true)) + 1] ^= 0xff;
    return b;
  }, /footer checksum/],
  ["footer-metadata-version", () => rewriteFooter((m) => { m.metadata_version = 2; }),
    /metadata_version/],
  ["format-version-major", () => rewriteFooter((m) => { m.format_version = [2, 0]; }),
    /format_version 2\.0 contradicts the header version 1\.0/],
  ["format-version-not-pair", () => rewriteFooter((m) => { m.format_version = [1]; }),
    /format_version is not \[major, minor\]/],
  ["format-version-not-numeric", () => rewriteFooter((m) => { m.format_version = ["1", 0]; }),
    /format_version is not \[major, minor\]/],
  ["min-reader-future", () => rewriteFooter((m) => { m.min_reader = [1, 9]; }),
    /requires reader/],
  ["min-reader-future-major", () => rewriteFooter((m) => { m.min_reader = [2, 0]; }),
    /requires format/],
  ["required-feature-unknown", () => rewriteFooter((m) => {
    m.required_features = ["a-feature-from-2030"];
  }), /requires features/],
];

let failed = 0;
const snap = await openNfs(BASE);
console.log(`PASS baseline: ${snap.columnNames().length} columns readable`);
for (const [name, make, want] of cases) {
  try {
    await openNfs(make());
    console.log(`FAIL ${name}: mutation was accepted`);
    failed++;
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    if (want.test(msg)) console.log(`PASS ${name}: ${msg}`);
    else { console.log(`FAIL ${name}: refused with ${msg}`); failed++; }
  }
}
if (failed) {
  console.log(`FAILED: ${failed} guard cases`);
  process.exit(1);
}
console.log("PASS: every CRC-valid mutation is refused by name");
