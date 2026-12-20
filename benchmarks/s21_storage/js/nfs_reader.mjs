// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
//
// NFS v1 reference reader for JavaScript (Node and browser).
//
// This is the independent implementation that proves the format is not a
// Python artifact: it reads the same bytes with no NumFast code, using only
// the published layout (little-endian header/trailer, JSON footer, pages).
// Supported codecs: none and zlib (Node `zlib`, browser `DecompressionStream`).
// Supported encodings: plain, bitmap, offsets, shuffled, constant, rle, delta.
// Zstandard pages are refused by name (the browser has no built-in zstd).
//
// Usage:
//   const { openNfs } = await import("./nfs_reader.mjs");
//   const snap = await openNfs(bytes);          // Uint8Array
//   snap.columns; snap.readColumn("v1"); snap.readBlock(0);

const MAGIC = [0x4e, 0x46, 0x53, 0x31, 0x0d, 0x0a, 0x1a, 0x0a];
const TRAILER_MAGIC = [0x4e, 0x46, 0x53, 0x31, 0x45, 0x4e, 0x44, 0x0a]; // NFS1END\n
const HEADER_LEN = 64;
const TRAILER_LEN = 32;
const METADATA_VERSION = 1;
// The footer is metadata: both its stored and its decompressed size are
// capped before the bytes are touched (same limits as the Python reader).
const MAX_FOOTER_STORED = 1 << 30;
const MAX_FOOTER_RAW = 1 << 30;
const KNOWN_FEATURES = new Set(["dictionary", "validity", "stream",
  "tensor", "timestamp"]);

const FIXED = {
  int8: Int8Array, int16: Int16Array, int32: Int32Array, int64: BigInt64Array,
  uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array,
  uint64: BigUint64Array, float32: Float32Array, float64: Float64Array,
};
const ITEMSIZE = {
  int8: 1, int16: 2, int32: 4, int64: 8, uint8: 1, uint16: 2, uint32: 4,
  uint64: 8, float32: 4, float64: 8,
};

function checkMagic(u8, off, want, what) {
  for (let i = 0; i < want.length; i++) {
    if (u8[off + i] !== want[i]) throw new Error(`nfs: bad ${what} magic`);
  }
}

let CRC_TABLE = null;
export function crc32(u8) {
  if (CRC_TABLE === null) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function inflate(u8, max) {
  // Node first; a browser falls through to DecompressionStream. `max` is a
  // hard output cap: a malformed stream is refused before it can grow.
  if (typeof process !== "undefined" && process.versions && process.versions.node) {
    const zlib = await import("node:zlib");
    try {
      return new Uint8Array(zlib.inflateSync(u8, { maxOutputLength: max }));
    } catch (e) {
      throw new Error(`nfs: zlib data expands beyond ${max} bytes (${e.message})`);
    }
  }
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("deflate");
    const stream = new Blob([u8]).stream().pipeThrough(ds);
    const reader = stream.getReader();
    const chunks = [];
    let total = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.length;
      if (total > max) {
        await reader.cancel();
        throw new Error(`nfs: zlib data expands beyond ${max} bytes`);
      }
      chunks.push(value);
    }
    const out = new Uint8Array(total);
    let at = 0;
    for (const c of chunks) { out.set(c, at); at += c.length; }
    return out;
  }
  throw new Error("nfs: no zlib decompressor in this runtime");
}

const LE = (() => {
  const b = new Uint8Array(new Uint32Array([1]).buffer);
  return b[0] === 1;
})();

function typed(ctor, u8, count) {
  const bytes = count * ctor.BYTES_PER_ELEMENT;
  if (u8.byteLength < bytes) {
    throw new Error(`nfs: ${u8.byteLength} bytes for ${count} values`);
  }
  if (u8.byteOffset % ctor.BYTES_PER_ELEMENT !== 0) {
    const copy = new Uint8Array(bytes);
    copy.set(u8.subarray(0, bytes));
    u8 = copy;
  }
  const view = new ctor(u8.buffer, u8.byteOffset, count);
  if (LE) return view;
  // Big-endian host: byteswap a copy (no mainstream JS runtime today).
  const out = new ctor(count);
  const src = new DataView(u8.buffer, u8.byteOffset, bytes);
  const sz = ctor.BYTES_PER_ELEMENT;
  for (let i = 0; i < count; i++) {
    let v = 0n;
    for (let b = 0; b < sz; b++) v |= BigInt(src.getUint8(i * sz + b)) << BigInt(8 * b);
    out[i] = ctor === BigInt64Array || ctor === BigUint64Array ? v : Number(v);
  }
  return out;
}

function unpackBitmap(u8, count) {
  const need = (count + 7) >> 3;
  if (u8.length < need) {
    throw new Error(`nfs: bitmap has ${u8.length} bytes, ${count} bits need ${need}`);
  }
  const out = new Uint8Array(count);
  for (let i = 0; i < count; i++) out[i] = (u8[i >> 3] >> (i & 7)) & 1;
  return out;
}

export async function openNfs(input) {
  const u8 = input instanceof Uint8Array ? input : new Uint8Array(input);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const size = u8.byteLength;
  if (size < HEADER_LEN + TRAILER_LEN) throw new Error("nfs: incomplete file");
  checkMagic(u8, 0, MAGIC, "header");
  if (crc32(u8.subarray(0, HEADER_LEN - 4)) !== dv.getUint32(60, true)) {
    throw new Error("nfs: header checksum");
  }
  const major = dv.getUint16(8, true);
  const minor = dv.getUint16(10, true);
  if (major !== 1) throw new Error(`nfs: major ${major} unsupported`);
  const footerCodec = dv.getUint8(12);
  const flags = dv.getUint8(13);
  if (flags & ~0x7) throw new Error(`nfs: unknown header flags 0x${flags.toString(16)}`);
  const metadataVersion = dv.getUint16(14, true);
  if (metadataVersion !== METADATA_VERSION) {
    throw new Error(`nfs: header metadata_version ${metadataVersion} unsupported`);
  }
  const footerOffset = Number(dv.getBigUint64(20, true));
  const footerStored = Number(dv.getBigUint64(28, true));
  const footerRaw = Number(dv.getBigUint64(36, true));
  const footerCrc = dv.getUint32(44, true);
  checkMagic(u8, size - TRAILER_LEN, TRAILER_MAGIC, "trailer");
  const tdv = new DataView(u8.buffer, u8.byteOffset + size - TRAILER_LEN,
    TRAILER_LEN);
  if (crc32(u8.subarray(size - TRAILER_LEN, size - 4)) !== tdv.getUint32(28, true)) {
    throw new Error("nfs: trailer checksum");
  }
  if (Number(tdv.getBigUint64(8, true)) !== footerOffset
      || Number(tdv.getBigUint64(16, true)) !== footerStored
      || tdv.getUint32(24, true) !== footerCrc) {
    throw new Error("nfs: header and trailer disagree on the footer");
  }
  // Untrusted header sizes: cap them before reading or inflating anything.
  if (footerStored > MAX_FOOTER_STORED) {
    throw new Error(`nfs: footer stored size ${footerStored} exceeds the `
      + `${MAX_FOOTER_STORED}-byte limit`);
  }
  if (footerRaw > MAX_FOOTER_RAW) {
    throw new Error(`nfs: footer raw size ${footerRaw} exceeds the `
      + `${MAX_FOOTER_RAW}-byte limit`);
  }
  if (footerOffset < HEADER_LEN) throw new Error("nfs: footer overlaps the header");
  if (footerOffset + footerStored + TRAILER_LEN !== size) {
    throw new Error("nfs: footer window does not end at the trailer");
  }
  let stored = u8.subarray(footerOffset, footerOffset + footerStored);
  if (crc32(stored) !== footerCrc) throw new Error("nfs: footer checksum");
  let raw;
  if (footerCodec === 0) raw = stored;
  else if (footerCodec === 1) raw = await inflate(stored, footerRaw + 1);
  else throw new Error(`nfs: footer codec ${footerCodec} unsupported here`);
  if (raw.length !== footerRaw) throw new Error("nfs: footer length");
  const meta = JSON.parse(new TextDecoder("utf-8").decode(raw));
  if (meta.format !== "nfs-v1") throw new Error("nfs: format name");
  if (meta.endianness !== "little") throw new Error("nfs: endianness");
  if (meta.metadata_version !== METADATA_VERSION) {
    throw new Error(`nfs: footer metadata_version ${meta.metadata_version} unsupported`);
  }
  // format_version is redundant with the header on purpose: validate it
  // instead of trusting it. A footer rewritten to a different major (with
  // every CRC recomputed) must be refused by name.
  const formatVersion = meta.format_version === undefined
    ? [major, minor] : meta.format_version;
  if (!Array.isArray(formatVersion) || formatVersion.length !== 2
      || formatVersion.some((x) => !Number.isInteger(x) || x < 0)) {
    throw new Error("nfs: format_version is not [major, minor]");
  }
  if (formatVersion[0] !== major) {
    throw new Error(`nfs: footer format_version ${formatVersion[0]}.${formatVersion[1]} `
      + `contradicts the header version ${major}.${minor}`);
  }
  const minReader = meta.min_reader === undefined ? [major, minor] : meta.min_reader;
  if (!Array.isArray(minReader) || minReader.length !== 2
      || minReader.some((x) => !Number.isInteger(x) || x < 0)) {
    throw new Error("nfs: min_reader is not [major, minor]");
  }
  if (minReader[0] !== major) {
    throw new Error(`nfs: file requires format ${minReader[0]}.${minReader[1]}, `
      + `this reader implements ${major}.${minor}`);
  }
  if (minReader[0] > major || (minReader[0] === major && minReader[1] > minor)) {
    throw new Error(`nfs: file requires reader ${minReader[0]}.${minReader[1]}, `
      + `this reader is ${major}.${minor}`);
  }
  if (minReader[0] !== formatVersion[0]
      || minReader[0] > formatVersion[0]
      || (minReader[0] === formatVersion[0] && minReader[1] > formatVersion[1])) {
    throw new Error(`nfs: min_reader ${minReader[0]}.${minReader[1]} contradicts `
      + `format_version ${formatVersion[0]}.${formatVersion[1]}`);
  }
  const required = meta.required_features || [];
  if (!Array.isArray(required)) throw new Error("nfs: required_features is not a list");
  const unknownFeatures = required.filter((f) => !KNOWN_FEATURES.has(f));
  if (unknownFeatures.length > 0) {
    throw new Error("nfs: file requires features this reader does not implement: "
      + unknownFeatures.join(", "));
  }

  const pages = meta.pages;
  const pageCache = new Map();

  async function pageRaw(pid) {
    if (pageCache.has(pid)) return pageCache.get(pid);
    const p = pages[pid];
    const off = p.offset;
    const len = p.stored_bytes;
    if (off < HEADER_LEN || off + len > footerOffset) {
      throw new Error(`nfs: page ${pid} window out of file`);
    }
    const bytes = u8.subarray(off, off + len);
    if (crc32(bytes) !== (p.crc32 >>> 0)) {
      throw new Error(`nfs: page ${pid} checksum`);
    }
    let out = bytes;
    if (p.codec === "none") {
      if (bytes.length !== p.raw_bytes) throw new Error("nfs: page length");
    } else if (p.codec === "zlib") {
      out = await inflate(bytes, p.raw_bytes + 1);
      if (out.length !== p.raw_bytes) throw new Error("nfs: page length");
    } else {
      throw new Error(`nfs: page ${pid} codec ${p.codec} is not supported `
        + "by this reader (use a zlib-compressed Compact file or the Fast profile)");
    }
    pageCache.set(pid, out);
    return out;
  }

  function fixedArray(buf, physical, count) {
    const ctor = FIXED[physical];
    if (!ctor) throw new Error(`nfs: ${physical} is not a fixed type`);
    const need = count * ITEMSIZE[physical];
    if (buf.length !== need) {
      throw new Error(`nfs: page has ${buf.length} bytes, ${count} ${physical} need ${need}`);
    }
    return typed(ctor, buf instanceof Uint8Array ? buf : new Uint8Array(buf), count);
  }

  async function decodeFixed(pid, physical, count) {
    const p = pages[pid];
    const raw = await pageRaw(pid);
    if (p.encoding === "plain") return fixedArray(raw, physical, count);
    if (p.encoding === "constant") {
      const one = fixedArray(raw, physical, 1);
      const ctor = FIXED[physical];
      const out = new ctor(count);
      out.fill(one[0]);
      return out;
    }
    if (p.encoding === "rle") {
      const sz = ITEMSIZE[physical];
      const nRuns = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(0, true);
      const vals = fixedArray(raw.subarray(4, 4 + nRuns * sz), physical, nRuns);
      const lens = typed(Uint32Array, raw.subarray(4 + nRuns * sz, 4 + nRuns * sz + nRuns * 4), nRuns);
      const ctor = FIXED[physical];
      const out = new ctor(count);
      let k = 0;
      for (let r = 0; r < nRuns; r++) for (let j = 0; j < lens[r]; j++) out[k++] = vals[r];
      if (k !== count) throw new Error("nfs: RLE count");
      return out;
    }
    if (p.encoding === "delta") {
      const sz = ITEMSIZE[physical];
      const first = fixedArray(raw.subarray(0, sz), physical, 1);
      const deltas = fixedArray(raw.subarray(sz), physical, count - 1);
      const ctor = FIXED[physical];
      const out = new ctor(count);
      if (count > 0) out[0] = first[0];
      if (ctor === BigInt64Array || ctor === BigUint64Array) {
        let acc = BigInt(first[0]);
        for (let i = 1; i < count; i++) { acc += BigInt(deltas[i - 1]); out[i] = acc; }
      } else {
        let acc = first[0];
        for (let i = 1; i < count; i++) { acc += deltas[i - 1]; out[i] = acc; }
      }
      return out;
    }
    if (p.encoding === "shuffled") {
      const sz = ITEMSIZE[physical];
      if (raw.length !== count * sz) throw new Error("nfs: shuffled length");
      const lanes = new Uint8Array(count * sz);
      for (let lane = 0; lane < sz; lane++) {
        for (let i = 0; i < count; i++) lanes[i * sz + lane] = raw[lane * count + i];
      }
      return fixedArray(lanes, physical, count);
    }
    throw new Error(`nfs: unknown fixed encoding ${p.encoding}`);
  }

  async function decodeBitmap(pid, count) {
    const raw = await pageRaw(pid);
    return unpackBitmap(raw, count);
  }

  async function dictionary(did) {
    const d = meta.dictionaries[did];
    if (d.value_type === "int64") {
      const raw = await pageRaw(d.values_page);
      return { valueType: "int64", values: fixedArray(raw, "int64", d.d) };
    }
    const offsRaw = await pageRaw(d.offsets_page);
    const offs = fixedArray(offsRaw, "int32", d.d + 1);
    const data = await pageRaw(d.data_page);
    const dec = new TextDecoder("utf-8");
    const values = [];
    for (let i = 0; i < d.d; i++) {
      values.push(dec.decode(data.subarray(offs[i], offs[i + 1])));
    }
    return { valueType: "utf8", values, offsets: offs, data };
  }

  const columnIndex = {};
  meta.schema.columns.forEach((c, i) => { columnIndex[c.name] = i; });
  const columns = meta.schema.columns.map((c) => c.name);

  async function readBlockColumn(block, j) {
    const col = meta.schema.columns[j];
    const ent = block.columns[j];
    if (!ent) return null;
    const rows = block.rows;
    const validity = ent.validity !== null && ent.validity !== undefined
      ? await decodeBitmap(ent.validity, rows)
      : (ent.null_count ? new Uint8Array(rows) : null);
    const rec = { name: col.name, logical: col.logical,
      physical: col.physical, validity, dictionary: null, values: null,
      unit: col.unit, timezone: col.timezone };
    const data = ent.data || [];
    if (col.logical === "text" && col.physical === "dictionary") {
      let codes = [];
      for (const pid of data) {
        codes.push(await decodeFixed(pid, col.code_type || "int32", pages[pid].count));
      }
      rec.values = concatTyped(codes, FIXED[col.code_type || "int32"]);
      if (ent.dictionary !== null && ent.dictionary !== undefined) {
        rec.dictionary = await dictionary(ent.dictionary);
      }
    } else if (col.logical === "text" || col.logical === "binary") {
      const out = [];
      for (let k = 0; k < data.length; k += 2) {
        const offs = await decodeFixed(data[k], col.offset_width === 8 ? "int64" : "int32", pages[data[k]].count);
        const bytes = await pageRaw(data[k + 1]);
        for (let i = 0; i + 1 < offs.length; i++) {
          const s = bytes.subarray(Number(offs[i]), Number(offs[i + 1]));
          out.push(col.logical === "text" ? new TextDecoder("utf-8").decode(s) : s);
        }
      }
      rec.values = out;
    } else if (col.logical === "bool") {
      const parts = [];
      for (const pid of data) parts.push(await decodeBitmap(pid, pages[pid].count));
      rec.values = concatU8(parts, rows);
    } else if (col.logical === "null") {
      rec.values = null;
    } else {
      const parts = [];
      for (const pid of data) {
        const p = pages[pid];
        parts.push(await decodeFixed(pid, p.physical, p.count));
      }
      rec.values = concatTyped(parts, FIXED[col.physical]);
    }
    return rec;
  }

  return {
    info: { format: meta.format, version: [major, minor],
      object: meta.object, profile: meta.profile, rowCount: meta.row_count,
      blockCount: meta.block_count, pageCount: pages.length,
      columns: meta.schema.columns },
    columns,
    columnNames: () => columns.slice(),
    blockCount: meta.block_count,
    rowCount: meta.row_count,
    async readBlock(i) {
      const block = meta.blocks[i];
      const out = {};
      for (let j = 0; j < meta.schema.columns.length; j++) {
        const rec = await readBlockColumn(block, j);
        if (rec) out[rec.name] = rec;
      }
      return out;
    },
    async readColumn(name) {
      const j = columnIndex[name];
      if (j === undefined) throw new Error(`nfs: no column ${name}`);
      const parts = [];
      for (const block of meta.blocks) {
        const rec = await readBlockColumn(block, j);
        if (rec) parts.push(rec);
      }
      if (parts.length === 1) return parts[0];
      return mergeRecords(parts);
    },
    async readTable() {
      const out = {};
      for (const name of columns) out[name] = await this.readColumn(name);
      return out;
    },
  };
}

function concatTyped(parts, ctor) {
  if (parts.length === 0) return new ctor(0);
  if (parts.length === 1) return parts[0];
  const total = parts.reduce((a, p) => a + p.length, 0);
  const out = new ctor(total);
  let k = 0;
  for (const p of parts) { out.set(p, k); k += p.length; }
  return out;
}

function concatU8(parts, total) {
  const out = new Uint8Array(total);
  let k = 0;
  for (const p of parts) { out.set(p, k); k += p.length; }
  return out;
}

function mergeRecords(parts) {
  const first = parts[0];
  const out = { ...first };
  if (first.logical === "text" && first.dictionary) {
    const d0 = first.dictionary;
    for (const p of parts) {
      const d = p.dictionary;
      if (!d || d.d !== d0.d || d.valueType !== d0.valueType
          || (d.offsets && d0.offsets && (d.offsets.length !== d0.offsets.length
              || d.offsets.some((v, i) => v !== d0.offsets[i])))
          || (d.data && d0.data && (d.data.length !== d0.data.length
              || d.data.some((v, i) => v !== d0.data[i])))) {
        throw new Error("nfs: blocks use different dictionaries; this "
          + "reference reader merges only a shared dictionary");
      }
    }
    out.values = concatTyped(parts.map((p) => p.values), Int32Array);
  } else if (first.logical === "text" || first.logical === "binary") {
    out.values = parts.flatMap((p) => p.values);
  } else if (first.logical === "bool") {
    out.values = concatU8(parts.map((p) => p.values),
      parts.reduce((a, p) => a + p.values.length, 0));
  } else {
    out.values = concatTyped(parts.map((p) => p.values), FIXED[first.physical]);
  }
  if (parts.every((p) => p.validity === null)) out.validity = null;
  else out.validity = concatU8(parts.map((p) => {
    if (p.validity) return p.validity;
    const ones = new Uint8Array(p.values.length);
    ones.fill(1);
    return ones;
  }), out.values.length);
  return out;
}
