# ADR S22 - Cache key and invalidation for the persistent dataset cache

**Status:** accepted (S22, 2026-12-20)
**Decision owners:** NumFast owner (goal) + Coordinator (implementation choice)
**Implementation:** `numfast/src/Storage/NfsCache/` (`NfsCache` Extension:
keys, manifests, locking, publication, eviction), `numfast/src/numfast/
adapters/cache.py` (source identity, import, NFS write/read),
`numfast/src/numfast/__init__.py` (`nf.prepare`, `nf.cache_open`,
`nf.cache_check`, `nf.cache_info`, `nf.cache_clear`)
**Evidence:** `benchmarks/s22_persistent_cache/results/*.json`,
`tests/fast/test_nfs_cache.py`

---

## 1. Context

NFS v1 (S21) made a prepared NumFast representation storable and
reopenable. The next question is reuse across runs: read a source once,
convert it, prepare dictionaries/types/indexes, save, exit -- then in the
next run open the prepared representation quickly and compute without
re-import, inference or needless conversion.

The main metric is the FULL time from the source dataset to the finished
compute result, not the file read alone. A cache therefore has to answer
three questions exactly:

1. Is this the same source? (identity and content)
2. Is this the same transformation? (import and conversion parameters,
   format and logic versions)
3. Is the stored artifact complete and readable? (lifecycle)

A wrong "yes" on 1 or 2 is a wrong answer, not a slow one; a wrong "yes"
on 3 is a crash or silent corruption. The key and the lifecycle are
designed around that asymmetry: a miss costs time, a false hit costs
correctness.

## 2. Decision

One cache directory of **immutable entries**, each named by the SHA-256 of
a canonical JSON key, holding an NFS v1 payload plus a JSON manifest:

```
<root>/.numfast-cache              marker; nothing outside a marked root is touched
<root>/entries/<k2>/<key>/
    manifest.json                  the commit record: key fields, source record,
                                   prepared record (payload name/size/sha256,
                                   rows, columns, format version, profile),
                                   producer versions, timestamps, usage
    data-<sha16>.nfs               immutable prepared payload
<root>/tmp/<pid>-<uuid>/            in-progress writes; never a valid entry
```

The cache is **separate from user NFS files**: `nf.save` never writes into
it, and `nf.cache_clear` only deletes inside a directory carrying the
marker. No second file format is introduced: an entry's payload is an
ordinary NFS v1 file that `nf.open` reads directly (proved by
`test_prepared_payload_is_a_plain_nfs_file`).

### 2.1 The cache key

```
key = SHA-256(canonical_json({
  "cache":      {"version": <layout>, "logic": <cache logic version>},
  "source":     {"kind": "file", "sha256": <whole-file SHA-256>}
              | {"kind": "object", "sha256": <in-memory content digest>}
              | {"kind": "external", "identity": <caller-confirmed id>},
  "import":     {"format": "csv|parquet|arrow-ipc|nfs|object|external",
                 "params": <columns, schema, rows, ...>, "logic": <version>},
  "conversion": {"profile": "fast|compact", "block_rows", "page_bytes",
                 "page_rows", "codecs", "logic": <version>},
  "format":     {"name": "nfs-v1", "version": [1,0], "min_reader": [1,0],
                 "metadata_version": 1, "endianness": "little"},
  "schema":     <declared column names/types, or an NFS footer schema>,
  "producer":   {"numfast": "<package version>"}
}))
```

Every component is result-affecting; each is a deliberate inclusion:

| component | why it is in the key |
|---|---|
| source content SHA-256 | same path can hold different bytes; a rename or copy must not change identity. File name, size and mtime are **not** identity. |
| source kind | an in-memory Table and a CSV that produce the same logical table are different preparations (different schema metadata, different cost). |
| import format + params | CSV with `columns=["a"]` is not CSV with all columns; a Parquet projection differs from a full read; an NFS row range differs from a full read. |
| conversion settings | Fast vs Compact, block/page sizes and codecs change the stored artifact (and the reopen cost) even for identical data. |
| NFS format version + min_reader | the same logical table written under a different format version is a different prepared artifact. |
| NumFast version + import/convert/cache logic versions | the conversion code can change between releases; a version is the available identity of that logic. |
| declared schema | column types are part of the result; when they are known before import they are keyed directly, otherwise they are recorded in the manifest and validated on open. |

**Not** in the key, on purpose: the source path (provenance only: the same
content at another path reuses the entry), the user metadata stored in the
NFS footer (it does not affect results), wall-clock time, and the machine
(the format is portable by design).

### 2.2 Where the source SHA comes from

The key is needed BEFORE the cache can be consulted, so a file source is
always hashed once in a streaming pass up front (`_prepare_fields` ->
`content_sha`). This is not a single-hash-pass design:

* CSV and Parquet: the ColumnarIO importer also computes the whole-file
  SHA-256 during its read (Table provenance). The adapter compares that
  digest with the key's hash and refuses to publish on a mismatch, but the
  importer's digest cannot replace the pre-read hash -- a hit has to be
  decided without importing. On a miss the same bytes are therefore hashed
  twice: once by the cache, once by the importer (a CPU pass overlapping
  the read, not a second I/O pass).
* NFS and Arrow IPC: the same single pre-read streaming pass; the read
  itself is then page based.
* In-memory Series/Table/ndarray: a canonical digest over column order and
  names, logical types, values, validity, TEXT dictionaries and each
  column's schema record. Provenance is excluded (it is not data).
* External/remote sources: `identity=` (an ETag, a version id, a
  precomputed SHA-256) is the caller's confirmed identity; the loader is
  called only on a miss.

A later check re-hashes the source once (`verify="content"`, the default).
`verify="stat"` is an explicit opt-in that trusts size+mtime for an entry
recorded from the same path; a test proves it can miss a same-stat change
that the default catches, which is exactly why it is not the default.

## 3. Invalidation

There is no "invalidate" operation that mutates an entry, because entries
are immutable and content-addressed. Invalidation is a byproduct of the
key:

| event | effect |
|---|---|
| source changed (any byte) | new source SHA -> new key -> miss; the old entry is untouched and still valid for the old bytes |
| same path, different content | same as above (path is not identity) |
| import parameters changed | new key |
| conversion settings changed | new key |
| NFS format version / min_reader changed | new key |
| NumFast or logic version changed | new key |
| payload truncated/corrupt | manifest validation fails (`truncated-payload`, `corrupt-payload`) -> miss -> rebuild; an unreadable payload is never served |
| manifest corrupt / payload escapes the entry dir | refused by name -> miss -> rebuild |
| process crashed mid-write | no manifest exists -> the entry is not valid; the staging directory is garbage-collected |

Dependent intermediate results follow the same rule: a cached result
computed from an upstream prepared artifact names that artifact's content
identity (its SHA-256) in its own source field, so an upstream change
produces a different downstream key. Nothing has to be "told" to
invalidate.

Old entries are removed by policy, never by correctness: LRU eviction to
`max_bytes`, `nf.cache_clear(older_than=...)`, or `nf.cache_clear()`.

## 4. Lifecycle

1. **Create.** `nf.prepare` resolves the source identity, computes the key,
   looks it up, and on a miss acquires the entry lock.
2. **Write.** Import (or reuse an append-only prefix) -> save to
   `tmp/<pid>-<uuid>/data.nfs` -> hash the payload -> move it into the
   entry directory under `data-<sha16>.nfs` (never overwriting another
   payload).
3. **Publish.** The manifest is written atomically (temp file + rename +
   fsync). That write is the commit: before it the entry does not exist,
   after it the entry is complete.
4. **Validate.** Readers parse the manifest, require the key to match the
   entry name, the payload to be a plain name inside the entry, and its
   size to match. `cache_check(verify_data=True)` also re-hashes the
   payload, and `cache_check(probe=True)` opens the NFS footer and
   compares rows/columns/format against the manifest.
5. **Recover.** An interrupted write leaves staging data and no manifest;
   the next `prepare` writes a new entry. Unreferenced payloads are
   collected after a grace period (a reader may still hold the old
   manifest). A corrupt payload is detected and rebuilt by
   `cache_open(repair=True)`.
6. **Bound.** `max_bytes=` evicts LRU entries after a successful publish
   (the adapter applies the same bound after a hit): `None` is unlimited,
   `0` is a zero budget (only the entry just used stays), a positive value
   evicts until the payload total fits. The entry just used is protected
   even when it alone exceeds the bound.
7. **Clear.** `nf.cache_clear` removes entries (optionally by key or age)
   and stale staging data, only under a marked root.
8. **Concurrency.** Every mutating operation holds a real OS file lock per
   entry (flock / msvcrt.locking), released by the OS if the process dies.
   That includes the manifest read-modify-write of a usage touch: the
   manifest is re-read under the lock and the increment merged, so
   concurrent touches never lose an update and never write back a stale
   copy. Readers do not lock: they resolve a complete manifest, and a
   concurrent republication is a rename they either see or do not.
   Several processes requesting one dataset converge on one entry
   (`test_concurrent_prepare_processes_converge_on_one_entry`).

## 5. Alternatives considered

* **A mutable cache database (SQLite index + blobs).** Rejected for now:
  it adds a second format and a recovery story of its own for data whose
  lookup is already a directory name. The manifest-per-entry layout has no
  index to corrupt and no single point of contention; scanning a few
  hundred manifests is cheap.
* **Key on path + size + mtime.** Rejected: it is exactly the false-hit
  class the task forbids. Kept only as an explicit `verify="stat"` mode.
* **Key on the NFS file id (footer hash).** Rejected as the source identity:
  it identifies the *prepared* artifact, not the source, and it is
  truncated to 96 bits in the header.
* **Store Parquet/Arrow as the cached payload.** Rejected by S21's own
  measurements: both need a decode plus conversion on reopen, while NFS
  restores the internal representation (zero-copy Fast pages) and is the
  format the compute paths consume.
* **Append to an existing NFS file.** NFS v1 has no in-place append (footer
  at the end); instead `incremental=True` reuses the previous snapshot's
  rows, imports only the verified appended tail, and publishes a new
  complete snapshot. The old snapshot stays valid.

## 6. Consequences

* A hit costs one source hash (default) plus an NFS footer open; a miss
  costs the normal import. The break-even is measured, not assumed
  (`w1_h2o_reuse.py`): at H2O 1e6, NFS reuse breaks even after 2 runs and
  the managed cache after 3-4 depending on the mode.
* Correctness is conservative: a changed byte, parameter or version always
  misses; there is no TTL that could serve stale data while the source is
  unchanged, and no heuristic that could serve stale data because a stat
  matched (unless the user asked for it).
* Costs: one extra hash pass per check (default), a JSON manifest per
  entry, and lock files that are intentionally never deleted (deleting a
  lock file safely is impossible without a second lock).
* The cache does not know about GPU handles, pointers or allocator state:
  only the portable NFS payload and plain JSON records are stored.
