// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// A plain dedicated Web Worker running the JS baseline - the comparison
// point for "the engine's compute happens in a Worker, not on the page".
import { baseline } from "./w3_baseline.mjs";

self.onmessage = (e) => {
  const { data, key, pairs, n, keyMax, repeats } = e.data;
  const times = [];
  let last = null;
  for (let r = 0; r < repeats; r++) {
    const t0 = performance.now();
    last = baseline(data[key], pairs, n, keyMax, data);
    times.push(performance.now() - t0);
  }
  self.postMessage({ times, keys: last.keys, columns: last.columns }, [
    last.keys.buffer,
    ...Object.values(last.columns).map((c) => c.buffer),
  ]);
};
