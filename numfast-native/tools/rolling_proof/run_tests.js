const fs = require('fs');
const bytes = fs.readFileSync('runner.wasm');
WebAssembly.instantiate(bytes, {}).then(({ instance }) => {
  const names = Object.keys(instance.exports).filter(n => /^s\d+_/.test(n)).sort();
  let failed = 0;
  for (const n of names) {
    let rc;
    try { rc = instance.exports[n](); } catch (e) { rc = -1; }
    console.log(`${n}: ${rc === 0 ? 'PASS' : 'FAIL code ' + rc}`);
    if (rc !== 0) failed++;
  }
  if (instance.exports.report_max_ulp) {
    console.log(`max observed ULP error (stddev differential): ${instance.exports.report_max_ulp()}`);
  }
  if (instance.exports.report_max_ulp_stddev_float) {
    console.log(`max observed ULP error (float stddev + adversarial): ${instance.exports.report_max_ulp_stddev_float()}`);
  }
  if (instance.exports.report_max_ulp_float) {
    console.log(`max observed ULP error (float sum/mean): ${instance.exports.report_max_ulp_float()}`);
  }
  console.log(failed ? `${failed} FAILED` : `all ${names.length} scenarios PASS`);
  process.exit(failed ? 1 : 0);
}).catch(e => { console.error('instantiate failed:', e.message); process.exit(2); });
