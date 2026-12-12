include!("rolling_for_wasm.rs");
// Executes the rolling kernels in wasm32 (node), because the host test exe
// cannot be linked in this environment. Same kernel source, same checks as
// the unit tests in rolling.rs; each export returns 0 on success or a
// positive failure code (scenario * 1_000_000 + row + 1).


fn spec(w: usize, mp: usize) -> WindowSpec {
    WindowSpec { window: w, min_periods: mp }
}

fn oracle_sum(src: &[i64], valid: &[u8], w: usize, mp: usize) -> (Vec<i128>, Vec<bool>) {
    let mut vals = Vec::new();
    let mut pres = Vec::new();
    for i in 0..src.len() {
        let lo = (i + 1).saturating_sub(w);
        let mut t: i128 = 0;
        let mut k = 0usize;
        for j in lo..=i {
            if valid[j] != 0 {
                t += src[j] as i128;
                k += 1;
            }
        }
        vals.push(t);
        pres.push(k >= mp);
    }
    (vals, pres)
}

fn check_sum(src: &[i64], valid: &[u8], w: usize, mp: usize, base: i32) -> i32 {
    let n = src.len();
    let mut out = vec![0i64; n];
    let mut ov = vec![0u8; n];
    let mut row = 0usize;
    let rc = rolling_sum(src, valid, spec(w, mp), &mut out, &mut ov, &mut row);
    let (vals, pres) = oracle_sum(src, valid, w, mp);
    if rc != OK {
        return base + 1;
    }
    for i in 0..n {
        if (ov[i] == 1) != pres[i] || (pres[i] && out[i] as i128 != vals[i])
            || (!pres[i] && out[i] != 0) {
            return base + 2 + i as i32;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn s1_lanes() -> i32 {
    let mut o = vec![0i64; 4];
    let mut v = vec![0u8; 4];
    let mut row = 0usize;
    let src32: [i32; 4] = [1, -2, 3, 4];
    if rolling_sum(&src32, &[1, 1, 1, 1], spec(2, 1), &mut o, &mut v, &mut row) != OK {
        return 1;
    }
    if o != vec![1, -1, 1, 7] {
        return 2;
    }
    let src64: [i64; 4] = [1, -2, 3, 4];
    if rolling_sum(&src64, &[1, 1, 1, 1], spec(2, 1), &mut o, &mut v, &mut row) != OK
        || o != vec![1, -1, 1, 7] {
        return 3;
    }
    0
}

#[no_mangle]
pub extern "C" fn s2_around_2_53() -> i32 {
    let big = 1i64 << 53;
    let mut o = vec![0i64; 3];
    let mut v = vec![0u8; 3];
    let mut row = 0usize;
    if rolling_sum(&[big, 1, 5], &[1, 1, 1], spec(2, 1), &mut o, &mut v, &mut row) != OK {
        return 1;
    }
    if o[1] != big + 1 {
        return 2;
    }
    0
}

#[no_mangle]
pub extern "C" fn s3_min_max() -> i32 {
    let mut o = vec![0i64; 3];
    let mut v = vec![0u8; 3];
    let mut row = 0usize;
    // every window sum fits: MIN, MIN+1, MAX  (an int64 prefix would overflow)
    if rolling_sum(&[i64::MIN, 1, i64::MAX - 1], &[1, 1, 1], spec(2, 1),
                   &mut o, &mut v, &mut row) != OK {
        return 1;
    }
    if o[0] != i64::MIN || o[1] != i64::MIN + 1 || o[2] != i64::MAX {
        return 2;
    }
    0
}

#[no_mangle]
pub extern "C" fn s4_mixed_signs() -> i32 {
    let mut o = vec![0i64; 4];
    let mut v = vec![0u8; 4];
    let mut row = 0usize;
    if rolling_sum(&[10, -3, -7, 5], &[1, 1, 1, 1], spec(3, 2),
                   &mut o, &mut v, &mut row) != OK {
        return 1;
    }
    if o != vec![0, 7, 0, -5] {
        return 2;
    }
    0
}

#[no_mangle]
pub extern "C" fn s5_g1_and_i128() -> i32 {
    let mut o = vec![0i64; 3];
    let mut v = vec![0u8; 3];
    let mut row = 0usize;
    // fails G1; an int64 running value after add could exceed the window,
    // yet every window sum here is representable (MAX, MAX-1, MAX)
    if rolling_sum(&[i64::MAX, -1, 1], &[1, 1, 1], spec(3, 1),
                   &mut o, &mut v, &mut row) != OK {
        return 1;
    }
    if o[0] != i64::MAX || o[1] != i64::MAX - 1 || o[2] != i64::MAX {
        return 2;
    }
    0
}

#[no_mangle]
pub extern "C" fn s6_overflow() -> i32 {
    let mut o = vec![0i64; 2];
    let mut v = vec![0u8; 2];
    let mut row = 0usize;
    let rc = rolling_sum(&[i64::MAX, i64::MAX], &[1, 1], spec(2, 1),
                         &mut o, &mut v, &mut row);
    if rc != ERR_SUM_OVERFLOW || row != 1 {
        return 1;
    }
    0
}

#[no_mangle]
pub extern "C" fn s7_null_min_periods() -> i32 {
    let src = [5i64, 6, 7, 8, 9];
    let valid = [1u8, 0, 1, 1, 0];
    for mp in 1..=3 {
        let c = check_sum(&src, &valid, 3, mp, (mp as i32) * 10);
        if c != 0 {
            return c;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn s8_edges() -> i32 {
    if check_sum(&[], &[], 3, 1, 0) != 0 {
        return 1;
    }
    if check_sum(&[7, 8], &[1, 1], 1, 1, 10) != 0 {
        return 2;
    }
    if check_sum(&[1, 2, 3], &[1, 1, 1], 10, 10, 20) != 0 {
        return 3;
    }
    0
}

#[no_mangle]
pub extern "C" fn s9_mean() -> i32 {
    // exact expected values, including the tie-to-even case
    if div_round((1i128 << 53) + 3, 2) != ((1u64 << 52) + 2) as f64 {
        return 1;
    }
    if div_round((1i128 << 53) + 1, 3) != 3002399751580331.0 {
        return 2;
    }
    if ((1i128 << 53) + 1) as f64 / 3.0 == 3002399751580331.0 {
        return 3; // the naive path must differ
    }
    if div_round((1i128 << 53) + 2, 2) != ((1u64 << 52) + 1) as f64 {
        return 4;
    }
    if div_round((1i128 << 53) + 4, 2) != ((1u64 << 52) + 2) as f64 {
        return 5;
    }
    if div_round(-((1i128 << 53) + 1), 3) != -3002399751580331.0 {
        return 6;
    }
    if div_round(0, 7) != 0.0 {
        return 7;
    }
    // mean over a NULL pattern, in the exact oracle range
    let src = [1i64, 2, 4, 8, -3];
    let valid = [1u8, 1, 0, 1, 1];
    let mut out = vec![0f64; 5];
    let mut ov = vec![0u8; 5];
    if rolling_mean(&src, &valid, spec(3, 1), &mut out, &mut ov) != OK {
        return 8;
    }
    for i in 0..5usize {
        let lo = (i + 1).saturating_sub(3);
        let obs: Vec<i64> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| src[j]).collect();
        let s: i128 = obs.iter().map(|&x| x as i128).sum();
        if obs.is_empty() {
            if ov[i] != 0 {
                return 9 + i as i32;
            }
        } else if ov[i] != 1 || out[i] != (s as f64) / (obs.len() as f64) {
            return 20 + i as i32;
        }
    }
    0
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[no_mangle]
pub extern "C" fn s10_differential_1000_seed42() -> i32 {
    let mut rng = Rng(42);
    for case in 0..1000i32 {
        let n = 1 + rng.below(40) as usize;
        let w = 1 + rng.below(8) as usize;
        let mp = 1 + rng.below(w as u64) as usize;
        let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
        let src: Vec<i64> = (0..n)
            .map(|_| rng.below(2_000_001) as i64 - 1_000_000)
            .collect();
        let c = check_sum(&src, &valid, w, mp, case * 10);
        if c != 0 {
            return c;
        }
        let mut mout = vec![0f64; n];
        let mut mov = vec![0u8; n];
        if rolling_mean(&src, &valid, spec(w, mp), &mut mout, &mut mov) != OK {
            return case * 10 + 5;
        }
        let (vals, pres) = oracle_sum(&src, &valid, w, mp);
        for i in 0..n {
            if (mov[i] == 1) != pres[i] {
                return case * 10 + 6;
            }
            if pres[i] {
                let k = (0..=i).rev().take(w).filter(|&j| valid[j] != 0).count();
                if mout[i] != (vals[i] as f64) / (k as f64) {
                    return case * 10 + 7;
                }
            }
        }
    }
    0
}


fn oracle_mm<T: RollingVal>(src: &[T], valid: &[u8], w: usize, mp: usize,
                            is_max: bool) -> (Vec<T>, Vec<bool>) {
    let mut vals = Vec::new();
    let mut pres = Vec::new();
    for i in 0..src.len() {
        let lo = (i + 1).saturating_sub(w);
        let obs: Vec<T> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| src[j]).collect();
        if obs.len() < mp { vals.push(T::zero()); pres.push(false); continue; }
        let mut nan = false;
        let mut best: Option<T> = None;
        for v in obs {
            if v.is_nan_val() { nan = true; }
            else {
                best = Some(match best {
                    None => v,
                    Some(b) => {
                        let c = b.total_cmp_val(v);
                        if (is_max && c == Ordering::Less) || (!is_max && c == Ordering::Greater) { v } else { b }
                    }
                });
            }
        }
        vals.push(if nan { T::nan() } else { best.unwrap() });
        pres.push(true);
    }
    (vals, pres)
}

fn check_mm<T: RollingVal>(src: &[T], valid: &[u8], w: usize, mp: usize, base: i32) -> i32 {
    for is_max in [false, true] {
        let n = src.len();
        let mut out = vec![T::zero(); n];
        let mut ov = vec![0u8; n];
        let rc = if is_max { rolling_max(src, valid, spec(w, mp), &mut out, &mut ov) }
                 else { rolling_min(src, valid, spec(w, mp), &mut out, &mut ov) };
        if rc != OK { return base + 1; }
        let (exp, pres) = oracle_mm(src, valid, w, mp, is_max);
        for i in 0..n {
            if (ov[i] == 1) != pres[i] { return base + 2 + i as i32; }
            if pres[i] {
                let (x, y) = (out[i], exp[i]);
                let ok = (x.is_nan_val() && y.is_nan_val())
                    || x.total_cmp_val(y) == Ordering::Equal;
                if !ok { return base + 100 + i as i32; }
            } else if out[i].total_cmp_val(T::zero()) != Ordering::Equal {
                return base + 200 + i as i32;
            }
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn s11_minmax_fixed() -> i32 {
    let cases: [i32; 8] = [
        check_mm(&[3i32, 1, 7, -2], &[1, 1, 1, 1], 2, 1, 0),
        check_mm(&[3i64, 1, 7, -2], &[1, 1, 1, 1], 2, 1, 1000),
        check_mm(&[3.5f32, 1.5, 7.5, -2.5], &[1, 1, 1, 1], 2, 1, 2000),
        check_mm(&[3.5f64, 1.5, 7.5, -2.5], &[1, 1, 1, 1], 2, 1, 3000),
        check_mm(&[5i64, 3, 9, 1, 4], &[1, 1, 1, 1, 1], 5, 1, 4000),
        check_mm(&[1i64, 9, 3, 8, 5], &[1, 0, 1, 1, 0], 3, 1, 5000),
        check_mm(&[1i64, 9, 3], &[0, 0, 0], 2, 1, 6000),
        check_mm(&[i64::MIN, 0, i64::MAX], &[1, 1, 1], 2, 1, 7000),
    ];
    for (i, c) in cases.iter().enumerate() { if *c != 0 { return (i as i32 + 1) * 10 + c; } }
    // NaN locality / all-NaN / min_periods with NaN
    let src = [1.0f64, f64::NAN, 2.0, 3.0];
    let mut out = vec![0f64; 4];
    let mut ov = vec![0u8; 4];
    if rolling_min(&src, &[1, 1, 1, 1], spec(2, 1), &mut out, &mut ov) != OK { return 8001; }
    if !out[1].is_nan() || !out[2].is_nan() || out[3] != 2.0 || ov[1] != 1 { return 8002; }
    if rolling_min(&[1.0f64, f64::NAN], &[0, 1], spec(2, 2), &mut out[..2], &mut ov[..2]) != OK { return 8003; }
    if ov[1] != 0 { return 8004; }
    // signed zero: min -> -0.0, max -> +0.0, order-independent
    for order in [[0.0f64, -0.0], [-0.0f64, 0.0]] {
        let mut mn = [0f64; 2];
        let mut mx = [0f64; 2];
        let mut v = [0u8; 2];
        if rolling_min(&order, &[1, 1], spec(2, 2), &mut mn, &mut v) != OK { return 8005; }
        if rolling_max(&order, &[1, 1], spec(2, 2), &mut mx, &mut v) != OK { return 8006; }
        if !(mn[1] == 0.0 && mn[1].is_sign_negative()) { return 8007; }
        if !(mx[1] == 0.0 && mx[1].is_sign_positive()) { return 8008; }
    }
    if check_mm(&[f64::INFINITY, 1.0, f64::NEG_INFINITY], &[1, 1, 1], 2, 1, 9000) != 0 { return 9001; }
    if check_mm::<i64>(&[], &[], 3, 1, 9100) != 0 { return 9101; }
    0
}

#[no_mangle]
pub extern "C" fn s12_minmax_differential_1000_seed42() -> i32 {
    let mut rng = Rng(42);
    let pool = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0,
                1.0, -1.0, 2.5, -2.5, 1e300, -1e300];
    for case in 0..1000i32 {
        let n = 1 + rng.below(30) as usize;
        let w = 1 + rng.below(7) as usize;
        let mp = 1 + rng.below(w as u64) as usize;
        let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
        let src: Vec<f64> = (0..n).map(|_| pool[rng.below(pool.len() as u64) as usize]).collect();
        let c = check_mm(&src, &valid, w, mp, case * 10);
        if c != 0 { return c; }
        let isrc: Vec<i64> = (0..n).map(|_| rng.below(2_000_001) as i64 - 1_000_000).collect();
        let c = check_mm(&isrc, &valid, w, mp, case * 10);
        if c != 0 { return c; }
    }
    0
}


fn ulp(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() { return f64::NAN; }
    if a == 0.0 { return f64::from_bits(1); } // the ulp at zero IS the smallest subnormal
    if !a.is_finite() { return f64::INFINITY; }
    f64::from_bits(a.to_bits() + 1) - a
}
fn ulp_err(got: f64, exp: f64) -> f64 {
    if got == exp { return 0.0; }
    (got - exp).abs() / ulp(exp).max(ulp(got))
}

fn sd_oracle(src: &[i64], valid: &[u8], w: usize, mp: usize, i: usize) -> Option<f64> {
    let lo = (i + 1).saturating_sub(w);
    let obs: Vec<i64> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| src[j]).collect();
    if obs.len() < mp { return None; }
    let k = obs.len() as i128;
    let s: i128 = obs.iter().map(|&v| v as i128).sum();
    let q: i128 = obs.iter().map(|&v| (v as i128) * (v as i128)).sum();
    Some((((k * q - s * s) as f64) / ((k * k) as f64)).sqrt())
}

#[no_mangle]
pub extern "C" fn s13_stddev_fixed() -> i32 {
    let mut out = vec![0f64; 4];
    let mut ov = vec![0u8; 4];
    let mut row = 0usize;
    // constant -> 0
    if rolling_stddev(&[7i64, 7, 7, 7], &[1, 1, 1, 1], spec(3, 1), &mut out, &mut ov, &mut row) != OK { return 1; }
    if out.iter().any(|&v| v != 0.0) { return 2; }
    // single valid observation -> 0
    if rolling_stddev(&[42i64], &[1], spec(1, 1), &mut out[..1], &mut ov[..1], &mut row) != OK { return 3; }
    if out[0] != 0.0 { return 4; }
    // [1,2,3] full window: sqrt(2/3)
    if rolling_stddev(&[1i64, 2, 3], &[1, 1, 1], spec(3, 3), &mut out[..3], &mut ov[..3], &mut row) != OK { return 5; }
    if ulp_err(out[2], (2.0f64 / 3.0).sqrt()) > 1.0 { return 6; }
    // [MIN, MAX]: (2^64-1)/2 rounds to 2^63
    if rolling_stddev(&[i64::MIN, i64::MAX], &[1, 1], spec(2, 2), &mut out[..2], &mut ov[..2], &mut row) != OK { return 7; }
    if out[1] != 2f64.powi(63) { return 8; }
    // symmetric pairs: sd = |a| exactly
    for a in [1i64 << 40, 1 << 53, (1 << 53) + 1] {
        if rolling_stddev(&[a, -a], &[1, 1], spec(2, 2), &mut out[..2], &mut ov[..2], &mut row) != OK { return 9; }
        if out[1] != (a as f64) { return 10; }
    }
    // alternating extremes, w=4 -> within 4 ulp of 2^63
    if rolling_stddev(&[i64::MIN, i64::MAX, i64::MIN, i64::MAX], &[1, 1, 1, 1],
                      spec(4, 4), &mut out, &mut ov, &mut row) != OK { return 11; }
    if ulp_err(out[3], 2f64.powi(63)) > 4.0 { return 12; }
    // NULL / min_periods / edges
    let src = [1i64, 2, 3, 4];
    let valid = [1u8, 0, 1, 1];
    for mp in 1..=3 {
        if rolling_stddev(&src, &valid, spec(3, mp), &mut out, &mut ov, &mut row) != OK { return 13; }
        for i in 0..4 {
            let exp = sd_oracle(&src, &valid, 3, mp, i);
            if (ov[i] == 1) != exp.is_some() { return 14; }
            if let Some(e) = exp { if ulp_err(out[i], e) > 2.0 { return 15; } }
        }
    }
    if rolling_stddev(&[1i64, 2, 3], &[0, 0, 0], spec(2, 1), &mut out[..3], &mut ov[..3], &mut row) != OK { return 16; }
    if ov[..3].iter().any(|&v| v != 0) { return 17; }
    0
}

static mut MAX_ULP: f64 = 0.0;

#[no_mangle]
pub extern "C" fn report_max_ulp() -> f64 {
    unsafe { MAX_ULP }
}

#[no_mangle]
pub extern "C" fn s14_stddev_differential_1000_seed42() -> i32 {
    let mut max_ulp: f64 = 0.0;
    let mut rng = Rng(42);
    for _case in 0..1000 {
        let n = 1 + rng.below(20) as usize;
        let w = 1 + rng.below(6) as usize;
        let mp = 1 + rng.below(w as u64) as usize;
        let valid: Vec<u8> = (0..n).map(|_| (rng.below(4) != 0) as u8).collect();
        // moderate values: every i128 oracle operand is < 2^53 for small windows
        let src: Vec<i64> = (0..n).map(|_| rng.below(2001) as i64 - 1000).collect();
        let mut out = vec![0f64; n];
        let mut ov = vec![0u8; n];
        let mut row = 0usize;
        if rolling_stddev(&src, &valid, spec(w, mp), &mut out, &mut ov, &mut row) != OK { return 1; }
        for i in 0..n {
            let exp = sd_oracle(&src, &valid, w, mp, i);
            if (ov[i] == 1) != exp.is_some() { return 2; }
            if let Some(e) = exp {
                let u = ulp_err(out[i], e);
                if u > max_ulp { max_ulp = u; }
                if u > 2.0 { return 3; }
            }
        }
        // extreme values: G2 fails, U256 path; n <= 6 keeps the i128 oracle exact
        let n2 = 1 + rng.below(6) as usize;
        let w2 = 1 + rng.below(4) as usize;
        let mp2 = 1 + rng.below(w2 as u64) as usize;
        let valid2: Vec<u8> = (0..n2).map(|_| (rng.below(4) != 0) as u8).collect();
        let src2: Vec<i64> = (0..n2)
            .map(|_| (rng.next() as i64) >> 8)  // ~2^55 wide, both signs
            .collect();
        let mut out2 = vec![0f64; n2];
        let mut ov2 = vec![0u8; n2];
        if rolling_stddev(&src2, &valid2, spec(w2, mp2), &mut out2, &mut ov2, &mut row) != OK { return 4; }
        for i in 0..n2 {
            let exp = sd_oracle(&src2, &valid2, w2, mp2, i);
            if (ov2[i] == 1) != exp.is_some() { return 5; }
            if let Some(e) = exp {
                let u = ulp_err(out2[i], e);
                if u > max_ulp { max_ulp = u; }
                if u > 2.0 { return 6; }
            }
        }
    }
        unsafe { MAX_ULP = max_ulp; }
    0
}


/// Exact sum of a window as a correctly rounded f64 (independent oracle).
///
/// Every f64 is m * 2^e exactly; scale to the minimum exponent and add in
/// i128, then round ONCE. Fixtures keep the exponent span small enough that
/// the shifted sum fits i128 (returns None otherwise).
fn exact_sum(vals: &[f64]) -> Option<f64> {
    let mut terms: Vec<(i128, i32)> = Vec::new();
    let mut emin = 0i32;
    let mut first = true;
    for &v in vals {
        if v == 0.0 { continue; }
        let bits = v.to_bits();
        let sign = if bits >> 63 == 1 { -1i128 } else { 1 };
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (m, e) = if exp == 0 { (frac as i128, -1074i32) }
                     else { (((1u64 << 52) | frac) as i128, exp - 1075) };
        terms.push((m * sign, e));
        emin = if first { e } else { emin.min(e) };
        first = false;
    }
    if terms.is_empty() { return Some(0.0); }
    let mut total: i128 = 0;
    for (m, e) in terms {
        let shift = (e - emin) as u32;
        if shift >= 110 { return None; }
        total = total.checked_add(m << shift)?;
    }
    Some((total as f64) * pow2(emin))
}

static mut MAX_ULP_FLOAT: f64 = 0.0;
static mut CMP_COUNT: u64 = 0;

#[no_mangle]
pub extern "C" fn s16_float_sum_mean_ulp() -> i32 {
    let mut max_ulp = 0.0f64;
    let mut rng = Rng(42);
    let fixtures: Vec<(Vec<f64>, usize)> = vec![
        ((0..20_000).map(|_| rng.next() as f64 / u64::MAX as f64 - 0.5).collect(), 50),
        ((0..20_000).map(|_| 1e8 + (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e-3).collect(), 50),
        ((0..20_000).map(|i| if i % 2 == 0 { 1e8 } else { -1e8 } + (i as f64) * 1e-6).collect(), 50),
        ((0..20_000).map(|_| (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e150).collect(), 80),
        ((0..20_000).map(|_| (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e-150).collect(), 80),
        (vec![1.0; 5_000], 100),
    ];
    for (fixture, w) in fixtures {
        let n = fixture.len();
        let mut out = vec![0f64; n];
        let mut ov = vec![0u8; n];
        if rolling_sum_float(&fixture, &vec![1u8; n], spec(w, w), &mut out, &mut ov) != OK {
            return 1;
        }
        let mut msum = vec![0f64; n];
        if rolling_mean_float(&fixture, &vec![1u8; n], spec(w, w), &mut msum, &mut ov) != OK {
            return 2;
        }
        for i in (w - 1)..n {
            let win = &fixture[i + 1 - w..=i];
            let exp = match exact_sum(win) { Some(x) => x, None => continue };
            unsafe { CMP_COUNT += 1; }
            let u = ulp_err(out[i], exp);
            if u > max_ulp { max_ulp = u; }
            if u > 4.0 { return 3; }
            let k = w as f64;
            let mexp = exp / k;
            let mu = ulp_err(msum[i], mexp);
            if mu > max_ulp { max_ulp = mu; }
            if mu > 4.0 { return 4; }
        }
    }
    // NaN / inf / NULL semantics (window-local, independent mechanisms)
    let src = [1.0f64, f64::NAN, f64::INFINITY, 2.0, f64::NEG_INFINITY, 3.0];
    let valid = [1u8; 6];
    let mut out = vec![0f64; 6];
    let mut ov = vec![0u8; 6];
    if rolling_sum_float(&src, &valid, spec(2, 1), &mut out, &mut ov) != OK { return 5; }
    // row1: 1+NaN -> NaN; row2: NaN+inf -> NaN; row3: inf+2 -> inf;
    // row4: 2+(-inf) -> -inf; row5: -inf+3 -> -inf
    if !out[1].is_nan() || !out[2].is_nan() { return 6; }
    if out[3] != f64::INFINITY { return 7; }
    if out[4] != f64::NEG_INFINITY || out[5] != f64::NEG_INFINITY { return 8; }
    // +inf and -inf in the SAME window -> NaN
    if rolling_sum_float(&[f64::INFINITY, f64::NEG_INFINITY], &[1, 1], spec(2, 1),
                         &mut out[..2], &mut ov[..2]) != OK { return 9; }
    if !out[1].is_nan() { return 10; }
    // NaN propagation is window-local: a clean window after it recovers
    let src2 = [1.0f64, f64::NAN, 2.0, 3.0];
    if rolling_sum_float(&src2, &[1, 1, 1, 1], spec(2, 1), &mut out[..4], &mut ov[..4]) != OK { return 11; }
    if !out[1].is_nan() || !out[2].is_nan() || out[3] != 5.0 { return 12; }
    // NULL skip + min_periods counts valid observations
    if rolling_sum_float(&[1.0f64, 2.0], &[0, 1], spec(2, 2), &mut out[..2], &mut ov[..2]) != OK { return 13; }
    if ov[1] != 0 { return 14; }
    // float32 lane: the same core, result returned in float32
    let f32src = [1.5f32, 2.5, -1.0, 4.0];
    let mut f32out = [0f32; 4];
    let mut f32mean = [0f64; 4];
    let mut f32v = [0u8; 4];
    if rolling_sum_float(&f32src, &[1, 1, 1, 1], spec(2, 1), &mut f32out, &mut f32v) != OK { return 15; }
    if rolling_mean_float(&f32src, &[1, 1, 1, 1], spec(2, 1), &mut f32mean, &mut f32v) != OK { return 16; }
    if f32out[3] != 3.0f32 || f32mean[3] != 1.5f64 { return 17; }
    unsafe { MAX_ULP_FLOAT = max_ulp; }
    0
}
#[no_mangle]
pub extern "C" fn report_max_ulp_float() -> f64 {
    unsafe { MAX_ULP_FLOAT }
}

#[no_mangle]
pub extern "C" fn report_cmp_count() -> u64 {
    unsafe { CMP_COUNT }
}


#[no_mangle]
pub extern "C" fn s17_float_long_boundaries_drift() -> i32 {
    let mut rng = Rng(7);
    let mut max_ulp = unsafe { MAX_ULP_FLOAT };
    let mut sampled = 0usize;

    // (1) LONG sequence, alternating magnitudes, sampled exact oracle.
    let n = 300_000usize;
    let w = 500usize;
    let data: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1e6 } else { 1e-3 } + (i as f64) * 1e-9)
        .collect();
    let mut out = vec![0f64; n];
    let mut ov = vec![0u8; n];
    if rolling_sum_float(&data, &vec![1u8; n], spec(w, w), &mut out, &mut ov) != OK {
        return 1;
    }
    let mut i = w - 1;
    while i < n {
        if let Some(exp) = exact_sum(&data[i + 1 - w..=i]) {
            sampled += 1;
            let u = ulp_err(out[i], exp);
            if u > max_ulp { max_ulp = u; }
            if u > 4.0 { return 2; }
        }
        i += 997;
    }

    // (3) SLIDING DRIFT: the big terms repeatedly enter and leave.
    let w2 = 200usize;
    let data2: Vec<f64> = (0..n)
        .map(|i| match i % 400 {
            j if j < 2 => 1e12,
            j if j == 200 || j == 201 => -1e12,
            _ => 1.0,
        })
        .collect();
    if rolling_sum_float(&data2, &vec![1u8; n], spec(w2, w2), &mut out, &mut ov) != OK {
        return 3;
    }
    let mut i = w2 - 1;
    while i < n {
        if let Some(exp) = exact_sum(&data2[i + 1 - w2..=i]) {
            sampled += 1;
            let u = ulp_err(out[i], exp);
            if u > max_ulp { max_ulp = u; }
            if u > 4.0 { return 4; }
        }
        i += 997;
    }

    // (2) IEEE-754 boundaries.
    let tiny = f64::from_bits(1); // smallest subnormal
    let mp = f64::MIN_POSITIVE;
    let mut o2 = [0f64; 4];
    let mut v2 = [0u8; 4];
    if rolling_sum_float(&[tiny, tiny], &[1, 1], spec(2, 2), &mut o2[..2], &mut v2[..2]) != OK {
        return 5;
    }
    if o2[1] != tiny + tiny { return 6; } // subnormal + subnormal, exact
    if rolling_sum_float(&[mp, -tiny], &[1, 1], spec(2, 2), &mut o2[..2], &mut v2[..2]) != OK {
        return 7;
    }
    if o2[1] != mp - tiny { return 8; } // exact step below MIN_POSITIVE
    // zero crossing: x + (-x) is +0.0
    if rolling_sum_float(&[1.0f64, -1.0, 2.0, -2.0], &[1, 1, 1, 1], spec(2, 2),
                         &mut o2, &mut v2) != OK { return 9; }
    if o2[1] != 0.0 || o2[3] != 0.0 || o2[1].is_sign_negative() { return 10; }
    // f32 overflow: the lane result is f32, so the correctly rounded result is inf
    let mut fo = [0f32; 3];
    let mut fv = [0u8; 3];
    if rolling_sum_float(&[3e38f32, 3e38, -3e38], &[1, 1, 1], spec(2, 1),
                         &mut fo, &mut fv) != OK { return 11; }
    if !fo[1].is_infinite() || !fo[1].is_sign_positive() { return 12; }
    if fo[2] != 0.0f32 { return 13; } // +3e38 and -3e38 cancel after the overflow window
    // rounding boundaries: exactly half an ulp -> ties to even; above -> up
    if rolling_sum_float(&[1.0f64, f64::from_bits(1u64 << 52 >> 0) * 0.0 + 2f64.powi(-53)],
                         &[1, 1], spec(2, 2), &mut o2[..2], &mut v2[..2]) != OK { return 14; }
    if o2[1] != 1.0 { return 15; }
    if rolling_sum_float(&[1.0f64, 3.0 * 2f64.powi(-54)], &[1, 1], spec(2, 2),
                         &mut o2[..2], &mut v2[..2]) != OK { return 16; }
    if o2[1] != 1.0 + 2f64.powi(-52) { return 17; }

    if sampled < 100 { return 18; } // the sampled oracle must really run
    unsafe { MAX_ULP_FLOAT = max_ulp; }
    0
}

fn neumaier<I: Iterator<Item = f64>>(it: I) -> f64 {
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for x in it {
        let t = sum + x;
        c += if sum.abs() >= x.abs() { (sum - t) + x } else { (x - t) + sum };
        sum = t;
    }
    sum + c
}

/// Contract reference (§5.3), independent of the kernel's Welford:
/// normalise before subtracting, then shifted two-moment.
fn ref_stddev(vals: &[f64]) -> f64 {
    if vals.is_empty() { return 0.0; }
    let smax = vals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if smax == 0.0 { return 0.0; }
    let k = vals.len() as f64;
    let mean_scaled = neumaier(vals.iter().map(|&v| v / smax)) / k;
    let d: Vec<f64> = vals.iter().map(|&v| v / smax - mean_scaled).collect();
    let dmax = d.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if dmax == 0.0 { return 0.0; }
    let z: Vec<f64> = d.iter().map(|&v| v / dmax).collect();
    let mz = neumaier(z.iter().copied()) / k;
    let mut var = neumaier(z.iter().map(|&v| v * v)) / k - mz * mz;
    if var < 0.0 { var = 0.0; }
    smax * (dmax * var.sqrt()).min(1.0)
}

static mut MAX_ULP_STDDEV_FLOAT: f64 = 0.0;
static mut LAST_BAD: u64 = u64::MAX;
static mut EXACT_HITS: u64 = 0;
static mut REF_HITS: u64 = 0;

/// Exact stddev from the integer mantissas: x = m * 2^e, so with a common
/// exponent every moment is an exact i128 when the exponent span is small
/// enough. Returns None when it does not fit (the caller then uses the
/// normalised reference, and the count tells how often that happened).
fn exact_stddev(vals: &[f64]) -> Option<f64> {
    let mut terms: Vec<(i128, i32)> = Vec::new();
    let mut emin = 0i32;
    let mut first = true;
    for &v in vals {
        if v == 0.0 { continue; }
        if !v.is_finite() { return None; }
        let bits = v.to_bits();
        let sign = if bits >> 63 == 1 { -1i128 } else { 1 };
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (m, e) = if exp == 0 { (frac as i128, -1074i32) }
                     else { (((1u64 << 52) | frac) as i128, exp - 1075) };
        terms.push((m * sign, e));
        emin = if first { e } else { emin.min(e) };
        first = false;
    }
    if terms.is_empty() { return Some(0.0); }
    let mut s: i128 = 0;
    let mut q: i128 = 0;
    let mut k: i128 = 0;
    for (m, e) in terms {
        let shift = (e - emin) as u32;
        if shift > 120 { return None; }
        let mm = m.checked_shl(shift)?;
        if mm >> shift != m { return None; }
        s = s.checked_add(mm)?;
        q = q.checked_add(mm.checked_mul(mm)?)?;
        k += 1;
    }
    let num = k.checked_mul(q)?.checked_sub(s.checked_mul(s)?)?;
    if num <= 0 { return Some(0.0); }
    Some((num as f64).sqrt() / (k as f64) * pow2(emin))
}
static mut LAST_GOT: f64 = 0.0;
static mut LAST_EXP: f64 = 0.0;

fn sd_float_check(fixture: &[f64], valid: &[u8], w: usize, mp: usize,
                  sample: usize, max_ulp: &mut f64, tag: u64) -> i32 {
    let n = fixture.len();
    let mut out = vec![0f64; n];
    let mut ov = vec![0u8; n];
    if rolling_stddev_float(fixture, valid, spec(w, mp), &mut out, &mut ov) != OK {
        return 1;
    }
    let mut i = w - 1;
    while i < n {
        let lo = i + 1 - w;
        let obs: Vec<f64> = (lo..=i).filter(|&j| valid[j] != 0).map(|j| fixture[j]).collect();
        let any_special = obs.iter().any(|v| !v.is_finite());
        if obs.len() < mp {
            if ov[i] != 0 { return 2; }
        } else if any_special {
            if ov[i] != 1 || !out[i].is_nan() { return 3; }
        } else {
            if ov[i] != 1 { return 4; }
            let exp = match exact_stddev_exp(&obs) {
                Some(v) => { unsafe { EXACT_HITS += 1; } v }
                None => { unsafe { REF_HITS += 1; } ref_stddev(&obs) }
            };
            if exp == 0.0 {
                if out[i] != 0.0 { unsafe { LAST_BAD = (tag << 32) | i as u64 }; return 5; }
            } else {
                let u = ulp_err(out[i], exp);
                if u > *max_ulp { *max_ulp = u; }
                if !(u <= 32.0) { unsafe { LAST_BAD = (tag << 32) | i as u64; MAX_ULP_STDDEV_FLOAT = u; LAST_GOT = out[i]; LAST_EXP = exp; } return 6; }
            }
            if out[i].is_nan() || out[i] < 0.0 { return 7; } // must be finite/>=0
            if out[i] == 0.0 && out[i].is_sign_negative() { return 8; }
        }
        i += sample;
    }
    0
}

#[no_mangle]
pub extern "C" fn s18_float_stddev() -> i32 {
    let mut max_ulp = 0.0f64;
    let mut rng = Rng(42);
    // constant and nearly constant
    let constant = vec![7.0f64; 2000];
    let nearly: Vec<f64> = (0..2000).map(|_| 1e8 + (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e-3).collect();
    // strong compensation: big alternating terms plus a small residual
    let comp: Vec<f64> = (0..2000).map(|i| if i % 2 == 0 { 1e8 } else { -1e8 } + (i as f64) * 1e-4).collect();
    // large / small / subnormal
    let large: Vec<f64> = (0..2000).map(|_| (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e150).collect();
    let small: Vec<f64> = (0..2000).map(|_| (rng.next() as f64 / u64::MAX as f64 - 0.5) * 1e-150).collect();
    let subn: Vec<f64> = (0..2000).map(|_| f64::from_bits(1 + (rng.next() % 1000))).collect();
    // NaN / inf / NULL
    let mixed: Vec<f64> = (0..2000).map(|i| match i % 7 {
        0 => f64::NAN, 1 => f64::INFINITY, 2 => f64::NEG_INFINITY, _ => (i as f64) * 0.5 }).collect();
    let mixed_valid: Vec<u8> = (0..2000).map(|i| (i % 5 != 0) as u8).collect();
    // long sequence with repeated sliding updates of big terms
    let long: Vec<f64> = (0..200_000).map(|i| match i % 400 {
        j if j < 2 => 1e12,
        j if j == 200 || j == 201 => -1e12,
        _ => 1.0 + (i % 13) as f64 * 0.25 }).collect();

    let ones = vec![1u8; 2000];
    for (fx, vd, w, mp, sm) in [
        (&constant, &ones, 100, 100, 7),
        (&nearly, &ones, 50, 50, 7),
        (&comp, &ones, 200, 200, 7),
        (&large, &ones, 80, 80, 7),
        (&small, &ones, 80, 80, 7),
        (&subn, &ones, 60, 60, 7),
        (&mixed, &mixed_valid, 30, 1, 1),
        (&mixed, &mixed_valid, 30, 30, 1),
    ] {
        let rc = sd_float_check(fx, vd, w, mp, sm, &mut max_ulp, w as u64);
        if rc != 0 { return rc; }
    }
    // degenerate windows: w=1 -> 0; a single valid observation -> 0
    let mut o = [0f64; 4];
    let mut v = [0u8; 4];
    if rolling_stddev_float(&[1.0f64, 2.0, 3.0, 4.0], &[1, 1, 1, 1], spec(1, 1), &mut o, &mut v) != OK { return 10; }
    if o.iter().any(|&x| x != 0.0) { return 11; }
    let long_ones = vec![1u8; long.len()];
    let rc = sd_float_check(&long, &long_ones, 300, 300, 97, &mut max_ulp, 999);
    if rc != 0 { return 12 + rc; }
    unsafe { MAX_ULP_STDDEV_FLOAT = max_ulp; }
    0
}

#[no_mangle]
pub extern "C" fn report_max_ulp_stddev_float() -> f64 {
    unsafe { MAX_ULP_STDDEV_FLOAT }
}

#[no_mangle]
pub extern "C" fn report_last_bad() -> u64 {
    unsafe { LAST_BAD }
}

/// Exact sum as a Shewchuk expansion (exact for ANY f64 sequence).
fn oracle_exp_grow(e: &mut Vec<f64>, b: f64) {
    let mut q = b;
    let mut out = Vec::new();
    for &ei in e.iter() {
        let (s, err) = two_sum(q, ei);
        if err != 0.0 { out.push(err); }
        q = s;
    }
    out.push(q);
    *e = out;
}

fn oracle_exp_value(e: &[f64]) -> f64 {
    e.iter().sum()
}

/// Exact-variance stddev for ANY window of finite f64 values.
///
/// c is an arbitrary f64 approximation of the mean; the identity
///   sum((x-c)^2) = k*var + (sum(x-c))^2 / k
/// holds for every c, so var = (Q2 - E^2/k)/k with E and Q2 as EXACT
/// expansion sums. The only rounding is y = x - c (second order: its error
/// enters var through 2*y*delta) and the final f64 conversions.
/// Independent power-of-two scaling: repeated exact *2 / /2 steps.
///
/// `exact` is false when a step rounds (halving an odd subnormal) or could
/// overflow - callers compare only when it is true.
fn oracle_scale(v: f64, e0: i32) -> (f64, bool) {
    let mut x = v;
    let mut exact = true;
    let mut e = e0;
    while e > 0 {
        if x != 0.0 && x.abs() < f64::MIN_POSITIVE && (x.to_bits() & 1) != 0 {
            exact = false;
        }
        x /= 2.0;
        e -= 1;
    }
    while e < 0 {
        if x.abs() > f64::MAX / 2.0 {
            exact = false;
        }
        x *= 2.0;
        e += 1;
    }
    (x, exact)
}

fn exact_stddev_exp(vals: &[f64]) -> Option<f64> {
    let k = vals.len();
    if k == 0 { return Some(0.0); }
    if k == 1 { return Some(0.0); }
    if vals.iter().any(|v| !v.is_finite()) { return None; }
    // exact power-of-two rescale so subnormals do not underflow the shift.
    // Deliberately NOT scale_down/pow2_any: the oracle must not share the
    // primitive it is checking (that sharing hid a defect for a whole round).
    let smax = vals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let e0 = if smax > 0.0 { floor_log2(smax) } else { 0 };
    let scaled: Vec<f64> = vals.iter().map(|&v| oracle_scale(v, e0).0).collect();
    let vals = &scaled[..];
    let c = vals.iter().sum::<f64>() / k as f64;
    let mut e_sum: Vec<f64> = Vec::new();
    let mut e_sq: Vec<f64> = Vec::new();
    for &x in vals {
        let y = x - c;
        oracle_exp_grow(&mut e_sum, y);
        let (p, pe) = two_prod(y, y);
        oracle_exp_grow(&mut e_sq, p);
        oracle_exp_grow(&mut e_sq, pe);
    }
    let es = oracle_exp_value(&e_sum);
    let q2 = oracle_exp_value(&e_sq);
    let kf = k as f64;
    let var = (q2 - es * es / kf) / kf;
    let sd = if var <= 0.0 { 0.0 } else { var.sqrt() };
    Some(oracle_scale(sd, -e0).0)
}

#[no_mangle]
pub extern "C" fn report_oracle_hits() -> u64 {
    unsafe { (EXACT_HITS << 32) | REF_HITS }
}

#[no_mangle]
pub extern "C" fn report_last_got() -> f64 {
    unsafe { LAST_GOT }
}

#[no_mangle]
pub extern "C" fn report_last_exp() -> f64 {
    unsafe { LAST_EXP }
}


#[no_mangle]
pub extern "C" fn s19_audit_probes() -> i32 {
    // (1) MIXED dynamic range: 1e150 together with subnormals in one window.
    let mut vals = vec![1e150f64, -1e150];
    vals.extend((0..50).map(|i| f64::from_bits(1 + i % 1000)));
    vals.push(1e150);
    let n = vals.len();
    let mut out = vec![0f64; n];
    let mut ov = vec![0u8; n];
    if rolling_stddev_float(&vals, &vec![1u8; n], spec(60, 1), &mut out, &mut ov) != OK {
        return 1;
    }
    // the variance is dominated by 1e150 terms; the subnormal contribution is
    // below 2^-2148 relative, i.e. far below 1 ulp of the result.
    let mut max_ulp = 0.0f64;
    for i in 59..n {
        let lo = i + 1 - 60;
        let obs: Vec<f64> = vals[lo..=i].to_vec();
        if let Some(exp) = exact_stddev_exp(&obs) {
            if exp > 0.0 {
                let u = ulp_err(out[i], exp);
                if u > max_ulp { max_ulp = u; }
                if !(u <= 32.0) { return 2; }
            }
        }
    }
    unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(max_ulp); }

    // (2) FALLBACK: prove it is ACTIVATED through the real dispatch (a
    // constant window makes the indicator trip: num == 0), and prove its
    // ACCURACY against the independently computed Fraction value
    //   0.00014430857379033794  (0x1.2ea3135bd9114p-13)
    // for the nearly-constant window 1e8 + i*1e-5, w=50.
    let before = STDDEV_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed);
    let constant = [3.0f64; 40];
    let mut co = vec![0f64; 40];
    let mut cv = vec![0u8; 40];
    if rolling_stddev_float(&constant, &vec![1u8; 40], spec(40, 1), &mut co, &mut cv) != OK {
        return 3;
    }
    if STDDEV_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed) == before {
        return 4; // dispatch never reached the fallback
    }
    let nearly: Vec<f64> = (0..50).map(|i| 1e8 + i as f64 * 1e-5).collect();
    let refv = exact_window_stddev(&nearly, &vec![1u8; 50], 0, 49);
    let expected = 0.00014430857379033794f64; // Fraction oracle, independent
    let ref_ulp = ulp_err(refv, expected);
    unsafe { LAST_GOT = ref_ulp; }
    if !(ref_ulp <= 32.0) {
        return 5;
    }

    // (3) ANCHOR boundary: a window crossing row 256 compared at rows 255/256/257.
    let data: Vec<f64> = (0..600).map(|i| 1e6 + (i as f64) * 0.5).collect();
    let ones = vec![1u8; 600];
    let mut o2 = vec![0f64; 600];
    let mut v2 = vec![0u8; 600];
    if rolling_stddev_float(&data, &ones, spec(300, 1), &mut o2, &mut v2) != OK { return 4; }
    for i in [254usize, 255, 256, 257, 299, 300] {
        let lo = (i + 1).saturating_sub(300);
        let obs: Vec<f64> = data[lo..=i].to_vec();
        let exp = exact_stddev_exp(&obs).unwrap();
        let u = ulp_err(o2[i], exp);
        unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(u); }
        if !(u <= 32.0) { return 5; }
    }

    // (4) SPECIAL values: pin each combination (valid NaN wins, k>=mp).
    let mut so = vec![0f64; 5];
    let mut sv = vec![0u8; 5];
    let special = [f64::INFINITY, f64::NEG_INFINITY, 1.0, f64::NAN, 2.0];
    if rolling_stddev_float(&special, &[1, 1, 1, 1, 1], spec(3, 1), &mut so, &mut sv) != OK {
        return 6;
    }
    // row2: inf, -inf, 1 -> NaN (undefined variance) but VALID
    if !so[2].is_nan() || sv[2] != 1 { return 7; }
    // row4: NaN, 2 -> NaN valid
    if !so[4].is_nan() || sv[4] != 1 { return 8; }
    // NULL vs undefined: a window below min_periods is NULL, not NaN
    if rolling_stddev_float(&[f64::INFINITY, 1.0], &[1, 0], spec(2, 2), &mut so[..2], &mut sv[..2]) != OK {
        return 9;
    }
    if sv[1] != 0 || so[1] != 0.0 { return 10; }

    // (5) ULP near zero / subnormal transition: expected subnormal values.
    let tiny_sd = [f64::from_bits(1), f64::from_bits(3)];
    let mut to = [0f64; 2];
    let mut tv = [0u8; 2];
    if rolling_stddev_float(&tiny_sd, &[1, 1], spec(2, 2), &mut to, &mut tv) != OK { return 11; }
    if let Some(exp) = exact_stddev_exp(&tiny_sd) {
        if exp > 0.0 && !(ulp_err(to[1], exp) <= 32.0) { return 12; }
    }
    0
}


#[no_mangle]
pub extern "C" fn s20_fallback_battery() -> i32 {
    let ones = |n: usize| vec![1u8; n];
    // (1) LONG window: catches any hidden truncation of the expansion.
    let mut rng = Rng(11);
    let long: Vec<f64> = (0..4096)
        .map(|_| rng.next() as f64 / u64::MAX as f64 - 0.5)
        .collect();
    let v = exact_window_stddev(&long, &ones(4096), 0, 4095);
    let e = exact_stddev_exp(&long).unwrap();
    unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(ulp_err(v, e)); }
    if !(ulp_err(v, e) <= 32.0) { unsafe { LAST_GOT = v; LAST_EXP = e; } return 1; }

    // (2) E^2/k subtraction: nearly constant, different offsets.
    for off in [1e8f64, 1e16, 1e-8, 1e150, 1e-300] {
        let vals: Vec<f64> = (0..50).map(|i| off + i as f64 * off * 1e-12).collect();
        let v = exact_window_stddev(&vals, &ones(50), 0, 49);
        let e = exact_stddev_exp(&vals).unwrap();
        if e > 0.0 { unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(ulp_err(v, e)); } }
        if e > 0.0 && !(ulp_err(v, e) <= 32.0) { unsafe { LAST_GOT = v; LAST_EXP = e; } return 2; }
    }

    // (3) SPECIAL values: inf/NaN never become c and never leak in.
    let with_inf = [f64::INFINITY, 1.0, 2.0, f64::NEG_INFINITY, 3.0];
    let without = [1.0f64, 2.0, 3.0];
    let a = exact_window_stddev(&with_inf, &ones(5), 0, 4);
    let b = exact_window_stddev(&without, &ones(3), 0, 2);
    unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(ulp_err(a, b)); }
    if !(ulp_err(a, b) <= 32.0) { return 3; }
    let mut o = [0f64; 2];
    let mut ov = [0u8; 2];
    if rolling_stddev_float(&[f64::INFINITY, 1.0], &[1, 1], spec(2, 2), &mut o, &mut ov) != OK {
        return 4;
    }
    if !o[1].is_nan() || ov[1] != 1 { return 5; } // undefined is VALID NaN, not NULL

    // (4) ACTIVATION on the nearly-constant shape that caused D1: the
    // fallback is exercised directly there (ULP checked in s19 against the
    // Fraction value), and the constant window proves dispatch in s19.

    // (5) ADVERSARIAL: the first value is a huge outlier and k is large, so
    // E is huge and `Q - E^2/k` cancels. Fraction oracle, computed on the
    // host with Python integers (independent of every Rust routine):
    // 1562309.2534937654
    let mut outlier = vec![0.0f64; 4096];
    outlier[0] = 1e8;
    let v = exact_window_stddev(&outlier, &ones(4096), 0, 4095);
    unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(ulp_err(v, 1562309.2534937654f64)); }
    if !(ulp_err(v, 1562309.2534937654f64) <= 32.0) { return 6; }

    // (6) EXTREME magnitudes: the fallback must rescale before squaring.
    let extreme: [(Vec<f64>, usize); 3] = [
        (vec![1e200, -1e200, 1e200, -1e200], 4),
        (vec![1e308, -1e308], 2),
        (vec![1e-200, 2e-200, 3e-200], 3),
    ];
    for (fx, _w) in extreme {
        let v = exact_window_stddev(&fx, &ones(fx.len()), 0, fx.len() - 1);
        let e = exact_stddev_exp(&fx).unwrap();
        let u = ulp_err(v, e);
        unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(u); }
        if !(u <= 32.0) { return 7; }
    }
    0
}


#[no_mangle]
pub extern "C" fn s21_expansion_ops() -> i32 {
    // scale_expansion on a mixed-magnitude expansion
    let e = [1.0f64, 1e-17, 1e-34];
    let sc = scale_expansion(&e, 3.0);
    if exp_value(&sc) != 3.0f64 { return 1; }
    // multiply_expansion: short
    let m2 = multiply_expansion(&[2.0, 1e-16], &[2.0, 1e-16]);
    if exp_value(&m2) != 4.0f64 { return 2; }
    // multiply_expansion: long representation, mixed magnitudes
    let ml = multiply_expansion(&[1.0, 1e-17, 1e-34, 1e-51].map(|v: f64| v), &[1.0, 1e-17, 1e-34, 1e-51].map(|v: f64| v));
    if exp_value(&ml) != 1.0f64 { return 3; }
    // kQ - E^2 with exact expansion subtraction (the counterexample's core)
    let q = 4.0 as f64;
    let mut qe = Vec::new();
    exp_grow(&mut qe, q);
    let mut ee = Vec::new();
    exp_grow(&mut ee, 2.0f64);
    let kq = multiply_expansion(&qe, &[3.0]);
    let e2 = multiply_expansion(&ee, &ee);
    let mut num = kq;
    for &v in e2.iter() { exp_grow(&mut num, -v); }
    if exp_value(&num) != 8.0f64 { return 4; }
    0
}

#[no_mangle]
pub extern "C" fn s22_scale_range() -> i32 {
    // pow2_any over the WHOLE exponent domain [-1074, 1023]
    for e in -1074..=1023 {
        let (want, exact) = oracle_scale(1.0, -e);
        if !exact || pow2_any(e) != want {
            return 1;
        }
    }
    // scale_down over the whole e0 domain for representative values, checked
    // only where the exact result is representable (the oracle says so)
    let vals = [1.0f64, 0.5, 1.5, 3.0e-300, 1e308, f64::MAX,
                f64::MIN_POSITIVE, f64::from_bits(1)];
    for &v in vals.iter() {
        for e0 in -1074..=1023 {
            let (want, exact) = oracle_scale(v, e0);
            if exact && scale_down(v, e0) != want {
                return 2;
            }
        }
    }
    // transitions around the normal/subnormal edge, both directions
    for &v in vals.iter() {
        for &e0 in &[-1074, -1073, -1023, -1022, -1021, -1, 0, 1, 1022, 1023] {
            let (want, exact) = oracle_scale(v, e0);
            if exact && scale_down(v, e0) != want {
                return 3;
            }
        }
    }
    // the documented counterexample: 1e308 has floor_log2 1023
    if scale_down(1e308, 1023) == 0.0 {
        return 4;
    }
    0
}

#[no_mangle]
pub extern "C" fn s23_stddev_contract() -> i32 {
    // (1) A window with exactly ONE valid observation answers EXACTLY zero.
    // Alternating validity with w=2 keeps k == 1 at every row, and the
    // alternating magnitudes force anchor rebuilds on nearly every row.
    let n = 700usize;
    let mut vals = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for i in 0..n {
        vals.push(if i % 2 == 0 { 1e8 + i as f64 } else { 1e-8 * (i as f64 + 1.0) });
        valid.push(if i % 2 == 0 { 1u8 } else { 0 });
    }
    let mut out = vec![0.0f64; n];
    let mut ov = vec![0u8; n];
    if rolling_stddev_float(&vals, &valid, spec(2, 1), &mut out, &mut ov) != OK {
        return 1;
    }
    for i in 0..n {
        if ov[i] != 0 && out[i] != 0.0 {
            return 2;
        }
    }
    // (2) Long mixed-magnitude run across anchor boundaries against the
    // independent exact oracle.
    let mut vals = Vec::with_capacity(600);
    for i in 0..600 {
        let mag = if i % 3 == 0 { 1e8 } else if i % 3 == 1 { 1.0 } else { 1e-8 };
        vals.push((i as f64).sin() * mag);
    }
    let valid = vec![1u8; 600];
    let mut out = vec![0.0f64; 600];
    let mut ov = vec![0u8; 600];
    if rolling_stddev_float(&vals, &valid, spec(13, 1), &mut out, &mut ov) != OK {
        return 3;
    }
    for i in 12..600 {
        let e = exact_stddev_exp(&vals[i + 1 - 13..=i]).unwrap();
        let u = ulp_err(out[i], e);
        unsafe { MAX_ULP_STDDEV_FLOAT = MAX_ULP_STDDEV_FLOAT.max(u); }
        if !(u <= 32.0) {
            return 4;
        }
    }
    0
}
