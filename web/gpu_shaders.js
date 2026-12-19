// WGSL for the WebGPU GS renderer (see web/gpu.js and src/gs/gpu.rs).
//
// GS local memory lives in one storage buffer of 1M 32-bit words in its native swizzled
// layout; every function here mirrors the software renderer in src/gs/*.rs.

// ---- swizzle addressing (src/gs/vram.rs) ------------------------------------------------
// Layout ids: 0 CT32, 1 Z32, 2 CT16, 3 CT16S, 4 Z16, 5 Z16S, 6 T8, 7 T4.
const ADDR = /* wgsl */ `
fn bt32(bx: u32, by: u32) -> u32 {
  return (bx & 1u) | ((by & 1u) << 1u) | (((bx >> 1u) & 1u) << 2u) | ((by >> 1u) << 3u) | ((bx >> 2u) << 4u);
}
fn bt16(bx: u32, by: u32) -> u32 {
  return (by & 1u) | ((bx & 1u) << 1u) | (((by >> 1u) & 1u) << 2u) | ((bx >> 1u) << 3u) | ((by >> 2u) << 4u);
}
fn bt16s(bx: u32, by: u32) -> u32 {
  return (by & 1u) | ((bx & 1u) << 1u) | (((by >> 2u) & 1u) << 2u) | (((by >> 1u) & 1u) << 3u) | ((bx >> 1u) << 4u);
}
fn col32(x: u32, y: u32) -> u32 {
  return (x & 1u) | ((y & 1u) << 1u) | ((x >> 1u) << 2u) | ((y >> 1u) << 4u);
}
fn col16(x: u32, y: u32) -> u32 {
  return ((x >> 3u) & 1u) | ((x & 1u) << 1u) | (((x >> 1u) & 3u) << 3u) | ((y & 1u) << 2u) | ((y >> 1u) << 5u);
}
fn col8(x: u32, y: u32) -> u32 {
  let sw = ((y >> 1u) ^ (y >> 2u)) & 1u;
  let xs = x ^ (sw << 2u);
  return (y >> 2u) * 64u + (((xs & 1u) << 2u) | (((xs >> 1u) & 3u) << 4u) | ((xs >> 3u) << 1u)) + ((y & 1u) << 3u) + ((y >> 1u) & 1u);
}
fn col4(x: u32, y: u32) -> u32 {
  let sw = ((y >> 1u) ^ (y >> 2u)) & 1u;
  let xs = x ^ (sw << 2u);
  return (y >> 2u) * 128u + (((xs & 1u) << 3u) | (((xs >> 1u) & 3u) << 5u) | ((xs >> 3u) << 1u)) + ((y & 1u) << 4u) + ((y >> 1u) & 1u);
}
// Unit address (word / halfword / byte / nibble, per layout) of pixel (x, y).
fn addr(lay: u32, bp: u32, bw: u32, x0: u32, y0: u32) -> u32 {
  let x = x0 & 0x7FFu;
  let y = y0 & 0x7FFu;
  if (lay <= 1u) {
    let page = (x >> 6u) + (y >> 5u) * bw;
    var blk = bt32((x >> 3u) & 7u, (y >> 3u) & 3u);
    if (lay == 1u) { blk = blk ^ 24u; }
    return ((bp << 6u) + (page << 11u) + ((blk << 6u) | col32(x & 7u, y & 7u))) & 0xFFFFFu;
  }
  if (lay <= 5u) {
    let page = (x >> 6u) + (y >> 6u) * bw;
    var blk = select(bt16((x >> 4u) & 3u, (y >> 3u) & 7u), bt16s((x >> 4u) & 3u, (y >> 3u) & 7u), lay == 3u || lay == 5u);
    if (lay >= 4u) { blk = blk ^ 24u; }
    return ((bp << 7u) + (page << 12u) + ((blk << 7u) | col16(x & 15u, y & 7u))) & 0x1FFFFFu;
  }
  let ppr = bw >> 1u;
  if (lay == 6u) {
    let page = (x >> 7u) + (y >> 6u) * ppr;
    let blk = bt32((x >> 4u) & 7u, (y >> 4u) & 3u);
    return ((bp << 8u) + (page << 13u) + ((blk << 8u) | col8(x & 15u, y & 15u))) & 0x3FFFFFu;
  }
  let page = (x >> 7u) + (y >> 7u) * ppr;
  let blk = bt16((x >> 5u) & 3u, (y >> 4u) & 7u);
  return ((bp << 9u) + (page << 14u) + ((blk << 9u) | col4(x & 31u, y & 15u))) & 0x7FFFFFu;
}
fn layout_of(psm: u32) -> u32 {
  switch (psm) {
    case 0x30u, 0x31u: { return 1u; }
    case 0x02u: { return 2u; }
    case 0x0Au: { return 3u; }
    case 0x32u: { return 4u; }
    case 0x3Au: { return 5u; }
    case 0x13u: { return 6u; }
    case 0x14u: { return 7u; }
    default: { return 0u; }
  }
}
fn expand16(c: u32, ta0: u32, ta1: u32, aem: bool) -> u32 {
  let rgb = ((c & 0x1Fu) << 3u) | (((c >> 5u) & 0x1Fu) << 11u) | (((c >> 10u) & 0x1Fu) << 19u);
  var a = ta0;
  if ((c & 0x8000u) != 0u) { a = ta1; } else if (aem && c == 0u) { a = 0u; }
  return rgb | (a << 24u);
}
`;

const PARAMS = /* wgsl */ `
struct Params { w: array<vec4<u32>, 16> }
@group(0) @binding(0) var<uniform> P: Params;
fn pw(i: u32) -> u32 { return P.w[i >> 2u][i & 3u]; }
`;

export const F64_WGSL = /* wgsl */ `
// ---- exact IEEE binary64 arithmetic on u32 pairs (round to nearest, ties to even) ----------
// The software rasteriser evaluates triangle attributes in f64 (src/gs/draw.rs draw_triangle:
// row start a0 + gx * fx + gy * fy, then one addition per pixel); WGSL has no f64, so these
// functions reproduce the same results bit for bit. Values are vec2<u32>(low word, high word) of
// the IEEE encoding; 64-bit integers likewise. Results below the normal range (|v| < 2^-1022)
// are flushed to zero (subnormal inputs are handled); nothing the GS computes gets there.
fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn u64_eq(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x == b.x && a.y == b.y; }
fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
  if (n == 0u) { return a; }
  if (n >= 64u) { return vec2<u32>(0u); }
  if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }
  return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
  if (n == 0u) { return a; }
  if (n >= 64u) { return vec2<u32>(0u); }
  if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
// Shift right; bit 0 of the result is set if any bit shifted out was set (sticky).
fn u64_shr_s(a: vec2<u32>, n: u32) -> vec2<u32> {
  if (n == 0u) { return a; }
  if (n >= 64u) { return vec2<u32>(select(0u, 1u, a.x != 0u || a.y != 0u), 0u); }
  let r = u64_shr(a, n);
  let lost = !u64_eq(u64_shl(r, n), a);
  return vec2<u32>(r.x | select(0u, 1u, lost), r.y);
}
fn u64_clz(a: vec2<u32>) -> u32 {
  if (a.y != 0u) { return countLeadingZeros(a.y); }
  return 32u + countLeadingZeros(a.x);
}
fn mul32(a: u32, b: u32) -> vec2<u32> {
  let al = a & 0xFFFFu;
  let ah = a >> 16u;
  let bl = b & 0xFFFFu;
  let bh = b >> 16u;
  let ll = al * bl;
  let lh = al * bh;
  let hl = ah * bl;
  let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
  return vec2<u32>((ll & 0xFFFFu) | (mid << 16u), ah * bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}
// a * n for n < 2^11 and a < 2^53 (no overflow).
fn u64_mul_small(a: vec2<u32>, n: u32) -> vec2<u32> {
  let lo = mul32(a.x, n);
  return vec2<u32>(lo.x, lo.y + a.y * n);
}

// Unpacked value: sign, exponent, 53-bit significand (bit 52 set), class (0 zero, 1 finite,
// 2 infinite, 3 NaN).
struct F64 { s: u32, e: i32, m: vec2<u32>, c: u32 }
const F_NAN = vec2<u32>(0u, 0x7FF80000u);
const F_ONE = vec2<u32>(0u, 0x3FF00000u);
fn f_unpack(b: vec2<u32>) -> F64 {
  let s = b.y >> 31u;
  let ex = (b.y >> 20u) & 0x7FFu;
  let m = vec2<u32>(b.x, b.y & 0xFFFFFu);
  if (ex == 0x7FFu) { return F64(s, 0, m, select(2u, 3u, m.x != 0u || m.y != 0u)); }
  if (ex == 0u) {
    if (m.x == 0u && m.y == 0u) { return F64(s, 0, m, 0u); }
    let lz = u64_clz(m) - 11u;
    return F64(s, -1022 - i32(lz), u64_shl(m, lz), 1u);
  }
  return F64(s, i32(ex) - 1023, vec2<u32>(m.x, m.y | 0x100000u), 1u);
}
// Encoding of sign / exponent / significand already in range.
fn f_bits(s: u32, e: i32, m: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(m.x, (s << 31u) | (u32(e + 1023) << 20u) | (m.y & 0xFFFFFu));
}
// Round x (significand with 3 extra bits: guard, round, sticky; bit 55 set) and encode.
fn f_round(s: u32, e0: i32, x: vec2<u32>) -> vec2<u32> {
  var e = e0;
  var m = u64_shr(x, 3u);
  let g = x.x & 7u;
  if (g > 4u || (g == 4u && (m.x & 1u) != 0u)) {
    m = u64_add(m, vec2<u32>(1u, 0u));
    if ((m.y >> 21u) != 0u) { m = u64_shr(m, 1u); e += 1; }
  }
  if (e > 1023) { return vec2<u32>(0u, (s << 31u) | 0x7FF00000u); }
  if (e < -1022) { return vec2<u32>(0u, s << 31u); }
  return f_bits(s, e, m);
}
fn f_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let A = f_unpack(a);
  let B = f_unpack(b);
  if (A.c == 3u || B.c == 3u) { return F_NAN; }
  if (A.c == 2u) {
    if (B.c == 2u && A.s != B.s) { return F_NAN; }
    return a;
  }
  if (B.c == 2u) { return b; }
  if (A.c == 0u) {
    if (B.c == 0u) { return vec2<u32>(0u, (A.s & B.s) << 31u); }
    return b;
  }
  if (B.c == 0u) { return a; }
  var X = A;
  var Y = B;
  if (B.e > A.e || (B.e == A.e && u64_lt(A.m, B.m))) { X = B; Y = A; }
  var mx = u64_shl(X.m, 3u);
  let my = u64_shr_s(u64_shl(Y.m, 3u), u32(X.e - Y.e));
  var e = X.e;
  if (X.s == Y.s) {
    mx = u64_add(mx, my);
    if ((mx.y >> 24u) != 0u) { mx = u64_shr_s(mx, 1u); e += 1; }
  } else {
    mx = u64_sub(mx, my);
    if (mx.x == 0u && mx.y == 0u) { return vec2<u32>(0u); }
    let lz = u64_clz(mx) - 8u;
    mx = u64_shl(mx, lz);
    e -= i32(lz);
  }
  return f_round(X.s, e, mx);
}
fn f_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let A = f_unpack(a);
  let B = f_unpack(b);
  let s = A.s ^ B.s;
  if (A.c == 3u || B.c == 3u) { return F_NAN; }
  if (A.c == 2u || B.c == 2u) {
    if (A.c == 0u || B.c == 0u) { return F_NAN; }
    return vec2<u32>(0u, (s << 31u) | 0x7FF00000u);
  }
  if (A.c == 0u || B.c == 0u) { return vec2<u32>(0u, s << 31u); }
  var e = A.e + B.e;
  let p00 = mul32(A.m.x, B.m.x);
  let p01 = mul32(A.m.x, B.m.y);
  let p10 = mul32(A.m.y, B.m.x);
  let p11 = mul32(A.m.y, B.m.y);
  let mid = u64_add(u64_add(vec2<u32>(p00.y, 0u), vec2<u32>(p01.x, 0u)), vec2<u32>(p10.x, 0u));
  let hi = u64_add(u64_add(u64_add(p11, vec2<u32>(p01.y, 0u)), vec2<u32>(p10.y, 0u)), vec2<u32>(mid.y, 0u));
  // Product (hi.y, hi.x, mid.x, p00.x) in [2^104, 2^106): keep 56 bits.
  var sh = 17u;
  if ((hi.y >> 9u) != 0u) { sh = 18u; e += 1; }
  let w1 = mid.x;
  let x = vec2<u32>((w1 >> sh) | (hi.x << (32u - sh)), (hi.x >> sh) | (hi.y << (32u - sh)));
  let sticky = p00.x != 0u || (w1 & ((1u << sh) - 1u)) != 0u;
  return f_round(s, e, vec2<u32>(x.x | select(0u, 1u, sticky), x.y));
}
fn f_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let A = f_unpack(a);
  let B = f_unpack(b);
  let s = A.s ^ B.s;
  if (A.c == 3u || B.c == 3u || (A.c == 2u && B.c == 2u) || (A.c == 0u && B.c == 0u)) { return F_NAN; }
  if (A.c == 2u || B.c == 0u) { return vec2<u32>(0u, (s << 31u) | 0x7FF00000u); }
  if (A.c == 0u || B.c == 2u) { return vec2<u32>(0u, s << 31u); }
  var e = A.e - B.e;
  var r = A.m;
  if (u64_lt(r, B.m)) { r = u64_shl(r, 1u); e -= 1; }
  var q = vec2<u32>(0u);
  for (var i = 0u; i < 56u; i++) {
    q = u64_shl(q, 1u);
    if (!u64_lt(r, B.m)) { r = u64_sub(r, B.m); q.x = q.x | 1u; }
    r = u64_shl(r, 1u);
  }
  if (r.x != 0u || r.y != 0u) { q.x = q.x | 1u; }
  return f_round(s, e, q);
}
// a * 2^k (exact for the GS's ranges).
fn f_mul_pow2(a: vec2<u32>, k: i32) -> vec2<u32> {
  let A = f_unpack(a);
  if (A.c != 1u) { return a; }
  let e = A.e + k;
  if (e > 1023) { return vec2<u32>(0u, (A.s << 31u) | 0x7FF00000u); }
  if (e < -1022) { return vec2<u32>(0u, A.s << 31u); }
  return f_bits(A.s, e, A.m);
}
fn f_from_i32(v: i32) -> vec2<u32> {
  if (v == 0) { return vec2<u32>(0u); }
  let s = select(0u, 1u, v < 0);
  let a = select(u32(v), 0u - u32(v), v < 0);
  let e = 31u - countLeadingZeros(a);
  return f_bits(s, i32(e), u64_shl(vec2<u32>(a, 0u), 52u - e));
}
// Rust \`v as i32\` (truncation, saturating, NaN -> 0).
fn f_trunc_i32(a: vec2<u32>) -> i32 {
  let A = f_unpack(a);
  if (A.c == 3u || A.c == 0u) { return 0; }
  if (A.c == 2u || A.e >= 31) { return select(2147483647, -2147483647 - 1, A.s != 0u); }
  if (A.e < 0) { return 0; }
  let mag = u64_shr(A.m, u32(52 - A.e)).x;
  return select(i32(mag), -i32(mag), A.s != 0u);
}
// Rust \`v.floor() as i32\`.
fn f_floor_i32(a: vec2<u32>) -> i32 {
  let A = f_unpack(a);
  if (A.c == 3u || A.c == 0u) { return 0; }
  if (A.c == 2u || A.e >= 31) { return select(2147483647, -2147483647 - 1, A.s != 0u); }
  if (A.e < 0) { return select(0, -1, A.s != 0u); }
  let sh = u32(52 - A.e);
  let ip = u64_shr(A.m, sh);
  let mag = ip.x;
  if (A.s == 0u) { return i32(mag); }
  let frac = !u64_eq(u64_shl(ip, sh), A.m);
  return -i32(mag) - select(0, 1, frac);
}
// Rust \`v as u32\` (saturating, NaN and negatives -> 0).
fn f_to_u32(a: vec2<u32>) -> u32 {
  let A = f_unpack(a);
  if (A.c == 3u || A.c == 0u || A.s != 0u || (A.c == 1u && A.e < 0)) { return 0u; }
  if (A.c == 2u || A.e >= 32) { return 0xFFFFFFFFu; }
  return u64_shr(A.m, u32(52 - A.e)).x;
}
// v after k additions of sx (v += sx, each rounded), as the software rasteriser steps along a
// row. Within one binade every addition adds the same rounded multiple of the binade's ulp, so
// runs of additions are applied at once; additions that leave the binade, ties and special
// values are done one by one.
fn f_step(v0: vec2<u32>, sx: vec2<u32>, k0: u32) -> vec2<u32> {
  var v = v0;
  var k = k0;
  let S = f_unpack(sx);
  if (S.c == 0u) { return v; }
  for (var it = 0u; it < 4200u && k > 0u; it++) {
    let V = f_unpack(v);
    if (V.c != 1u || S.c != 1u || S.e > V.e) { v = f_add(v, sx); k -= 1u; continue; }
    // D = sx / ulp(v), rounded.
    let r = u32(V.e - S.e);
    var D = vec2<u32>(0u);
    var tie = false;
    if (r < 60u) {
      D = u64_shr(S.m, r);
      if (r > 0u) {
        let f = u64_sub(S.m, u64_shl(D, r));
        let half = u64_shl(vec2<u32>(1u, 0u), r - 1u);
        if (u64_lt(half, f)) { D = u64_add(D, vec2<u32>(1u, 0u)); } else if (u64_eq(f, half)) { tie = true; }
      }
    }
    if (tie) { v = f_add(v, sx); k -= 1u; continue; }
    let grow = V.s == S.s;
    // Additions stay in the binade while n * D < avail (shrinking: strictly above its bottom,
    // the result of the next smaller binade has a finer ulp).
    var avail: vec2<u32>;
    if (grow) { avail = u64_sub(vec2<u32>(0u, 0x200000u), V.m); } else { avail = u64_sub(V.m, vec2<u32>(0u, 0x100000u)); }
    if (D.x == 0u && D.y == 0u) {
      if (grow || avail.x != 0u || avail.y != 0u) { return v; }
      v = f_add(v, sx);
      k -= 1u;
      continue;
    }
    var n = k;
    if (!u64_lt(u64_mul_small(D, n), avail)) {
      let af = f32(avail.y) * 4294967296.0 + f32(avail.x);
      let df = f32(D.y) * 4294967296.0 + f32(D.x);
      n = u32(clamp(af / df, 0.0, f32(k)));
      while (n > 0u && !u64_lt(u64_mul_small(D, n), avail)) { n -= 1u; }
      while (n + 1u < k && u64_lt(u64_mul_small(D, n + 1u), avail)) { n += 1u; }
    }
    if (n > 0u) {
      let nd = u64_mul_small(D, n);
      v = f_bits(V.s, V.e, select(u64_sub(V.m, nd), u64_add(V.m, nd), grow));
      k -= n;
    }
    if (k > 0u) { v = f_add(v, sx); k -= 1u; }
  }
  return v;
}
`;

// ---- rasteriser + CLUT loads (plain u32 VRAM) -------------------------------------------
export const RASTER_WGSL = PARAMS + ADDR + F64_WGSL + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> vram: array<u32>;
@group(0) @binding(2) var<storage, read> prims: array<u32>;
@group(0) @binding(3) var<storage, read> states: array<u32>;
@group(0) @binding(4) var<storage, read> tiles: array<u32>;
@group(0) @binding(5) var<storage, read> tindex: array<u32>;
@group(0) @binding(6) var<storage, read_write> clut: array<u32>;

fn rd16(a: u32) -> u32 { return (vram[a >> 1u] >> ((a & 1u) << 4u)) & 0xFFFFu; }
fn wr16(a: u32, v: u32) {
  let i = a >> 1u;
  let s = (a & 1u) << 4u;
  vram[i] = (vram[i] & ~(0xFFFFu << s)) | ((v & 0xFFFFu) << s);
}
fn rd8(a: u32) -> u32 { return (vram[a >> 2u] >> ((a & 3u) << 3u)) & 0xFFu; }
fn rd4(a: u32) -> u32 { return (vram[a >> 3u] >> ((a & 7u) << 2u)) & 0xFu; }

// Draw state (src/gs/gpu.rs gpu_state).
var<private> S: array<u32, 16>;

fn fbp() -> u32 { return S[0] & 0x3FFFu; }
fn fbw() -> u32 { return (S[0] >> 14u) & 0x3Fu; }
fn flay() -> u32 { return (S[0] >> 20u) & 7u; }
fn zbp() -> u32 { return S[2] & 0x3FFFu; }
fn zlay() -> u32 { return (S[2] >> 20u) & 7u; }
fn fl(bit: u32) -> bool { return ((S[3] >> bit) & 1u) != 0u; }
fn fbits(bit: u32, n: u32) -> u32 { return (S[3] >> bit) & ((1u << n) - 1u); }
fn gbits(bit: u32, n: u32) -> u32 { return (S[4] >> bit) & ((1u << n) - 1u); }
fn fmt() -> u32 { return (S[4] >> 28u) & 3u; }
fn zfmt() -> u32 { return S[4] >> 30u; }
fn tme() -> bool { return fl(25u); }

fn row_ok(y: u32) -> bool {
  let m = gbits(17u, 2u);
  if (m == 2u) { return (y & 1u) != 0u; }
  if (m == 3u) { return (y & 1u) == 0u; }
  return true;
}

fn zmax() -> u32 {
  let f = zfmt();
  if (f == 1u) { return 0xFFFFFFu; }
  if (f == 2u) { return 0xFFFFu; }
  return 0xFFFFFFFFu;
}

// ---- texturing (src/gs/pixel.rs: wrap, texel, fetch, sample, bilinear) ----
fn wrap(c: i32, mode: u32, size: i32, mn: i32, mx: i32) -> i32 {
  switch (mode) {
    case 0u: { return c & (size - 1); }
    case 1u: { return min(max(c, 0), size - 1); }
    case 2u: { return min(max(c, mn), mx); }
    default: { return (c & mn) | mx; }
  }
}

fn pal(i: u32) -> u32 {
  let base = S[10] * 512u;
  let csa = (S[9] >> 17u) & 31u;
  if (((S[9] >> 16u) & 1u) != 0u) {
    let e = ((csa & 15u) * 16u + i) & 0xFFu;
    return (clut[base + e] & 0xFFFFu) | ((clut[base + e + 256u] & 0xFFFFu) << 16u);
  }
  return expand16(clut[base + ((csa * 16u + i) & 511u)], S[9] & 0xFFu, (S[9] >> 8u) & 0xFFu, gbits(27u, 1u) != 0u);
}

fn fetch(x: i32, y: i32) -> u32 {
  let t6 = S[6];
  let a = addr((t6 >> 20u) & 7u, t6 & 0x3FFFu, (t6 >> 14u) & 0x3Fu, u32(x), u32(y));
  let ta0 = S[9] & 0xFFu;
  switch (gbits(23u, 3u)) {
    case 0u: { return vram[a]; }
    case 1u: {
      let c = vram[a] & 0xFFFFFFu;
      var al = ta0;
      if (gbits(27u, 1u) != 0u && c == 0u) { al = 0u; }
      return c | (al << 24u);
    }
    case 2u: { return expand16(rd16(a), ta0, (S[9] >> 8u) & 0xFFu, gbits(27u, 1u) != 0u); }
    case 3u: { return pal(rd8(a)); }
    case 4u: { return pal(rd4(a)); }
    case 5u: { return pal(vram[a] >> 24u); }
    case 6u: { return pal((vram[a] >> 24u) & 0xFu); }
    default: { return pal(vram[a] >> 28u); }
  }
}

fn tsample(u0: i32, v0: i32) -> u32 {
  let wms = gbits(19u, 2u);
  let wmt = gbits(21u, 2u);
  let w = 1 << ((S[6] >> 23u) & 15u);
  let h = 1 << ((S[6] >> 27u) & 15u);
  let minu = i32(S[7] & 0x3FFu);
  let maxu = i32((S[7] >> 10u) & 0x3FFu);
  let minv = i32(S[8] & 0x3FFu);
  let maxv = i32((S[8] >> 10u) & 0x3FFu);
  if (!fl(28u)) {
    return fetch(wrap(u0 >> 4u, wms, w, minu, maxu), wrap(v0 >> 4u, wmt, h, minv, maxv));
  }
  let u = u0 - 8;
  let v = v0 - 8;
  let fu = u32(u & 15);
  let fv = u32(v & 15);
  let x0 = wrap(u >> 4u, wms, w, minu, maxu);
  let y0 = wrap(v >> 4u, wmt, h, minv, maxv);
  let c00 = fetch(x0, y0);
  if (fu == 0u && fv == 0u) { return c00; }
  let x1 = wrap((u >> 4u) + 1, wms, w, minu, maxu);
  let y1 = wrap((v >> 4u) + 1, wmt, h, minv, maxv);
  let M = 0x00FF00FFu;
  let w00 = (16u - fu) * (16u - fv);
  var rb = (c00 & M) * w00;
  var ga = ((c00 >> 8u) & M) * w00;
  if (fu != 0u) {
    let c = fetch(x1, y0);
    let wt = fu * (16u - fv);
    rb += (c & M) * wt;
    ga += ((c >> 8u) & M) * wt;
  }
  if (fv != 0u) {
    let c = fetch(x0, y1);
    let wt = (16u - fu) * fv;
    rb += (c & M) * wt;
    ga += ((c >> 8u) & M) * wt;
    if (fu != 0u) {
      let d = fetch(x1, y1);
      let wd = fu * fv;
      rb += (d & M) * wd;
      ga += ((d >> 8u) & M) * wd;
    }
  }
  return ((rb >> 8u) & M) | (ga & ~M);
}

// ---- pixel pipeline (src/gs/pixel.rs plot) ----
fn atest(m: u32, a: i32, r: i32) -> bool {
  switch (m) {
    case 0u: { return false; }
    case 1u: { return true; }
    case 2u: { return a < r; }
    case 3u: { return a <= r; }
    case 4u: { return a == r; }
    case 5u: { return a >= r; }
    case 6u: { return a > r; }
    default: { return a != r; }
  }
}
fn sel3(s: u32, cs: i32, cd: i32) -> i32 {
  if (s == 0u) { return cs; }
  if (s == 1u) { return cd; }
  return 0;
}
fn blend1(cs: i32, cd: i32, cc: i32) -> i32 {
  let a = sel3(fbits(13u, 2u), cs, cd);
  let b = sel3(fbits(15u, 2u), cs, cd);
  let d = sel3(fbits(19u, 2u), cs, cd);
  return (((a - b) * cc) >> 7u) + d;
}
fn mask16(m: u32) -> u32 {
  return ((m >> 3u) & 0x1Fu) | (((m >> 11u) & 0x1Fu) << 5u) | (((m >> 19u) & 0x1Fu) << 10u) | ((m >> 31u) << 15u);
}
fn rd_fb(f: u32, a: u32) -> u32 {
  if (f == 2u) { return rd16(a); }
  return vram[a];
}

fn plot(x: u32, y: u32, z: u32, col: vec4<i32>, fog: i32, u: i32, v: i32) {
  var r = col.x;
  var g = col.y;
  var b = col.z;
  var a = col.w;
  if (tme()) {
    let t = tsample(u, v);
    let tr = i32(t & 0xFFu);
    let tg = i32((t >> 8u) & 0xFFu);
    let tb = i32((t >> 16u) & 0xFFu);
    let ta = i32(t >> 24u);
    let tcc = fl(29u);
    switch (fbits(30u, 2u)) {
      case 0u: {
        r = min((tr * r) >> 7u, 255); g = min((tg * g) >> 7u, 255); b = min((tb * b) >> 7u, 255);
        if (tcc) { a = min((ta * a) >> 7u, 255); }
      }
      case 1u: {
        r = tr; g = tg; b = tb;
        if (tcc) { a = ta; }
      }
      case 2u: {
        r = min(((tr * r) >> 7u) + a, 255); g = min(((tg * g) >> 7u) + a, 255); b = min(((tb * b) >> 7u) + a, 255);
        if (tcc) { a = min(ta + a, 255); }
      }
      default: {
        r = min(((tr * r) >> 7u) + a, 255); g = min(((tg * g) >> 7u) + a, 255); b = min(((tb * b) >> 7u) + a, 255);
        if (tcc) { a = ta; }
      }
    }
  }
  if (fl(24u)) {
    let fc = S[5];
    r = (fog * r + (255 - fog) * i32(fc & 0xFFu)) >> 8u;
    g = (fog * g + (255 - fog) * i32((fc >> 8u) & 0xFFu)) >> 8u;
    b = (fog * b + (255 - fog) * i32((fc >> 16u) & 0xFFu)) >> 8u;
  }
  var fb_on = true;
  var z_on = fl(3u);
  var fbmsk = S[1];
  if (fl(4u) && !atest(fbits(5u, 3u), a, i32(gbits(0u, 8u)))) {
    switch (fbits(8u, 2u)) {
      case 0u: { return; }
      case 1u: { z_on = false; }
      case 2u: { fb_on = false; }
      default: { z_on = false; fbmsk = fbmsk | 0xFF000000u; }
    }
  }
  let f = fmt();
  let fa = addr(flay(), fbp(), fbw(), x, y);
  var dst = 0u;
  var have = false;
  if (fl(10u) && f != 1u) {
    dst = rd_fb(f, fa);
    have = true;
    var bit = (dst >> 31u) != 0u;
    if (f == 2u) { bit = (dst & 0x8000u) != 0u; }
    if (bit != fl(11u)) { return; }
  }
  if (fl(0u)) {
    let ztst = fbits(1u, 2u);
    if (ztst == 0u) { return; }
    if (ztst >= 2u || z_on) {
      let za = addr(zlay(), zbp(), fbw(), x, y);
      let zf = zfmt();
      if (ztst >= 2u) {
        var zd = vram[za];
        if (zf == 2u) { zd = rd16(za); } else if (zf == 1u) { zd = zd & 0xFFFFFFu; }
        var zpass = z > zd;
        if (ztst == 2u) { zpass = z >= zd; }
        if (!zpass) { return; }
      }
      if (z_on) {
        if (zf == 2u) { wr16(za, z); }
        else if (zf == 1u) { vram[za] = (vram[za] & 0xFF000000u) | (z & 0xFFFFFFu); }
        else { vram[za] = z; }
      }
    }
  }
  if (!fb_on) { return; }
  if (fl(12u) && (!fl(21u) || a >= 0x80)) {
    if (!have) { dst = rd_fb(f, fa); have = true; }
    var dr = i32(dst & 0xFFu);
    var dg = i32((dst >> 8u) & 0xFFu);
    var db = i32((dst >> 16u) & 0xFFu);
    var da = i32(dst >> 24u);
    if (f == 2u) {
      dr = i32((dst & 0x1Fu) << 3u);
      dg = i32(((dst >> 5u) & 0x1Fu) << 3u);
      db = i32(((dst >> 10u) & 0x1Fu) << 3u);
      da = select(0, 0x80, (dst & 0x8000u) != 0u);
    } else if (f == 1u) {
      da = 0x80;
    }
    var cc = i32(gbits(8u, 8u));
    let bc = fbits(17u, 2u);
    if (bc == 0u) { cc = a; } else if (bc == 1u) { cc = da; }
    r = blend1(r, dr, cc);
    g = blend1(g, dg, cc);
    b = blend1(b, db, cc);
  }
  if (fl(23u)) {
    let sh = (y & 3u) * 16u + (x & 3u) * 4u;
    var dm = S[13];
    var s2 = sh;
    if (sh >= 32u) { dm = S[14]; s2 = sh - 32u; }
    let raw = i32((dm >> s2) & 7u);
    let d = select(raw, raw - 8, raw >= 4);
    r += d; g += d; b += d;
  }
  if (fl(22u)) {
    r = clamp(r, 0, 255); g = clamp(g, 0, 255); b = clamp(b, 0, 255);
  } else {
    r = r & 0xFF; g = g & 0xFF; b = b & 0xFF;
  }
  let ao = (u32(a) & 0xFFu) | (gbits(16u, 1u) << 7u);
  if (f == 2u) {
    let c16 = (u32(r) >> 3u) | ((u32(g) >> 3u) << 5u) | ((u32(b) >> 3u) << 10u) | ((ao >> 7u) << 15u);
    let m = mask16(fbmsk);
    var o = c16;
    if (m != 0u) {
      var old = dst;
      if (!have) { old = rd16(fa); }
      o = (c16 & ~m) | (old & m);
    }
    wr16(fa, o);
  } else {
    let c32 = u32(r) | (u32(g) << 8u) | (u32(b) << 16u) | (ao << 24u);
    var m = fbmsk;
    if (f == 1u) { m = m | 0xFF000000u; }
    if (m == 0u) {
      vram[fa] = c32;
    } else {
      var old = dst;
      if (!have) { old = vram[fa]; }
      vram[fa] = (c32 & ~m) | (old & m);
    }
  }
}

// ---- primitive evaluation ----
fn unpack(c: u32) -> vec4<i32> {
  return vec4<i32>(i32(c & 0xFFu), i32((c >> 8u) & 0xFFu), i32((c >> 16u) & 0xFFu), i32(c >> 24u));
}
fn cl8(v: i32) -> i32 { return clamp(v, 0, 255); }
fn fpl(o: u32) -> vec2<u32> { return vec2<u32>(prims[o], prims[o + 1u]); }

// Triangle (src/gs/gpu.rs gpu_triangle): number of attributes in the mask.
fn tri_attrs(mask: u32) -> u32 {
  return select(0u, 4u, (mask & 1u) != 0u) + ((mask >> 1u) & 1u) + select(0u, 2u, (mask & 4u) != 0u) + ((mask >> 3u) & 1u) + ((mask >> 4u) & 1u);
}
// Row start values (a0 + gx * fx + gy * fy) and per-pixel steps (16 gx) of the attributes.
var<private> RV: array<vec2<u32>, 9>;
var<private> RS: array<vec2<u32>, 9>;
fn tri_row(off: u32, n: u32, lo: u32, y: u32) {
  let fx = f_from_i32(i32(lo * 16u) - bitcast<i32>(prims[off + 3u]));
  let fy = f_from_i32(i32(y * 16u) - bitcast<i32>(prims[off + 4u]));
  for (var i = 0u; i < n; i++) {
    let o = off + 7u + i * 6u;
    let gx = fpl(o + 2u);
    RV[i] = f_add(f_add(fpl(o), f_mul(gx, fx)), f_mul(fpl(o + 4u), fy));
    RS[i] = f_mul_pow2(gx, 4);
  }
}
// Pixel k of the row (as draw_triangle: shade with the values after k steps).
fn shade_tri(off: u32, x: u32, y: u32, k: u32) {
  let mask = prims[off + 6u];
  var i = 0u;
  var col = unpack(prims[off + 5u]);
  if ((mask & 1u) != 0u) {
    col = vec4<i32>(cl8(f_trunc_i32(f_step(RV[0], RS[0], k))), cl8(f_trunc_i32(f_step(RV[1], RS[1], k))),
                    cl8(f_trunc_i32(f_step(RV[2], RS[2], k))), cl8(f_trunc_i32(f_step(RV[3], RS[3], k))));
    i = 4u;
  }
  var fog = 0;
  if ((mask & 2u) != 0u) {
    fog = cl8(f_trunc_i32(f_step(RV[i], RS[i], k)));
    i += 1u;
  }
  var u = 0;
  var v = 0;
  if ((mask & 4u) != 0u) {
    let s = f_step(RV[i], RS[i], k);
    let t = f_step(RV[i + 1u], RS[i + 1u], k);
    i += 2u;
    if ((mask & 8u) != 0u) {
      let iq = f_div(F_ONE, f_step(RV[i], RS[i], k));
      i += 1u;
      u = f_floor_i32(f_mul_pow2(f_mul(s, iq), 4 + i32((S[6] >> 23u) & 15u)));
      v = f_floor_i32(f_mul_pow2(f_mul(t, iq), 4 + i32((S[6] >> 27u) & 15u)));
    } else {
      u = f_floor_i32(s);
      v = f_floor_i32(t);
    }
  }
  var z = 0u;
  if ((mask & 16u) != 0u) {
    z = min(f_to_u32(f_step(RV[i], RS[i], k)), zmax());
  }
  plot(x, y, z, col, fog, u, v);
}

@compute @workgroup_size(8, 16)
fn raster(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let ti = pw(1u) + wg.x;
  let start = tiles[ti * 2u];
  let tw = tiles[ti * 2u + 1u];
  let tile = tw & 0x3FFFu;
  let count = tw >> 14u;
  let y = ((tile >> 7u) << 4u) + l.y;
  let xa = ((tile & 127u) << 4u) + l.x;
  var cur = 0xFFFFFFFFu;
  for (var k = 0u; k < count; k++) {
    let off = tindex[start + k];
    let h = prims[off];
    let sidx = h >> 2u;
    if (sidx != cur) {
      cur = sidx;
      for (var q = 0u; q < 16u; q++) { S[q] = states[sidx * 16u + q]; }
    }
    let b0 = prims[off + 1u];
    let b1 = prims[off + 2u];
    let bx0 = b0 & 0xFFFFu;
    let by0 = b0 >> 16u;
    var bx1 = b1 & 0xFFFFu;
    let by1 = b1 >> 16u;
    if (y < by0 || y > by1 || !row_ok(y)) { continue; }
    let kind = h & 3u;
    if (kind == 2u) {
      let mask = prims[off + 6u];
      let n = tri_attrs(mask);
      let rw = prims[off + 7u + n * 6u + (y - by0)];
      let lo = rw & 0xFFFFu;
      let hi = rw >> 16u;
      if (rw == 0xFFFFu || xa > hi || xa + 8u < lo) { continue; }
      tri_row(off, n, lo, y);
      for (var hx = 0u; hx < 2u; hx++) {
        let x = xa + hx * 8u;
        if (x >= lo && x <= hi) { shade_tri(off, x, y, x - lo); }
      }
      continue;
    }
    for (var hx = 0u; hx < 2u; hx++) {
      let x = xa + hx * 8u;
      if (x < bx0 || x > bx1) { continue; }
      if (kind == 1u) {
        var u = 0;
        var v = 0;
        if (tme()) {
          u = bitcast<i32>(prims[off + 6u + (x - bx0)]);
          v = bitcast<i32>(prims[off + 6u + (bx1 - bx0 + 1u) + (y - by0)]);
        }
        plot(x, y, prims[off + 3u], unpack(prims[off + 4u]), i32(prims[off + 5u]), u, v);
      } else {
        plot(x, y, prims[off + 3u], unpack(prims[off + 4u]), i32(prims[off + 5u]), bitcast<i32>(prims[off + 6u]), bitcast<i32>(prims[off + 7u]));
      }
    }
  }
}

// ---- CLUT load (src/gs/regs.rs clut_load) into a new CLUT slot ----
fn csm1_swap(i: u32) -> u32 { return (i & 0xE7u) | ((i & 0x08u) << 1u) | ((i & 0x10u) >> 1u); }

@compute @workgroup_size(256)
fn clut_load(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e = gid.x;
  if (e >= 512u) { return; }
  let src = pw(1u);
  let dst = pw(2u);
  let ct32 = pw(3u) != 0u;
  let csm = pw(4u);
  let csa = pw(5u);
  let cbp = pw(6u);
  let eight = pw(7u) != 0u;
  let n = select(16u, 256u, eight);
  var val = clut[src * 512u + e];
  if (csm == 0u) {
    if (ct32) {
      let i = ((e & 255u) - (csa & 15u) * 16u) & 255u;
      if (i < n) {
        var x = i & 7u;
        var yy = i >> 3u;
        if (eight) { let p = csm1_swap(i); x = p & 15u; yy = p >> 4u; }
        let c = vram[addr(0u, cbp, 1u, x, yy)];
        val = select(c & 0xFFFFu, c >> 16u, e >= 256u);
      }
    } else {
      let i = (e - csa * 16u) & 511u;
      if (i < n) {
        var x = i & 7u;
        var yy = i >> 3u;
        if (eight) { let p = csm1_swap(i); x = p & 15u; yy = p >> 4u; }
        val = rd16(addr(pw(12u), cbp, 1u, x, yy));
      }
    }
  } else {
    let i = (e - csa * 16u) & 511u;
    if (i < n) {
      val = rd16(addr(2u, cbp, pw(8u), pw(9u) * 16u + i, pw(10u)));
    }
  }
  clut[dst * 512u + e] = val;
}
`;

// ---- transfers (atomic VRAM: several pixels may share a word) ---------------------------
export const XFER_WGSL = PARAMS + ADDR + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> vram: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> upl: array<u32>;
@group(0) @binding(8) var<storage, read_write> scratch: array<u32>;

fn put_bits(i: u32, keep: u32, bits: u32) {
  atomicAnd(&vram[i], keep);
  atomicOr(&vram[i], bits);
}
// src/gs/vram.rs write_at
fn write_at(psm: u32, a: u32, v: u32) {
  switch (psm) {
    case 0x01u, 0x31u: { put_bits(a, 0xFF000000u, v & 0xFFFFFFu); }
    case 0x02u, 0x0Au, 0x32u, 0x3Au: { let s = (a & 1u) << 4u; put_bits(a >> 1u, ~(0xFFFFu << s), (v & 0xFFFFu) << s); }
    case 0x13u: { let s = (a & 3u) << 3u; put_bits(a >> 2u, ~(0xFFu << s), (v & 0xFFu) << s); }
    case 0x14u: { let s = (a & 7u) << 2u; put_bits(a >> 3u, ~(0xFu << s), (v & 0xFu) << s); }
    case 0x1Bu: { put_bits(a, 0x00FFFFFFu, v << 24u); }
    case 0x24u: { put_bits(a, 0xF0FFFFFFu, (v & 0xFu) << 24u); }
    case 0x2Cu: { put_bits(a, 0x0FFFFFFFu, (v & 0xFu) << 28u); }
    default: { atomicStore(&vram[a], v); }
  }
}
fn word(snap: bool, i: u32) -> u32 {
  if (snap) { return scratch[i]; }
  return atomicLoad(&vram[i]);
}
// src/gs/vram.rs read_pixel
fn read_px(snap: bool, psm: u32, a: u32) -> u32 {
  switch (psm) {
    case 0x01u, 0x31u: { return word(snap, a) & 0xFFFFFFu; }
    case 0x02u, 0x0Au, 0x32u, 0x3Au: { return (word(snap, a >> 1u) >> ((a & 1u) << 4u)) & 0xFFFFu; }
    case 0x13u: { return (word(snap, a >> 2u) >> ((a & 3u) << 3u)) & 0xFFu; }
    case 0x14u: { return (word(snap, a >> 3u) >> ((a & 7u) << 2u)) & 0xFu; }
    case 0x1Bu: { return word(snap, a) >> 24u; }
    case 0x24u: { return (word(snap, a) >> 24u) & 0xFu; }
    case 0x2Cu: { return word(snap, a) >> 28u; }
    default: { return word(snap, a); }
  }
}
fn ubyte(k: u32) -> u32 { return (upl[k >> 2u] >> ((k & 3u) << 3u)) & 0xFFu; }

// Host->local upload chunk: [op, psm, bp, bw, sx, sy, w, done, n, byte, layout, bpp].
@compute @workgroup_size(256)
fn upload(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= pw(8u)) { return; }
  let w = pw(6u);
  let p = pw(7u) + k;
  let bpp = pw(11u);
  let bit = k * bpp;
  let b = pw(9u) + (bit >> 3u);
  var v = 0u;
  switch (bpp) {
    case 32u: { v = ubyte(b) | (ubyte(b + 1u) << 8u) | (ubyte(b + 2u) << 16u) | (ubyte(b + 3u) << 24u); }
    case 24u: { v = ubyte(b) | (ubyte(b + 1u) << 8u) | (ubyte(b + 2u) << 16u); }
    case 16u: { v = ubyte(b) | (ubyte(b + 1u) << 8u); }
    case 8u: { v = ubyte(b); }
    default: { v = (ubyte(b) >> (bit & 4u)) & 0xFu; }
  }
  let a = addr(pw(10u), pw(2u), pw(3u), pw(4u) + p % w, pw(5u) + p / w);
  write_at(pw(1u), a, v);
}

// Local->local copy: [op, spsm, sbp, sbw, ssx, ssy, dpsm, dbp, dbw, dsx, dsy, w, h, snap,
// snap word start, snap word end, slayout, dlayout].
@compute @workgroup_size(256)
fn copy_snap(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = pw(14u) + gid.x;
  if (i >= pw(15u)) { return; }
  scratch[i] = atomicLoad(&vram[i]);
}
@compute @workgroup_size(256)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = pw(11u);
  let k = gid.x;
  if (k >= w * pw(12u)) { return; }
  let xx = k % w;
  let yy = k / w;
  let v = read_px(pw(13u) != 0u, pw(1u), addr(pw(16u), pw(2u), pw(3u), pw(4u) + xx, pw(5u) + yy));
  write_at(pw(6u), addr(pw(17u), pw(7u), pw(8u), pw(9u) + xx, pw(10u) + yy), v);
}
`;

// ---- display (src/gs/display.rs compose_display) ----------------------------------------
// Params: [op, w, h, pmode, smode2, dispfb1 lo, hi, dispfb2 lo, hi, bgcolor, flags (bit 0
// weave, bit 1 field parity, bit 2 previous field valid), circuit 1 / 2 line offset].
export const DISPLAY_WGSL = ADDR + /* wgsl */ `
struct Params { w: array<vec4<u32>, 16> }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> vram: array<u32>;
fn pw(i: u32) -> u32 { return P.w[i >> 2u][i & 3u]; }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn circuit(lo: u32, hi: u32, x: u32, y: u32) -> u32 {
  let fbp = (lo & 0x1FFu) << 5u;
  let fbw = (lo >> 9u) & 0x3Fu;
  let psm = (lo >> 15u) & 0x1Fu;
  let xx = (hi & 0x7FFu) + x;
  let yy = ((hi >> 11u) & 0x7FFu) + y;
  if (psm == 0x02u || psm == 0x0Au) {
    let a = addr(layout_of(psm), fbp, fbw, xx, yy);
    let c = (vram[a >> 1u] >> ((a & 1u) << 4u)) & 0xFFFFu;
    let r = c & 0x1Fu;
    let g = (c >> 5u) & 0x1Fu;
    let b = (c >> 10u) & 0x1Fu;
    return ((r << 3u) | (r >> 2u)) | (((g << 3u) | (g >> 2u)) << 8u) | (((b << 3u) | (b >> 2u)) << 16u) | select(0u, 0x80000000u, (c & 0x8000u) != 0u);
  }
  let w = vram[addr(0u, fbp, fbw, xx, yy)];
  if (psm == 0x01u) { return (w & 0xFFFFFFu) | 0x80000000u; }
  return w;
}

// Field pictures for weaving (two halves by field parity, 640 x 256 each).
@group(0) @binding(2) var<storage, read_write> fields: array<u32>;
const FIELD_HALF: u32 = 163840u;

// Merged colour of framebuffer line sy (circuit n reads its line sy - offset n).
fn merge(x: u32, sy: u32) -> u32 {
  let pmode = pw(3u);
  var back = pw(9u);
  let o1 = pw(11u);
  let o2 = pw(12u);
  if ((pmode & 2u) != 0u && ((pmode >> 7u) & 1u) == 0u && sy >= o2) { back = circuit(pw(7u), pw(8u), x, sy - o2); }
  if ((pmode & 1u) == 0u || sy < o1) { return back; }
  let c1 = circuit(pw(5u), pw(6u), x, sy - o1);
  var a = min((c1 >> 24u) * 2u, 255u);
  if (((pmode >> 5u) & 1u) != 0u) { a = (pmode >> 8u) & 0xFFu; }
  if (a == 255u) { return c1; }
  var c = 0u;
  for (var sh = 0u; sh < 24u; sh += 8u) {
    let s = (c1 >> sh) & 0xFFu;
    let d = (back >> sh) & 0xFFu;
    c = c | (((s * a + d * (255u - a)) / 255u) << sh);
  }
  return c;
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = u32(pos.x);
  let y = u32(pos.y);
  let pmode = pw(3u);
  let flags = pw(10u);
  var c = 0u;
  if ((pmode & 3u) != 0u) {
    if ((flags & 1u) != 0u) {
      // Weave (as compose_display): rows of this field's parity come from VRAM and are kept
      // for the next field; the other rows show the previous field clamped per channel to
      // this field's lines above and below (or the line above while there is no previous
      // field).
      let p = (flags >> 1u) & 1u;
      let sy = y >> 1u;
      let i = sy * pw(1u) + x;
      if ((y & 1u) == p) {
        c = merge(x, sy);
        fields[p * FIELD_HALF + i] = c;
      } else {
        let h = pw(2u);
        let src_h = (h + 1u) >> 1u;
        var up = y + 1u;
        if (y > 0u) { up = y - 1u; }
        var dn = up;
        if (y + 1u < h && ((y + 1u) >> 1u) < src_h) { dn = y + 1u; }
        let u = merge(x, up >> 1u);
        if ((flags & 4u) == 0u) {
          c = u;
        } else {
          let v = merge(x, dn >> 1u);
          let q = fields[(p ^ 1u) * FIELD_HALF + i];
          for (var sh = 0u; sh < 24u; sh += 8u) {
            let a = (u >> sh) & 0xFFu;
            let b = (v >> sh) & 0xFFu;
            c = c | (clamp((q >> sh) & 0xFFu, min(a, b), max(a, b)) << sh);
          }
        }
      }
    } else {
      c = merge(x, y);
    }
  }
  return vec4<f32>(f32(c & 0xFFu), f32((c >> 8u) & 0xFFu), f32((c >> 16u) & 0xFFu), 255.0) / 255.0;
}
`;
