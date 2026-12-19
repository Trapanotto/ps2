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

// ---- rasteriser + CLUT loads (plain u32 VRAM) -------------------------------------------
export const RASTER_WGSL = PARAMS + ADDR + /* wgsl */ `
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
// Integer part of a 32.32 fixed-point plane A + Gx * i + Gy * j at words b..b+6.
fn fixv(b: u32, i: u32, j: u32) -> i32 {
  let ai = prims[b];
  let af = prims[b + 1u];
  let xi = prims[b + 2u];
  let xf = prims[b + 3u];
  let yi = prims[b + 4u];
  let yf = prims[b + 5u];
  let xl = (xf & 0xFFFFu) * i;
  let xh = (xf >> 16u) * i;
  let yl = (yf & 0xFFFFu) * j;
  let yh = (yf >> 16u) * j;
  let lo = (af & 0xFFFFu) + (xl & 0xFFFFu) + (yl & 0xFFFFu);
  let hi = (af >> 16u) + (xl >> 16u) + (xh & 0xFFFFu) + (yl >> 16u) + (yh & 0xFFFFu) + (lo >> 16u);
  let carry = (hi >> 16u) + (xh >> 16u) + (yh >> 16u);
  return bitcast<i32>(ai + xi * i + yi * j + carry);
}
fn cl8(v: i32) -> i32 { return clamp(v, 0, 255); }
// Edge function E0 + 16 dx j - 16 dy i >= 0, exact (wrapping i32 when |E| < 2^30, else the
// sign of an f32 estimate whose error is far below 2^30).
fn edge(b: u32, i: u32, j: u32) -> bool {
  let ef = bitcast<f32>(prims[b + 1u]);
  let dx16 = bitcast<i32>(prims[b + 2u]) * 16;
  let dy16 = bitcast<i32>(prims[b + 3u]) * 16;
  let est = ef + f32(dx16) * f32(j) - f32(dy16) * f32(i);
  if (abs(est) < 1073741824.0) {
    return bitcast<i32>(prims[b] + u32(dx16) * j - u32(dy16) * i) >= 0;
  }
  return est > 0.0;
}
fn ffloor(v: f32) -> i32 { return i32(floor(v)); }

fn shade_tri(off: u32, x: u32, y: u32, bx0: u32, by0: u32) {
  let i = x - bx0;
  let j = y - by0;
  if (!edge(off + 3u, i, j) || !edge(off + 7u, i, j) || !edge(off + 11u, i, j)) { return; }
  var col = unpack(prims[off + 15u]);
  if (fl(27u)) {
    col = vec4<i32>(cl8(fixv(off + 16u, i, j)), cl8(fixv(off + 22u, i, j)), cl8(fixv(off + 28u, i, j)), cl8(fixv(off + 34u, i, j)));
  }
  var fog = 0;
  if (fl(24u)) { fog = cl8(fixv(off + 40u, i, j)); }
  var u = 0;
  var v = 0;
  if (tme()) {
    if (fl(26u)) {
      u = fixv(off + 46u, i, j);
      v = fixv(off + 52u, i, j);
    } else {
      let fi = f32(i);
      let fj = f32(j);
      let s = bitcast<f32>(prims[off + 66u]) + bitcast<f32>(prims[off + 67u]) * fi + bitcast<f32>(prims[off + 68u]) * fj;
      let t = bitcast<f32>(prims[off + 69u]) + bitcast<f32>(prims[off + 70u]) * fi + bitcast<f32>(prims[off + 71u]) * fj;
      let q = bitcast<f32>(prims[off + 72u]) + bitcast<f32>(prims[off + 73u]) * fi + bitcast<f32>(prims[off + 74u]) * fj;
      let iq = 1.0 / q;
      let tw16 = f32(16u << ((S[6] >> 23u) & 15u));
      let th16 = f32(16u << ((S[6] >> 27u) & 15u));
      u = ffloor(s * iq * tw16);
      v = ffloor(t * iq * th16);
    }
  }
  var z = 0u;
  if (fl(0u)) {
    var rel = fixv(off + 58u, i, j);
    let zr = prims[off + 65u];
    if (zr < 0x80000000u) { rel = clamp(rel, 0, i32(zr)); }
    z = min(prims[off + 64u] + u32(rel), zmax());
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
    let bx1 = b1 & 0xFFFFu;
    let by1 = b1 >> 16u;
    if (y < by0 || y > by1 || !row_ok(y)) { continue; }
    let kind = h & 3u;
    for (var hx = 0u; hx < 2u; hx++) {
      let x = xa + hx * 8u;
      if (x < bx0 || x > bx1) { continue; }
      if (kind == 2u) {
        shade_tri(off, x, y, bx0, by0);
      } else if (kind == 1u) {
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
