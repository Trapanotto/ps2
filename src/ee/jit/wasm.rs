//! Minimal WebAssembly binary encoder for the EE JIT (no external crates).
//!
//! `Func` accumulates one function body (locals + code) and keeps a stack of open control
//! constructs so that branches can name their targets by construct id instead of computing
//! relative depths by hand. `Module` assembles type / import / function / export / code
//! sections.

/// Value types.
pub const I32: u8 = 0x7F;
pub const I64: u8 = 0x7E;
pub const F64: u8 = 0x7C;
pub const V128: u8 = 0x7B;
/// Block type "no result".
pub const VOID: u8 = 0x40;

pub fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

pub fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn name(out: &mut Vec<u8>, s: &str) {
    uleb(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

/// Opcodes used by the emitter.
#[allow(dead_code)]
pub mod op {
    pub const UNREACHABLE: u8 = 0x00;
    pub const BLOCK: u8 = 0x02;
    pub const LOOP: u8 = 0x03;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    pub const END: u8 = 0x0B;
    pub const BR: u8 = 0x0C;
    pub const BR_IF: u8 = 0x0D;
    pub const BR_TABLE: u8 = 0x0E;
    pub const RETURN: u8 = 0x0F;
    pub const CALL: u8 = 0x10;
    pub const CALL_INDIRECT: u8 = 0x11;
    pub const F32_EQ: u8 = 0x5B;
    pub const F32_NE: u8 = 0x5C;
    pub const F32_LT: u8 = 0x5D;
    pub const F32_GT: u8 = 0x5E;
    pub const F32_LE: u8 = 0x5F;
    pub const F32_GE: u8 = 0x60;
    pub const F64_EQ: u8 = 0x61;
    pub const F64_NE: u8 = 0x62;
    pub const F64_LT: u8 = 0x63;
    pub const F32_ABS: u8 = 0x8B;
    pub const F32_NEG: u8 = 0x8C;
    pub const F32_SQRT: u8 = 0x91;
    pub const F32_DIV: u8 = 0x95;
    pub const F64_ABS: u8 = 0x99;
    pub const F64_SQRT: u8 = 0x9F;
    pub const F64_ADD: u8 = 0xA0;
    pub const F64_SUB: u8 = 0xA1;
    pub const F64_MUL: u8 = 0xA2;
    pub const F64_DIV: u8 = 0xA3;
    pub const F32_DEMOTE_F64: u8 = 0xB6;
    pub const F64_PROMOTE_F32: u8 = 0xBB;
    pub const F64_CONVERT_I32_S: u8 = 0xB7;
    pub const I64_REINTERPRET_F64: u8 = 0xBD;
    pub const F64_REINTERPRET_I64: u8 = 0xBF;
    pub const F32_ADD: u8 = 0x92;
    pub const F32_SUB: u8 = 0x93;
    pub const F32_MUL: u8 = 0x94;
    pub const F32_CONVERT_I32_S: u8 = 0xB2;
    pub const I32_REINTERPRET_F32: u8 = 0xBC;
    pub const F32_REINTERPRET_I32: u8 = 0xBE;
    pub const DROP: u8 = 0x1A;
    pub const SELECT: u8 = 0x1B;
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const I32_LOAD8_U: u8 = 0x2D;
    pub const I32_LOAD16_U: u8 = 0x2F;
    pub const I64_LOAD8_S: u8 = 0x30;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_S: u8 = 0x32;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_S: u8 = 0x34;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const I32_STORE8: u8 = 0x3A;
    pub const I32_STORE16: u8 = 0x3B;
    pub const I64_STORE8: u8 = 0x3C;
    pub const I64_STORE16: u8 = 0x3D;
    pub const I64_STORE32: u8 = 0x3E;
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_EQ: u8 = 0x46;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_GT_S: u8 = 0x4A;
    pub const I32_GT_U: u8 = 0x4B;
    pub const I32_LE_S: u8 = 0x4C;
    pub const I32_LE_U: u8 = 0x4D;
    pub const I32_GE_S: u8 = 0x4E;
    pub const I32_GE_U: u8 = 0x4F;
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_EQ: u8 = 0x51;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_S: u8 = 0x53;
    pub const I64_LT_U: u8 = 0x54;
    pub const I64_GT_S: u8 = 0x55;
    pub const I64_GT_U: u8 = 0x56;
    pub const I64_LE_S: u8 = 0x57;
    pub const I64_LE_U: u8 = 0x58;
    pub const I64_GE_S: u8 = 0x59;
    pub const I64_GE_U: u8 = 0x5A;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_DIV_S: u8 = 0x6D;
    pub const I32_DIV_U: u8 = 0x6E;
    pub const I32_REM_S: u8 = 0x6F;
    pub const I32_REM_U: u8 = 0x70;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I32_WRAP_I64: u8 = 0xA7;
    pub const I64_EXTEND_I32_S: u8 = 0xAC;
    pub const I64_EXTEND_I32_U: u8 = 0xAD;
    pub const I32_EXTEND8_S: u8 = 0xC0;
    pub const I32_EXTEND16_S: u8 = 0xC1;
}

/// SIMD opcodes (after the 0xFD prefix).
#[allow(dead_code)]
pub mod simd {
    pub const V128_LOAD: u32 = 0x00;
    pub const V128_STORE: u32 = 0x0B;
    pub const I32X4_SPLAT: u32 = 0x11;
    pub const F32X4_SPLAT: u32 = 0x13;
    pub const F64X2_SPLAT: u32 = 0x14;
    pub const I32X4_EXTRACT_LANE: u32 = 0x1B;
    pub const I32X4_REPLACE_LANE: u32 = 0x1C;
    pub const I64X2_EXTRACT_LANE: u32 = 0x1D;
    pub const I32X4_EQ: u32 = 0x37;
    pub const I32X4_NE: u32 = 0x38;
    pub const I32X4_LT_S: u32 = 0x39;
    pub const I32X4_GE_S: u32 = 0x3F;
    pub const F64X2_TRUNC: u32 = 0x7A;
    pub const I64X2_SUB: u32 = 0xD1;
    pub const F64X2_PMAX: u32 = 0xF7;
    pub const F64X2_CONVERT_LOW_I32X4_S: u32 = 0xFE;
    pub const F32X4_EQ: u32 = 0x41;
    pub const F32X4_LT: u32 = 0x43;
    pub const F32X4_GT: u32 = 0x44;
    pub const F32X4_LE: u32 = 0x45;
    pub const F32X4_GE: u32 = 0x46;
    pub const F64X2_NE: u32 = 0x48;
    pub const F64X2_LT: u32 = 0x49;
    pub const V128_NOT: u32 = 0x4D;
    pub const V128_AND: u32 = 0x4E;
    pub const V128_ANDNOT: u32 = 0x4F;
    pub const V128_OR: u32 = 0x50;
    pub const V128_XOR: u32 = 0x51;
    pub const V128_BITSELECT: u32 = 0x52;
    pub const V128_ANY_TRUE: u32 = 0x53;
    pub const F32X4_DEMOTE_F64X2_ZERO: u32 = 0x5E;
    pub const F64X2_PROMOTE_LOW_F32X4: u32 = 0x5F;
    pub const I8X16_BITMASK: u32 = 0x64;
    pub const I8X16_NARROW_I16X8_S: u32 = 0x65;
    pub const I16X8_NARROW_I32X4_S: u32 = 0x85;
    pub const I32X4_BITMASK: u32 = 0xA4;
    pub const I32X4_SHL: u32 = 0xAB;
    pub const I32X4_SHR_S: u32 = 0xAC;
    pub const I32X4_SHR_U: u32 = 0xAD;
    pub const F32X4_ABS: u32 = 0xE0;
    pub const F32X4_NEG: u32 = 0xE1;
    pub const F32X4_ADD: u32 = 0xE4;
    pub const F32X4_SUB: u32 = 0xE5;
    pub const F32X4_MUL: u32 = 0xE6;
    pub const F64X2_ABS: u32 = 0xEC;
    pub const F64X2_ADD: u32 = 0xF0;
    pub const F64X2_SUB: u32 = 0xF1;
    pub const F64X2_MUL: u32 = 0xF2;
    pub const I32X4_TRUNC_SAT_F32X4_S: u32 = 0xF8;
    pub const F32X4_CONVERT_I32X4_S: u32 = 0xFA;
    // Integer lane operations (MMI).
    pub const I64X2_REPLACE_LANE: u32 = 0x1E;
    pub const I8X16_EQ: u32 = 0x23;
    pub const I8X16_GT_S: u32 = 0x27;
    pub const I16X8_EQ: u32 = 0x2D;
    pub const I16X8_GT_S: u32 = 0x31;
    pub const I32X4_GT_S: u32 = 0x3B;
    pub const V128_STORE64_LANE: u32 = 0x5B;
    pub const I8X16_ADD: u32 = 0x6E;
    pub const I8X16_ADD_SAT_S: u32 = 0x6F;
    pub const I8X16_ADD_SAT_U: u32 = 0x70;
    pub const I8X16_SUB: u32 = 0x71;
    pub const I8X16_SUB_SAT_S: u32 = 0x72;
    pub const I8X16_SUB_SAT_U: u32 = 0x73;
    pub const I16X8_ABS: u32 = 0x80;
    pub const I16X8_SHL: u32 = 0x8B;
    pub const I16X8_SHR_S: u32 = 0x8C;
    pub const I16X8_SHR_U: u32 = 0x8D;
    pub const I16X8_ADD: u32 = 0x8E;
    pub const I16X8_ADD_SAT_S: u32 = 0x8F;
    pub const I16X8_ADD_SAT_U: u32 = 0x90;
    pub const I16X8_SUB: u32 = 0x91;
    pub const I16X8_SUB_SAT_S: u32 = 0x92;
    pub const I16X8_SUB_SAT_U: u32 = 0x93;
    pub const I16X8_MIN_S: u32 = 0x96;
    pub const I16X8_MIN_U: u32 = 0x97;
    pub const I16X8_MAX_S: u32 = 0x98;
    pub const I32X4_ABS: u32 = 0xA0;
    pub const I32X4_ADD: u32 = 0xAE;
    pub const I32X4_SUB: u32 = 0xB1;
    pub const I32X4_MIN_S: u32 = 0xB6;
    pub const I32X4_MIN_U: u32 = 0xB7;
    pub const I32X4_MAX_S: u32 = 0xB8;
    pub const I32X4_MAX_U: u32 = 0xB9;
    pub const I32X4_EXTMUL_LOW_I16X8_S: u32 = 0xBC;
    pub const I32X4_EXTMUL_HIGH_I16X8_S: u32 = 0xBD;
}

/// Natural alignment exponent of a memory op (only a hint).
fn align_of(o: u8) -> u32 {
    use op::*;
    match o {
        I32_LOAD8_U | I64_LOAD8_S | I64_LOAD8_U | I32_STORE8 | I64_STORE8 => 0,
        I32_LOAD16_U | I64_LOAD16_S | I64_LOAD16_U | I32_STORE16 | I64_STORE16 => 1,
        I32_LOAD | I64_LOAD32_S | I64_LOAD32_U | I32_STORE | I64_STORE32 => 2,
        _ => 3,
    }
}

/// Identifier of an open control construct (see `Func::label`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Label(u32);

/// One function body under construction.
pub struct Func {
    pub code: Vec<u8>,
    locals: Vec<u8>,
    nparams: u32,
    /// Ids of the open control constructs, innermost last.
    ctl: Vec<u32>,
    next_id: u32,
}

impl Func {
    pub fn new(nparams: u32) -> Self {
        Self { code: Vec::with_capacity(4096), locals: Vec::new(), nparams, ctl: Vec::new(), next_id: 0 }
    }

    /// Declare a local; returns its index.
    pub fn local(&mut self, t: u8) -> u32 {
        self.locals.push(t);
        self.nparams + self.locals.len() as u32 - 1
    }

    #[inline]
    pub fn op(&mut self, o: u8) -> &mut Self {
        self.code.push(o);
        self
    }
    pub fn get(&mut self, l: u32) -> &mut Self {
        self.code.push(op::LOCAL_GET);
        uleb(&mut self.code, l as u64);
        self
    }
    pub fn set(&mut self, l: u32) -> &mut Self {
        self.code.push(op::LOCAL_SET);
        uleb(&mut self.code, l as u64);
        self
    }
    pub fn tee(&mut self, l: u32) -> &mut Self {
        self.code.push(op::LOCAL_TEE);
        uleb(&mut self.code, l as u64);
        self
    }
    pub fn i32c(&mut self, v: i32) -> &mut Self {
        self.code.push(op::I32_CONST);
        sleb(&mut self.code, v as i64);
        self
    }
    pub fn u32c(&mut self, v: u32) -> &mut Self {
        self.i32c(v as i32)
    }
    pub fn i64c(&mut self, v: i64) -> &mut Self {
        self.code.push(op::I64_CONST);
        sleb(&mut self.code, v);
        self
    }
    /// Memory access with a constant offset (the address operand is on the stack).
    pub fn mem(&mut self, o: u8, offset: u32) -> &mut Self {
        self.code.push(o);
        uleb(&mut self.code, align_of(o) as u64);
        uleb(&mut self.code, offset as u64);
        self
    }
    pub fn call(&mut self, f: u32) -> &mut Self {
        self.code.push(op::CALL);
        uleb(&mut self.code, f as u64);
        self
    }
    /// SIMD instruction without immediates.
    pub fn v(&mut self, o: u32) -> &mut Self {
        self.code.push(0xFD);
        uleb(&mut self.code, o as u64);
        self
    }
    /// `v128.load` / `v128.store` with a constant offset.
    pub fn vmem(&mut self, o: u32, offset: u32) -> &mut Self {
        self.v(o);
        uleb(&mut self.code, 4);
        uleb(&mut self.code, offset as u64);
        self
    }
    /// SIMD lane instruction (`extract_lane` / `replace_lane`) with its lane index.
    pub fn vlane(&mut self, o: u32, lane: u8) -> &mut Self {
        self.v(o);
        self.code.push(lane);
        self
    }
    /// `v128.load64_lane` / `v128.store64_lane` with a constant offset.
    pub fn vmem_lane(&mut self, o: u32, offset: u32, lane: u8) -> &mut Self {
        self.v(o);
        uleb(&mut self.code, 3);
        uleb(&mut self.code, offset as u64);
        self.code.push(lane);
        self
    }
    /// `v128.const` from four i32 lanes.
    pub fn vconst(&mut self, l: [u32; 4]) -> &mut Self {
        self.v(0x0C);
        for x in l {
            self.code.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    /// `i8x16.shuffle`.
    pub fn shuffle(&mut self, lanes: [u8; 16]) -> &mut Self {
        self.v(0x0D);
        self.code.extend_from_slice(&lanes);
        self
    }
    pub fn f64c(&mut self, v: f64) -> &mut Self {
        self.code.push(0x44);
        self.code.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// `call_indirect` through table 0 (the core's function table) with signature `ty`.
    pub fn call_indirect(&mut self, ty: u32) -> &mut Self {
        self.code.push(op::CALL_INDIRECT);
        uleb(&mut self.code, ty as u64);
        self.code.push(0x00);
        self
    }

    fn open(&mut self, o: u8, bt: u8) -> Label {
        self.code.push(o);
        self.code.push(bt);
        let id = self.next_id;
        self.next_id += 1;
        self.ctl.push(id);
        Label(id)
    }
    pub fn block(&mut self) -> Label {
        self.open(op::BLOCK, VOID)
    }
    #[allow(dead_code)]
    pub fn block_t(&mut self, bt: u8) -> Label {
        self.open(op::BLOCK, bt)
    }
    pub fn loop_(&mut self) -> Label {
        self.open(op::LOOP, VOID)
    }
    /// `if` without result (condition on the stack).
    pub fn if_(&mut self) -> Label {
        self.open(op::IF, VOID)
    }
    pub fn if_t(&mut self, bt: u8) -> Label {
        self.open(op::IF, bt)
    }
    pub fn else_(&mut self) {
        self.code.push(op::ELSE);
    }
    pub fn end(&mut self) {
        self.code.push(op::END);
        self.ctl.pop().expect("unbalanced end");
    }
    fn depth(&self, l: Label) -> u32 {
        let pos = self.ctl.iter().rposition(|&x| x == l.0).expect("branch to a closed label");
        (self.ctl.len() - 1 - pos) as u32
    }
    pub fn br(&mut self, l: Label) {
        let d = self.depth(l);
        self.code.push(op::BR);
        uleb(&mut self.code, d as u64);
    }
    #[allow(dead_code)]
    pub fn br_if(&mut self, l: Label) {
        let d = self.depth(l);
        self.code.push(op::BR_IF);
        uleb(&mut self.code, d as u64);
    }
    pub fn br_table(&mut self, ls: &[Label], default: Label) {
        let ds: Vec<u32> = ls.iter().map(|&l| self.depth(l)).collect();
        let dd = self.depth(default);
        self.code.push(op::BR_TABLE);
        uleb(&mut self.code, ds.len() as u64);
        for d in ds {
            uleb(&mut self.code, d as u64);
        }
        uleb(&mut self.code, dd as u64);
    }
    #[allow(dead_code)]
    pub fn open_count(&self) -> usize {
        self.ctl.len()
    }

    /// Final body bytes (locals vector + code + end).
    pub fn finish(mut self) -> Vec<u8> {
        assert!(self.ctl.is_empty(), "unclosed control constructs");
        self.code.push(op::END);
        let mut body = Vec::with_capacity(self.code.len() + 16);
        // Run-length encode the local declarations.
        let mut groups: Vec<(u32, u8)> = Vec::new();
        for &t in &self.locals {
            match groups.last_mut() {
                Some((n, tt)) if *tt == t => *n += 1,
                _ => groups.push((1, t)),
            }
        }
        uleb(&mut body, groups.len() as u64);
        for (n, t) in groups {
            uleb(&mut body, n as u64);
            body.push(t);
        }
        body.extend_from_slice(&self.code);
        let mut out = Vec::with_capacity(body.len() + 5);
        uleb(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
        out
    }
}

/// Function signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Sig {
    pub params: Vec<u8>,
    pub results: Vec<u8>,
}

/// A module: imports env.memory, env.__indirect_function_table (the core's function table,
/// for `call_indirect`) and named env functions; defines and exports f0, f1, ...
pub struct Module {
    types: Vec<Sig>,
    imports: Vec<(String, u32)>,
    funcs: Vec<(u32, Vec<u8>)>,
    /// Function names for the "name" section (profiling; empty = none).
    pub names: Vec<String>,
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}

impl Module {
    pub fn new() -> Self {
        Self { types: Vec::new(), imports: Vec::new(), funcs: Vec::new(), names: Vec::new() }
    }
    pub fn sig(&mut self, params: &[u8], results: &[u8]) -> u32 {
        let s = Sig { params: params.to_vec(), results: results.to_vec() };
        if let Some(i) = self.types.iter().position(|t| *t == s) {
            return i as u32;
        }
        self.types.push(s);
        self.types.len() as u32 - 1
    }
    /// Import `env.<name>`; returns its function index. Imports must all be declared
    /// before any function is added.
    pub fn import(&mut self, name: &str, ty: u32) -> u32 {
        assert!(self.funcs.is_empty());
        self.imports.push((name.to_string(), ty));
        self.imports.len() as u32 - 1
    }
    /// Add a defined function (body from `Func::finish`); exported as `f<k>`.
    pub fn func(&mut self, ty: u32, body: Vec<u8>) -> u32 {
        self.funcs.push((ty, body));
        self.funcs.len() as u32 - 1
    }
    #[allow(dead_code)]
    pub fn nfuncs(&self) -> usize {
        self.funcs.len()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        let section = |out: &mut Vec<u8>, id: u8, body: Vec<u8>| {
            out.push(id);
            uleb(out, body.len() as u64);
            out.extend_from_slice(&body);
        };
        // types
        let mut b = Vec::new();
        uleb(&mut b, self.types.len() as u64);
        for t in &self.types {
            b.push(0x60);
            uleb(&mut b, t.params.len() as u64);
            b.extend_from_slice(&t.params);
            uleb(&mut b, t.results.len() as u64);
            b.extend_from_slice(&t.results);
        }
        section(&mut out, 1, b);
        // imports: memory first, then functions
        let mut b = Vec::new();
        uleb(&mut b, 2 + self.imports.len() as u64);
        name(&mut b, "env");
        name(&mut b, "memory");
        b.push(0x02); // memory
        b.push(0x00); // limits: min only
        uleb(&mut b, 0);
        name(&mut b, "env");
        name(&mut b, "__indirect_function_table");
        b.push(0x01); // table
        b.push(0x70); // funcref
        b.push(0x00); // limits: min only
        uleb(&mut b, 0);
        for (n, ty) in &self.imports {
            name(&mut b, "env");
            name(&mut b, n);
            b.push(0x00);
            uleb(&mut b, *ty as u64);
        }
        section(&mut out, 2, b);
        // functions
        let mut b = Vec::new();
        uleb(&mut b, self.funcs.len() as u64);
        for (ty, _) in &self.funcs {
            uleb(&mut b, *ty as u64);
        }
        section(&mut out, 3, b);
        // exports
        let mut b = Vec::new();
        uleb(&mut b, self.funcs.len() as u64);
        let ni = self.imports.len() as u64;
        for k in 0..self.funcs.len() {
            name(&mut b, &format!("f{k}"));
            b.push(0x00);
            uleb(&mut b, ni + k as u64);
        }
        section(&mut out, 7, b);
        // code
        let mut b = Vec::new();
        uleb(&mut b, self.funcs.len() as u64);
        for (_, body) in &self.funcs {
            b.extend_from_slice(body);
        }
        section(&mut out, 10, b);
        if !self.names.is_empty() {
            let mut b = Vec::new();
            name(&mut b, "name");
            let mut sub = Vec::new();
            uleb(&mut sub, self.names.len() as u64);
            for (k, n) in self.names.iter().enumerate() {
                uleb(&mut sub, ni + k as u64);
                name(&mut sub, n);
            }
            b.push(1);
            uleb(&mut b, sub.len() as u64);
            b.extend_from_slice(&sub);
            section(&mut out, 0, b);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128() {
        let mut v = Vec::new();
        uleb(&mut v, 624485);
        assert_eq!(v, [0xE5, 0x8E, 0x26]);
        let mut v = Vec::new();
        sleb(&mut v, -123456);
        assert_eq!(v, [0xC0, 0xBB, 0x78]);
        let mut v = Vec::new();
        sleb(&mut v, 63);
        assert_eq!(v, [0x3F]);
        let mut v = Vec::new();
        sleb(&mut v, 64);
        assert_eq!(v, [0xC0, 0x00]);
        let mut v = Vec::new();
        sleb(&mut v, -64);
        assert_eq!(v, [0x40]);
    }

    #[test]
    fn labels_resolve_to_relative_depths() {
        let mut f = Func::new(0);
        let a = f.block();
        let b = f.loop_();
        f.br(a); // depth 1
        f.br(b); // depth 0
        f.end();
        f.end();
        let body = f.finish();
        assert_eq!(&body[body.len() - 9..], &[op::LOOP, VOID, op::BR, 1, op::BR, 0, op::END, op::END, op::END]);
    }
}
