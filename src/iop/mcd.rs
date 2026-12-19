//! PS2 memory card (8 MB) behind the SIO2 card protocol.
//!
//! Image layout: raw `.ps2` format, 16384 pages x (512 data + 16 spare) = 8,650,752 bytes.
//! The spare area holds a 3-byte Hamming ECC for each 128-byte chunk (12 bytes) followed by
//! 4 unused bytes (written as 0x00 by the BIOS). Erased flash reads 0xFF, programming can only clear bits.
//!
//! # Protocol (what the BIOS MCMAN/XMCMAN sends through SIO2, device byte 0x81)
//!
//! Every reply starts with 0xFF, has the card flags (0x2B) at index 2 and ends with the
//! terminator byte (default 0x55, changeable with 0x27). Commands:
//! `11/12` probe / reset, `21/22/23` set erase / write / read page pointer (u32 LE page +
//! XOR checksum), `26` card specs, `27/28` set / get terminator (`28` replies `FF xx 2B term
//! term`; MCMAN re-probes a known card with it), `82` erase the block at the
//! erase pointer, `42` stage `len` bytes for writing, `81` end of transaction (commits the staged page),
//! `43/52` read `len` bytes of the raw page stream (data + spare, continuing across pages),
//! `F0..F7` authentication family (correctly framed, zero payloads: no MagicGate keys).
//!
//! The exact byte positions inside the replies were written from public documentation and
//! checked only against the real BIOS' behaviour (see README); unknown commands are
//! answered with the generic `FF 00 2B .. term` frame and recorded in `unknown`.

pub const PAGE_SIZE: usize = 512;
pub const SPARE_SIZE: usize = 16;
pub const RAW_PAGE: usize = PAGE_SIZE + SPARE_SIZE;
pub const PAGES: usize = 16384;
pub const PAGES_PER_BLOCK: usize = 16;
pub const IMAGE_SIZE: usize = RAW_PAGE * PAGES;
pub const DATA_SIZE: usize = PAGE_SIZE * PAGES;

const FLAGS: u8 = 0x2B;
const TERM_DEFAULT: u8 = 0x55;

/// XOR of all bytes (the protocol's checksum).
pub fn checksum(d: &[u8]) -> u8 {
    d.iter().fold(0, |a, b| a ^ b)
}

fn parity(v: u8) -> u8 {
    (v.count_ones() & 1) as u8
}

/// Column parity masks and their bit position in ECC byte 0 (bits 3 and 7 are unused).
const COL_MASKS: [(u8, u8); 6] = [(0x55, 0), (0x33, 1), (0x0F, 2), (0xAA, 4), (0xCC, 5), (0xF0, 6)];

fn col_parity(v: u8) -> u8 {
    COL_MASKS.iter().fold(0, |a, &(m, bit)| a | parity(v & m) << bit)
}

/// 3-byte Hamming ECC of 128 bytes, in the convention the BIOS' MCMAN writes (checked
/// against a card formatted by the real BIOS): byte 0 = 0x77 ^ column parity (bits 0/1/2
/// over the bit groups 0x55/0x33/0x0F, bits 4/5/6 over 0xAA/0xCC/0xF0), byte 1 = 0x7F ^
/// XOR of `!index & 0x7F` and byte 2 = 0x7F ^ XOR of `index` over all bytes with odd
/// parity. 128 x 0xFF yields 77 7F 7F.
pub fn ecc128(d: &[u8]) -> [u8; 3] {
    debug_assert!(d.len() >= 128);
    let mut col = 0u8;
    let mut inv = 0u8;
    let mut idx = 0u8;
    for (i, &b) in d[..128].iter().enumerate() {
        col ^= b;
        if parity(b) != 0 {
            idx ^= i as u8;
            inv ^= !(i as u8) & 0x7F;
        }
    }
    [0x77 ^ col_parity(col), 0x7F ^ inv, 0x7F ^ idx]
}

pub enum EccResult {
    Ok,
    /// Single-bit error at (byte index, bit); can be corrected.
    Correctable(usize, u8),
    /// ECC byte itself damaged (data fine) or multi-bit error.
    Uncorrectable,
}

/// Compare `d` with its stored ECC.
pub fn ecc_check(d: &[u8], stored: &[u8]) -> EccResult {
    let c = ecc128(d);
    let s = [c[0] ^ stored[0], c[1] ^ stored[1], c[2] ^ stored[2]];
    if s == [0; 3] {
        return EccResult::Ok;
    }
    // The constant inversions cancel in the XOR. A single data-bit error at (byte i, bit b)
    // sets exactly one bit of each column pair (0/4, 1/5, 2/6; the high one when b has
    // that bit set) and the line syndromes !i and i.
    let (cp, inv, idx) = (s[0], s[1], s[2]);
    let pairs_ok = ((cp ^ (cp >> 4)) & 0x07) == 0x07 && cp & 0x88 == 0;
    if pairs_ok && inv ^ idx == 0x7F && idx & 0x80 == 0 {
        return EccResult::Correctable(idx as usize, (cp >> 4) & 7);
    }
    EccResult::Uncorrectable
}

/// Spare area (16 bytes) for a 512-byte page.
pub fn page_spare(data: &[u8]) -> [u8; SPARE_SIZE] {
    let mut sp = [0u8; SPARE_SIZE];
    for c in 0..4 {
        let e = ecc128(&data[c * 128..c * 128 + 128]);
        sp[c * 3..c * 3 + 3].copy_from_slice(&e);
    }
    sp
}

/// Spare area as earlier versions of this emulator wrote it (inverted ECC with different
/// column bits, 0xFF padding); only used to recognise and convert such images.
fn legacy_spare(data: &[u8]) -> [u8; SPARE_SIZE] {
    let mut sp = [0xFFu8; SPARE_SIZE];
    for c in 0..4 {
        let d = &data[c * 128..c * 128 + 128];
        let (mut col, mut lo, mut hi) = (0u8, 0u8, 0u8);
        for (i, &b) in d.iter().enumerate() {
            col ^= b;
            if parity(b) != 0 {
                lo ^= i as u8;
                hi ^= !(i as u8) & 0x7F;
            }
        }
        let cp = [0x55, 0xAA, 0x33, 0xCC, 0x0F, 0xF0].iter().enumerate().fold(0u8, |a, (k, &m)| a | parity(col & m) << k);
        sp[c * 3..c * 3 + 3].copy_from_slice(&[!cp, !hi, !lo]);
    }
    sp
}

pub struct MemCard {
    /// `PAGES` x (512 data + 16 spare).
    pub raw: Vec<u8>,
    /// One bit per page written or erased since the last `clear_dirty`.
    pub dirty_bits: Vec<u8>,
    pub dirty: bool,
    /// Counts every modification (cheap change detection for debounced saving).
    pub generation: u32,
    term: u8,
    erase_page: u32,
    write_page: u32,
    /// Flat byte index into `raw` for the next read.
    read_idx: usize,
    stage: [u8; RAW_PAGE],
    stage_len: usize,
    /// Commands the card did not know (command, sub-command), for diagnostics.
    pub unknown: Vec<(u8, u8)>,
    /// First card access after insertion (reported once in probe replies' state byte).
    pub fresh: bool,
}

impl MemCard {
    /// Blank card: all flash erased (0xFF), spare erased. The BIOS / a game formats it.
    pub fn new_blank() -> Self {
        Self {
            raw: vec![0xFF; IMAGE_SIZE],
            dirty_bits: vec![0; PAGES / 8],
            dirty: false,
            generation: 0,
            term: TERM_DEFAULT,
            erase_page: 0,
            write_page: 0,
            read_idx: 0,
            stage: [0xFF; RAW_PAGE],
            stage_len: 0,
            unknown: Vec::new(),
            fresh: true,
        }
    }

    /// Import a `.ps2` image (8,650,752 bytes) or a bare 8 MiB image (ECC is generated).
    pub fn from_image(img: &[u8]) -> Option<Self> {
        let mut c = Self::new_blank();
        match img.len() {
            IMAGE_SIZE => {
                c.raw.copy_from_slice(img);
                // Images written by earlier versions of this emulator used another ECC
                // convention (inverted, 0xFF padding): give those pages the BIOS' ECC.
                for p in 0..PAGES {
                    let o = p * RAW_PAGE;
                    let d = &c.raw[o..o + PAGE_SIZE];
                    if c.raw[o + PAGE_SIZE..o + RAW_PAGE] == legacy_spare(d) && !d.iter().all(|&b| b == 0xFF) {
                        let sp = page_spare(d);
                        c.raw[o + PAGE_SIZE..o + RAW_PAGE].copy_from_slice(&sp);
                    }
                }
            }
            DATA_SIZE => {
                for p in 0..PAGES {
                    let d = &img[p * PAGE_SIZE..(p + 1) * PAGE_SIZE];
                    c.raw[p * RAW_PAGE..p * RAW_PAGE + PAGE_SIZE].copy_from_slice(d);
                    let sp = page_spare(d);
                    c.raw[p * RAW_PAGE + PAGE_SIZE..(p + 1) * RAW_PAGE].copy_from_slice(&sp);
                }
            }
            _ => return None,
        }
        Some(c)
    }

    /// Correctly formatted empty card, laid out exactly as the BIOS' own format leaves it
    /// (compared page by page with a card formatted through the BIOS browser): superblock
    /// (page 0), indirect FAT cluster 8, FAT clusters 9..=40, root directory cluster 41,
    /// every other page of blocks 0..=5 programmed as 0xFF with ECC, block 1023 (backup
    /// block 1) holding a copy of block 0, block 1022 (backup block 2) erased. Directory
    /// times are 2004-01-01 00:00:00, the date the emulated RTC reports.
    pub fn new_formatted() -> Self {
        let mut c = Self::new_blank();
        let mut sb = [0u8; PAGE_SIZE];
        sb[..28].copy_from_slice(b"Sony PS2 Memory Card Format ");
        sb[28..35].copy_from_slice(b"1.2.0.0");
        let w16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        let w32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        w16(&mut sb, 0x28, PAGE_SIZE as u16);
        w16(&mut sb, 0x2A, 2); // pages per cluster
        w16(&mut sb, 0x2C, PAGES_PER_BLOCK as u16);
        w16(&mut sb, 0x2E, 0xFF00);
        w32(&mut sb, 0x30, 8192); // clusters per card
        w32(&mut sb, 0x34, 41); // first allocatable cluster
        w32(&mut sb, 0x38, 8135); // last allocatable cluster (relative)
        w32(&mut sb, 0x3C, 0); // root directory cluster (relative)
        w32(&mut sb, 0x40, 1023); // backup block 1
        w32(&mut sb, 0x44, 1022); // backup block 2
        for i in 0..32 {
            w32(&mut sb, 0x50 + i * 4, 0); // ifc list
            w32(&mut sb, 0xD0 + i * 4, 0xFFFF_FFFF); // bad block list
        }
        w32(&mut sb, 0x50, 8);
        sb[0x150] = 2; // card type: PS2
        sb[0x151] = FLAGS;
        // The rest is what MCMAN stores there: cluster size, FAT entries per cluster,
        // clusters per block, -1, max. allocatable clusters, then unprogrammed bytes.
        w32(&mut sb, 0x154, 1024);
        w32(&mut sb, 0x158, 256);
        w32(&mut sb, 0x15C, 8);
        w32(&mut sb, 0x160, 0xFFFF_FFFF);
        w32(&mut sb, 0x170, 8001);
        sb[0x17C..].iter_mut().for_each(|b| *b = 0xFF);
        c.program_page(0, &sb);

        // Indirect FAT cluster 8 (pages 16, 17): FAT clusters 9..=40.
        let mut ifc = [0xFFu8; 1024];
        for i in 0..32u32 {
            ifc[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&(9 + i).to_le_bytes());
        }
        c.program_cluster(8, &ifc);
        // FAT: entry 0 (root directory) = end of chain, the allocatable rest free, entries
        // past the allocatable range marked used.
        for f in 0..32usize {
            let mut fat = [0u8; 1024];
            for e in 0..256usize {
                let n = f * 256 + e;
                let v: u32 = if n == 0 || n >= 8135 { 0xFFFF_FFFF } else { 0x7FFF_FFFF };
                fat[e * 4..e * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            c.program_cluster(9 + f, &fat);
        }
        // Root directory (cluster 41): "." and "..".
        let mut root = [0u8; 1024];
        let entry = |mode: u16, len: u32, name: &[u8]| {
            let mut e = [0u8; 512];
            e[0..2].copy_from_slice(&mode.to_le_bytes());
            e[4..8].copy_from_slice(&len.to_le_bytes());
            let ts = [0, 0, 0, 0, 1, 1, 0xD4, 0x07]; // 2004-01-01 00:00:00
            e[8..16].copy_from_slice(&ts);
            e[24..32].copy_from_slice(&ts);
            e[64..64 + name.len()].copy_from_slice(name);
            e
        };
        root[..512].copy_from_slice(&entry(0x8427, 2, b"."));
        root[512..].copy_from_slice(&entry(0xA426, 0, b".."));
        c.program_cluster(41, &root);
        // Remaining pages of blocks 0..=5: programmed 0xFF (valid ECC).
        let ff = [0xFFu8; PAGE_SIZE];
        for p in 1..6 * PAGES_PER_BLOCK {
            if c.page_spare(p).iter().all(|&b| b == 0xFF) {
                c.program_page(p, &ff);
            }
        }
        // Backup block 1 = copy of block 0.
        let b1 = 1023 * PAGES_PER_BLOCK;
        for p in 0..PAGES_PER_BLOCK {
            let d = c.page_data(p).to_vec();
            c.program_page(b1 + p, &d);
        }
        c.dirty = false;
        c.dirty_bits.iter_mut().for_each(|b| *b = 0);
        c.generation = 0;
        c
    }

    fn program_cluster(&mut self, cluster: usize, d: &[u8; 1024]) {
        self.program_page(cluster * 2, &d[..512]);
        self.program_page(cluster * 2 + 1, &d[512..]);
    }

    /// Write data and a matching ECC into a page (formatter / tests); bypasses the protocol.
    pub fn program_page(&mut self, page: usize, data: &[u8]) {
        let o = page * RAW_PAGE;
        self.raw[o..o + PAGE_SIZE].copy_from_slice(data);
        let sp = page_spare(data);
        self.raw[o + PAGE_SIZE..o + RAW_PAGE].copy_from_slice(&sp);
        self.mark(page);
    }

    pub fn page_data(&self, page: usize) -> &[u8] {
        &self.raw[page * RAW_PAGE..page * RAW_PAGE + PAGE_SIZE]
    }

    pub fn page_spare(&self, page: usize) -> &[u8] {
        &self.raw[page * RAW_PAGE + PAGE_SIZE..(page + 1) * RAW_PAGE]
    }

    fn mark(&mut self, page: usize) {
        self.dirty_bits[page / 8] |= 1 << (page % 8);
        self.dirty = true;
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
        self.dirty_bits.iter_mut().for_each(|b| *b = 0);
    }

    /// Erase the block containing `page`: data and spare become 0xFF.
    pub fn erase_block(&mut self, page: usize) {
        let first = (page & !(PAGES_PER_BLOCK - 1)) % PAGES;
        let a = first * RAW_PAGE;
        self.raw[a..a + PAGES_PER_BLOCK * RAW_PAGE].iter_mut().for_each(|b| *b = 0xFF);
        for p in first..first + PAGES_PER_BLOCK {
            self.mark(p);
        }
    }

    /// Program a page: bits can only be cleared. `spare` of `None` generates the ECC from
    /// the resulting page contents.
    pub fn write_page(&mut self, page: usize, data: &[u8], spare: Option<&[u8]>) {
        let o = (page % PAGES) * RAW_PAGE;
        for i in 0..PAGE_SIZE {
            self.raw[o + i] &= data[i];
        }
        match spare {
            Some(s) => {
                for i in 0..SPARE_SIZE.min(s.len()) {
                    self.raw[o + PAGE_SIZE + i] &= s[i];
                }
            }
            None => {
                let sp = page_spare(&self.raw[o..o + PAGE_SIZE]);
                for i in 0..SPARE_SIZE {
                    self.raw[o + PAGE_SIZE + i] &= sp[i];
                }
            }
        }
        self.mark(page % PAGES);
    }

    /// Program the staged page (data and, when the host sent it, the spare bytes).
    fn commit_stage(&mut self) {
        let sp = if self.stage_len > PAGE_SIZE { Some(self.stage[PAGE_SIZE..].to_vec()) } else { None };
        let data = self.stage[..PAGE_SIZE].to_vec();
        self.write_page(self.write_page as usize, &data, sp.as_deref());
        self.write_page = self.write_page.wrapping_add(1);
        self.stage = [0xFF; RAW_PAGE];
        self.stage_len = 0;
    }

    /// Process one SIO2 transfer to this card. `inp` is the command (starts with 0x81);
    /// the reply has `n_out` bytes.
    pub fn transfer(&mut self, inp: &[u8], n_out: usize) -> Vec<u8> {
        let n = n_out.max(4);
        let mut r = vec![0u8; n];
        let at = |i: usize| inp.get(i).copied().unwrap_or(0);
        let cmd = at(1);
        r[0] = 0xFF;
        let mut auth = false;
        let mut data_reply = false;
        match cmd {
            0x11 | 0x12 => {}
            0x21..=0x23 => {
                let a = [at(2), at(3), at(4), at(5)];
                if checksum(&a) == at(6) {
                    let page = u32::from_le_bytes(a);
                    match cmd {
                        0x21 => self.erase_page = page,
                        0x22 => {
                            self.write_page = page;
                            self.stage = [0xFF; RAW_PAGE];
                            self.stage_len = 0;
                        }
                        _ => self.read_idx = (page as usize % PAGES) * RAW_PAGE,
                    }
                } else {
                    r[1] = 0xFF;
                }
            }
            0x26 => {
                // sector size, pages per block, pages per card, XOR checksum
                let mut spec = [0u8; 8];
                spec[0..2].copy_from_slice(&(PAGE_SIZE as u16).to_le_bytes());
                spec[2..4].copy_from_slice(&(PAGES_PER_BLOCK as u16).to_le_bytes());
                spec[4..8].copy_from_slice(&(PAGES as u32).to_le_bytes());
                for (i, v) in spec.iter().enumerate() {
                    if 3 + i < n {
                        r[3 + i] = *v;
                    }
                }
                if n > 11 {
                    r[11] = checksum(&spec);
                }
                r[2] = FLAGS; // card flags
                data_reply = true;
            }
            0x27 => self.term = at(2),
            0x28 => {
                // 81 28 00 00 00 -> FF xx 2B term term: MCMAN's quick re-probe (used before
                // every format / write sequence) requires the terminator at index 3 and
                // treats 0x66 there as "busy".
                r[2] = FLAGS;
                if n > 4 {
                    r[3] = self.term;
                }
                data_reply = true;
            }
            0x82 => self.erase_block(self.erase_page as usize),
            0x81 => {
                // end of a read / write transaction: commit what was staged
                if self.stage_len > 0 {
                    self.commit_stage();
                }
            }
            0x42 => {
                // 81 42 len data[len] checksum
                let len = at(2) as usize;
                let data: Vec<u8> = (0..len).map(|i| at(3 + i)).collect();
                if checksum(&data) == at(3 + len) {
                    for b in data {
                        if self.stage_len < RAW_PAGE {
                            self.stage[self.stage_len] = b;
                            self.stage_len += 1;
                        }
                    }
                } else {
                    r[1] = 0xFF;
                }
            }
            0x43 | 0x52 => {
                // 81 43 len 00 | 00 x len | cs | term  ->  FF 00 2B 00? data cs term
                let len = at(2) as usize;
                let start = 4;
                let mut d = Vec::with_capacity(len);
                for _ in 0..len {
                    d.push(self.raw[self.read_idx]);
                    self.read_idx = (self.read_idx + 1) % self.raw.len();
                }
                for (i, v) in d.iter().enumerate() {
                    if start + i < n {
                        r[start + i] = *v;
                    }
                }
                if start + len < n {
                    r[start + len] = checksum(&d);
                }
                data_reply = true;
                if n > 3 {
                    r[3] = FLAGS;
                }
            }
            0xF0..=0xF7 | 0xBF => {
                // Authentication family (SECRMAN relays between card and mechacon; the
                // mechacon decides, `cdvd::mg_scmd` accepts every step). PLACEHOLDER: the
                // card has no MagicGate keys, its 8-byte "get" payloads are zeros (with a
                // matching XOR); only the framing is real (flags, payload + XOR, terminator).
                // F3 (reset auth) and F7 01 (auth start) carry no data.
                auth = true;
            }
            _ => self.unknown.push((cmd, at(2))),
        }
        if auth && n == 5 {
            r[3] = FLAGS;
        } else if auth && n == 14 && matches!(at(2), 1 | 2 | 4 | 0x0F | 0x11 | 0x13) {
            // "get" step: card -> host, 8 payload bytes + XOR
            r[3] = FLAGS;
            r[12] = checksum(&r[4..12]);
        } else if !data_reply {
            // "send" step (host payload echoed with zeros) and simple commands
            r[n - 2] = FLAGS;
        }
        r[n - 1] = self.term;
        r.truncate(n_out.max(1));
        if n_out < 4 {
            // too short for the frame: keep what fits
        }
        r
    }

    /// Debug: dump a human-readable name of a command.
    pub fn cmd_name(cmd: u8) -> &'static str {
        match cmd {
            0x11 => "probe",
            0x12 => "reset",
            0x21 => "set-erase",
            0x22 => "set-write",
            0x23 => "set-read",
            0x26 => "specs",
            0x27 => "set-term",
            0x28 => "get-term",
            0x42 => "write-data",
            0x43 => "read-data",
            0x52 => "read-data2",
            0x81 => "end-rw",
            0x82 => "erase",
            0xF0..=0xF7 => "auth",
            _ => "?",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(c: &mut MemCard, bytes: &[u8]) -> Vec<u8> {
        c.transfer(bytes, bytes.len())
    }

    fn ptr(c: &mut MemCard, op: u8, page: u32) {
        let a = page.to_le_bytes();
        let mut p = vec![0x81, op];
        p.extend_from_slice(&a);
        p.push(checksum(&a));
        p.extend_from_slice(&[0, 0]);
        cmd(c, &p);
    }

    fn read_chunk(c: &mut MemCard, len: usize) -> Vec<u8> {
        let mut p = vec![0u8; len + 6];
        p[0] = 0x81;
        p[1] = 0x43;
        p[2] = len as u8;
        let r = cmd(c, &p);
        let d = r[4..4 + len].to_vec();
        assert_eq!(r[4 + len], checksum(&d));
        d
    }

    fn write_chunk(c: &mut MemCard, d: &[u8]) {
        let mut p = vec![0x81, 0x42, d.len() as u8];
        p.extend_from_slice(d);
        p.push(checksum(d));
        p.push(0);
        cmd(c, &p);
    }

    #[test]
    fn ecc_convention_and_single_bit_correction() {
        // MCMAN's convention: a chunk of 0xFF has ECC 77 7F 7F, the spare's last 4 bytes are 0.
        assert_eq!(ecc128(&[0xFF; 128]), [0x77, 0x7F, 0x7F]);
        assert_eq!(page_spare(&[0xFF; 512])[9..], [0x77, 0x7F, 0x7F, 0, 0, 0, 0]);
        // one odd-parity byte at index 5: line syndromes !5 / 5, column parity of bit 0
        let mut one = [0u8; 128];
        one[5] = 1;
        assert_eq!(ecc128(&one), [0x77 ^ 0x07, 0x7F ^ (!5u8 & 0x7F), 0x7F ^ 5]);
        let mut d = [0u8; 128];
        for (i, b) in d.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37) ^ 0x5A;
        }
        let e = ecc128(&d);
        assert!(matches!(ecc_check(&d, &e), EccResult::Ok));
        for byte in [0usize, 1, 17, 64, 127] {
            for bit in 0..8u8 {
                let mut x = d;
                x[byte] ^= 1 << bit;
                match ecc_check(&x, &e) {
                    EccResult::Correctable(b, bi) => assert_eq!((b, bi), (byte, bit)),
                    _ => panic!("byte {byte} bit {bit} not located"),
                }
            }
        }
        let mut x = d;
        x[3] ^= 1;
        x[90] ^= 4;
        assert!(matches!(ecc_check(&x, &e), EccResult::Uncorrectable));
    }

    #[test]
    fn erase_and_program_semantics() {
        let mut c = MemCard::new_blank();
        let page = [0xA5u8; 512];
        c.write_page(20, &page, None);
        assert_eq!(c.page_data(20), &page);
        assert_eq!(c.page_spare(20)[..3], ecc128(&page[..128]));
        // writing can only clear bits
        c.write_page(20, &[0x0F; 512], None);
        assert!(c.page_data(20).iter().all(|&b| b == 0xA5 & 0x0F));
        // erase the whole 16-page block
        c.erase_block(23);
        for p in 16..32 {
            assert!(c.page_data(p).iter().all(|&b| b == 0xFF));
            assert!(c.page_spare(p).iter().all(|&b| b == 0xFF));
        }
        assert!(c.dirty);
        assert_ne!(c.dirty_bits[2], 0);
        c.clear_dirty();
        assert!(!c.dirty && c.dirty_bits.iter().all(|&b| b == 0));
    }

    #[test]
    fn protocol_page_round_trip() {
        let mut c = MemCard::new_blank();
        let r = cmd(&mut c, &[0x81, 0x11, 0, 0]);
        assert_eq!(r, vec![0xFF, 0, FLAGS, 0x55]);
        // terminator
        cmd(&mut c, &[0x81, 0x27, 0x66, 0]);
        assert_eq!(cmd(&mut c, &[0x81, 0x28, 0, 0])[3], 0x66);
        // the 5-byte form MCMAN uses: terminator at index 3 (0x66 would mean "busy" there)
        cmd(&mut c, &[0x81, 0x27, 0x5A, 0]);
        assert_eq!(cmd(&mut c, &[0x81, 0x28, 0, 0, 0]), vec![0xFF, 0, FLAGS, 0x5A, 0x5A]);
        cmd(&mut c, &[0x81, 0x27, 0x55, 0]);
        // specs
        let r = cmd(&mut c, &[0x81, 0x26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&r[3..11], &[0x00, 0x02, 0x10, 0x00, 0x00, 0x40, 0x00, 0x00]);
        assert_eq!(r[11], checksum(&r[3..11]));
        // erase block 3 (pages 48..63), write page 50, read back data + spare
        ptr(&mut c, 0x21, 48);
        cmd(&mut c, &[0x81, 0x82, 0, 0]);
        let data: Vec<u8> = (0..512).map(|i| (i * 7 + 3) as u8).collect();
        ptr(&mut c, 0x22, 50);
        for ch in data.chunks(128) {
            write_chunk(&mut c, ch);
        }
        cmd(&mut c, &[0x81, 0x81, 0, 0]);
        ptr(&mut c, 0x23, 50);
        let mut got = Vec::new();
        for _ in 0..4 {
            got.extend(read_chunk(&mut c, 128));
        }
        assert_eq!(got, data);
        let spare = read_chunk(&mut c, 16);
        assert_eq!(&spare[..3], &ecc128(&data[..128]));
        assert_eq!(&spare[9..12], &ecc128(&data[384..]));
        // the stream continues with the next page (erased)
        assert!(read_chunk(&mut c, 32).iter().all(|&b| b == 0xFF));
        // bad checksum is rejected
        ptr(&mut c, 0x22, 51);
        let mut p = vec![0x81, 0x42, 4, 1, 2, 3, 4, 0x00, 0];
        p[7] = 0x77;
        cmd(&mut c, &p);
        cmd(&mut c, &[0x81, 0x81, 0, 0]);
        assert!(c.page_data(51).iter().all(|&b| b == 0xFF));
    }

    #[test]
    fn image_import_and_format() {
        let c = MemCard::new_formatted();
        assert_eq!(c.raw.len(), IMAGE_SIZE);
        let sb = c.page_data(0);
        assert_eq!(&sb[..28], b"Sony PS2 Memory Card Format ");
        assert_eq!(&sb[28..35], b"1.2.0.0");
        assert_eq!(u16::from_le_bytes([sb[0x28], sb[0x29]]), 512);
        assert_eq!(u32::from_le_bytes(sb[0x30..0x34].try_into().unwrap()), 8192);
        assert_eq!(u32::from_le_bytes(sb[0x50..0x54].try_into().unwrap()), 8);
        assert_eq!(sb[0x150], 2);
        // spare ECC valid for programmed pages
        assert!(matches!(ecc_check(&sb[..128], c.page_spare(0)), EccResult::Ok));
        // root dir at cluster 41
        let d = c.page_data(82);
        assert_eq!(u16::from_le_bytes([d[0], d[1]]), 0x8427);
        assert_eq!(&d[64..65], b".");
        assert_eq!(&c.page_data(83)[64..66], b"..");
        // FAT: first entry end of chain, second free, entries from 8135 on (past the
        // allocatable clusters) used
        let fat = c.page_data(18);
        assert_eq!(&fat[..4], &[0xFF; 4]);
        assert_eq!(&fat[4..8], &0x7FFF_FFFFu32.to_le_bytes());
        let last = c.page_data(81); // FAT entries 8064..8191
        assert_eq!(&last[(8134 - 8064) * 4..][..4], &0x7FFF_FFFFu32.to_le_bytes());
        assert_eq!(&last[(8135 - 8064) * 4..][..4], &[0xFF; 4]);
        // superblock tail as MCMAN writes it
        assert_eq!(sb[0x151], FLAGS);
        assert_eq!(u32::from_le_bytes(sb[0x154..0x158].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(sb[0x170..0x174].try_into().unwrap()), 8001);
        assert!(sb[0x17C..].iter().all(|&b| b == 0xFF));
        // blocks 0..=5 fully programmed, block 1023 = copy of block 0, block 1022 erased
        for p in 0..96 {
            assert_eq!(&c.page_spare(p)[12..], &[0; 4], "page {p}");
            for k in 0..4 {
                assert!(matches!(ecc_check(&c.page_data(p)[k * 128..][..128], &c.page_spare(p)[k * 3..]), EccResult::Ok));
            }
        }
        assert!(c.page_spare(96).iter().all(|&b| b == 0xFF));
        for p in 0..16 {
            assert_eq!(c.page_data(1023 * 16 + p), c.page_data(p));
            assert_eq!(c.page_spare(1023 * 16 + p), c.page_spare(p));
            assert!(c.page_spare(1022 * 16 + p).iter().all(|&b| b == 0xFF));
        }
        // images round trip; bare 8 MiB images get ECC generated
        let c2 = MemCard::from_image(&c.raw).unwrap();
        assert_eq!(c2.raw, c.raw);
        let mut bare = Vec::new();
        for p in 0..PAGES {
            bare.extend_from_slice(c.page_data(p));
        }
        let c3 = MemCard::from_image(&bare).unwrap();
        assert_eq!(c3.page_spare(0), c.page_spare(0));
        assert!(MemCard::from_image(&bare[..100]).is_none());
        // images with the old ECC convention are converted, erased pages stay erased
        let mut old = c.raw.clone();
        for p in [0usize, 82, 200] {
            let d = c.page_data(p).to_vec();
            old[p * RAW_PAGE + PAGE_SIZE..(p + 1) * RAW_PAGE].copy_from_slice(&legacy_spare(&d));
        }
        let c4 = MemCard::from_image(&old).unwrap();
        assert_eq!(c4.raw, c.raw);
        assert!(!c.dirty);
    }
}

crate::savestate::snap_struct!(MemCard { raw, dirty_bits, dirty, generation, term, erase_page, write_page, read_idx, stage, stage_len, fresh } skip { unknown });
impl Default for MemCard {
    fn default() -> Self {
        Self::new_blank()
    }
}
