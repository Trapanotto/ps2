//! ISO 9660 image writer for test media (`examples/mkiso.rs`, unit tests).
//!
//! Layout: sectors 0-15 system area (zero: no PlayStation 2 logo), 16 primary volume
//! descriptor, 17 terminator, optionally a UDF volume recognition sequence (BEA01, NSR02,
//! TEA01; only the recognition sequence, which is what marks DVD-ROM media), then the L and M
//! path tables, the directories and the files. Files can be pinned to a fixed LBA (e.g. far
//! beyond 4 GiB in a sparse DVD-sized image); the image size can be padded to a given sector
//! count, and a second volume descriptor can mark the start of a second layer.

use super::SECTOR;

#[derive(Clone, Debug)]
pub struct Options {
    pub volume_id: String,
    /// Pad the image to this many sectors (the volume size in the descriptor follows).
    pub total_sectors: Option<u64>,
    /// Write a UDF volume recognition sequence (the reader then treats the image as a DVD).
    pub udf_vrs: bool,
    /// Dual layer: layer 0 ends here, a copy of the volume descriptors follows at +16.
    pub layer1_start: Option<u64>,
    /// Files placed at a fixed LBA (path, lba); they must lie beyond all other data.
    pub placements: Vec<(String, u64)>,
}

impl Default for Options {
    fn default() -> Self {
        Self { volume_id: "PS2TEST".into(), total_sectors: None, udf_vrs: false, layer1_start: None, placements: Vec::new() }
    }
}

/// A generated image: `data` holds sectors 0.., `pieces` data at fixed LBAs beyond it; the
/// rest up to `total_sectors` is zero.
pub struct Image {
    pub data: Vec<u8>,
    pub pieces: Vec<(u64, Vec<u8>)>,
    pub total_sectors: u64,
    /// (path, lba, size) of every file, for diagnostics.
    pub files: Vec<(String, u64, u64)>,
}

impl Image {
    /// Writes the image; the zero tail is created with `set_len` (sparse where the file
    /// system supports it).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::File::create(path)?;
        f.write_all(&self.data)?;
        for (lba, d) in &self.pieces {
            f.seek(SeekFrom::Start(lba * SECTOR as u64))?;
            f.write_all(d)?;
        }
        f.set_len(self.total_sectors * SECTOR as u64)?;
        Ok(())
    }

    /// The whole image in memory (small images only).
    pub fn flatten(&self) -> Vec<u8> {
        let mut v = self.data.clone();
        v.resize(self.total_sectors as usize * SECTOR, 0);
        for (lba, d) in &self.pieces {
            let a = *lba as usize * SECTOR;
            v[a..a + d.len()].copy_from_slice(d);
        }
        v
    }
}

fn both16(v: u16) -> [u8; 4] {
    let mut b = [0u8; 4];
    b[..2].copy_from_slice(&v.to_le_bytes());
    b[2..].copy_from_slice(&v.to_be_bytes());
    b
}

fn both32(v: u32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&v.to_le_bytes());
    b[4..].copy_from_slice(&v.to_be_bytes());
    b
}

/// Fixed timestamp (2026-01-01 00:00:00 UTC) for reproducible images.
const REC_DATE: [u8; 7] = [126, 1, 1, 0, 0, 0, 0];
const VD_DATE: &[u8; 17] = b"2026010100000000\0";

fn dir_record(name: &[u8], lba: u64, size: u64, dir: bool) -> Vec<u8> {
    let mut r = vec![0u8; 33];
    r[2..10].copy_from_slice(&both32(lba as u32));
    r[10..18].copy_from_slice(&both32(size as u32));
    r[18..25].copy_from_slice(&REC_DATE);
    r[25] = if dir { 2 } else { 0 };
    r[28..32].copy_from_slice(&both16(1));
    r[32] = name.len() as u8;
    r.extend_from_slice(name);
    if r.len() % 2 == 1 {
        r.push(0);
    }
    r[0] = r.len() as u8;
    r
}

fn pad_str(s: &str, n: usize) -> Vec<u8> {
    let mut v: Vec<u8> = s.bytes().take(n).collect();
    v.resize(n, b' ');
    v
}

struct Dir {
    name: String,
    parent: usize,
    children: Vec<usize>,
    files: Vec<usize>,
    lba: u64,
    size: u64,
}

fn valid_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 30 && n.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_' || c == b'.')
}

/// Builds an image from (path, contents) pairs. Paths use `/` or `\`, upper-case ISO 9660
/// level 1-ish names (A-Z, 0-9, `_`, `.`).
pub fn build(files: &[(String, Vec<u8>)], opt: &Options) -> Result<Image, String> {
    // Directory tree.
    let mut dirs = vec![Dir { name: String::new(), parent: 0, children: vec![], files: vec![], lba: 0, size: 0 }];
    let mut file_dir = Vec::new();
    for (i, (path, _)) in files.iter().enumerate() {
        let parts: Vec<&str> = path.split(['/', '\\']).filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            return Err(format!("empty path for file {i}"));
        }
        let mut d = 0;
        for p in &parts[..parts.len() - 1] {
            if !valid_name(p) {
                return Err(format!("invalid directory name {p:?}"));
            }
            d = match dirs[d].children.iter().copied().find(|&c| dirs[c].name == *p) {
                Some(c) => c,
                None => {
                    dirs.push(Dir { name: p.to_string(), parent: d, children: vec![], files: vec![], lba: 0, size: 0 });
                    let n = dirs.len() - 1;
                    dirs[d].children.push(n);
                    n
                }
            };
        }
        let leaf = parts[parts.len() - 1];
        if !valid_name(leaf) {
            return Err(format!("invalid file name {leaf:?}"));
        }
        dirs[d].files.push(i);
        file_dir.push((d, leaf.to_string()));
    }
    // Breadth-first order with sorted children (path table order).
    for d in 0..dirs.len() {
        let mut c = std::mem::take(&mut dirs[d].children);
        c.sort_by(|a, b| dirs[*a].name.cmp(&dirs[*b].name));
        dirs[d].children = c;
    }
    let mut order = vec![0usize];
    let mut k = 0;
    while k < order.len() {
        let d = order[k];
        order.extend(dirs[d].children.iter().copied());
        k += 1;
    }
    let mut number = vec![0usize; dirs.len()];
    for (n, &d) in order.iter().enumerate() {
        number[d] = n + 1;
    }

    // Directory record lists (sizes first: they do not depend on LBAs).
    let entries_of = |dirs: &Vec<Dir>, d: usize| -> Vec<(String, Option<usize>, Option<usize>)> {
        let mut v: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
        for &c in &dirs[d].children {
            v.push((dirs[c].name.clone(), Some(c), None));
        }
        for &f in &dirs[d].files {
            v.push((format!("{};1", file_dir[f].1), None, Some(f)));
        }
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    let dir_bytes = |dirs: &Vec<Dir>, d: usize| -> u64 {
        let mut recs = vec![34usize, 34];
        for (name, _, _) in entries_of(dirs, d) {
            recs.push(dir_record(name.as_bytes(), 0, 0, false).len());
        }
        let mut sectors = 1u64;
        let mut used = 0;
        for r in recs {
            if used + r > SECTOR {
                sectors += 1;
                used = 0;
            }
            used += r;
        }
        sectors * SECTOR as u64
    };

    // Path table.
    let mut pt_l = Vec::new();
    let mut pt_m = Vec::new();
    for &d in &order {
        let name: Vec<u8> = if d == 0 { vec![0] } else { dirs[d].name.bytes().collect() };
        let parent = number[dirs[d].parent] as u16;
        for (pt, be) in [(&mut pt_l, false), (&mut pt_m, true)] {
            pt.push(name.len() as u8);
            pt.push(0);
            pt.extend_from_slice(&[0; 4]); // LBA, patched below
            pt.extend_from_slice(&if be { parent.to_be_bytes() } else { parent.to_le_bytes() });
            pt.extend_from_slice(&name);
            if name.len() % 2 == 1 {
                pt.push(0);
            }
        }
    }
    let pt_sectors = (pt_l.len() as u64).div_ceil(SECTOR as u64);

    // Allocation.
    let mut lba = 18u64;
    if opt.udf_vrs {
        // PS2 DVD layout: CDVDMAN's cdrom file system does not take the path table location
        // from the volume descriptor on DVDs but reads it at LSN 257 (the area below is the
        // UDF bridge on mastered discs).
        lba = 257;
    }
    let pt_l_lba = lba;
    let pt_m_lba = lba + pt_sectors;
    lba += 2 * pt_sectors;
    for &d in &order {
        dirs[d].size = dir_bytes(&dirs, d);
        dirs[d].lba = lba;
        lba += dirs[d].size / SECTOR as u64;
    }
    let mut file_lba = vec![0u64; files.len()];
    let pinned = |i: usize| opt.placements.iter().find(|(p, _)| *p == files[i].0).map(|x| x.1);
    for i in 0..files.len() {
        if pinned(i).is_none() {
            file_lba[i] = lba;
            lba += (files[i].1.len() as u64).div_ceil(SECTOR as u64);
        }
    }
    let head_end = lba;
    let mut end = head_end;
    for i in 0..files.len() {
        if let Some(p) = pinned(i) {
            if p < head_end {
                return Err(format!("pinned file {} at LBA {p} overlaps the image head (ends at {head_end})", files[i].0));
            }
            file_lba[i] = p;
            end = end.max(p + (files[i].1.len() as u64).div_ceil(SECTOR as u64));
        }
    }
    if let Some(l1) = opt.layer1_start {
        end = end.max(l1 + 18);
    }
    let total = opt.total_sectors.unwrap_or(end).max(end);
    // Pinned pieces must not overlap each other or the layer-1 descriptors.
    if let Some(l1) = opt.layer1_start {
        if l1 < head_end {
            return Err("layer 1 start inside the image head".into());
        }
    }

    let mut data = vec![0u8; head_end as usize * SECTOR];
    let sec = |_: &mut Vec<u8>, l: u64| -> std::ops::Range<usize> { l as usize * SECTOR..(l as usize + 1) * SECTOR };

    // Patch path table LBAs.
    {
        let mut o = 0;
        for &d in &order {
            let l = dirs[d].lba as u32;
            pt_l[o + 2..o + 6].copy_from_slice(&l.to_le_bytes());
            pt_m[o + 2..o + 6].copy_from_slice(&l.to_be_bytes());
            let n = pt_l[o] as usize;
            o += 8 + n + (n % 2);
        }
    }
    data[pt_l_lba as usize * SECTOR..pt_l_lba as usize * SECTOR + pt_l.len()].copy_from_slice(&pt_l);
    data[pt_m_lba as usize * SECTOR..pt_m_lba as usize * SECTOR + pt_m.len()].copy_from_slice(&pt_m);

    // Directories.
    for &d in &order {
        let mut recs = vec![
            dir_record(&[0], dirs[d].lba, dirs[d].size, true),
            dir_record(&[1], dirs[dirs[d].parent].lba, dirs[dirs[d].parent].size, true),
        ];
        for (name, c, f) in entries_of(&dirs, d) {
            recs.push(match (c, f) {
                (Some(c), _) => dir_record(name.as_bytes(), dirs[c].lba, dirs[c].size, true),
                (_, Some(f)) => dir_record(name.as_bytes(), file_lba[f], files[f].1.len() as u64, false),
                _ => unreachable!(),
            });
        }
        let mut s = dirs[d].lba;
        let mut used = 0;
        for r in recs {
            if used + r.len() > SECTOR {
                s += 1;
                used = 0;
            }
            let a = s as usize * SECTOR + used;
            data[a..a + r.len()].copy_from_slice(&r);
            used += r.len();
        }
    }

    // Volume descriptors.
    let layer0_size = opt.layer1_start.unwrap_or(total);
    let mut pvd = vec![0u8; SECTOR];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[8..40].copy_from_slice(&pad_str("PLAYSTATION", 32));
    pvd[40..72].copy_from_slice(&pad_str(&opt.volume_id, 32));
    pvd[80..88].copy_from_slice(&both32(layer0_size as u32));
    pvd[120..124].copy_from_slice(&both16(1));
    pvd[124..128].copy_from_slice(&both16(1));
    pvd[128..132].copy_from_slice(&both16(SECTOR as u16));
    pvd[132..140].copy_from_slice(&both32(pt_l.len() as u32));
    pvd[140..144].copy_from_slice(&(pt_l_lba as u32).to_le_bytes());
    pvd[148..152].copy_from_slice(&(pt_m_lba as u32).to_be_bytes());
    pvd[156..190].copy_from_slice(&dir_record(&[0], dirs[0].lba, dirs[0].size, true));
    for (o, n) in [(190, 128), (318, 128), (446, 128), (574, 128)] {
        pvd[o..o + n].copy_from_slice(&pad_str("", n));
    }
    pvd[318..318 + 7].copy_from_slice(b"PS2EMU ");
    for o in [813, 830] {
        pvd[o..o + 17].copy_from_slice(VD_DATE);
    }
    for o in [847, 864] {
        pvd[o..o + 16].copy_from_slice(b"0000000000000000");
    }
    pvd[881] = 1;
    let mut term = vec![0u8; SECTOR];
    term[0] = 255;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 1;
    let r = sec(&mut data, 16);
    data[r].copy_from_slice(&pvd);
    let r = sec(&mut data, 17);
    data[r].copy_from_slice(&term);
    if opt.udf_vrs {
        for (k, id) in [b"BEA01", b"NSR02", b"TEA01"].iter().enumerate() {
            let r = sec(&mut data, 18 + k as u64);
            data[r.start] = 0;
            data[r.start + 1..r.start + 6].copy_from_slice(*id);
            data[r.start + 6] = 1;
        }
    }

    // Files.
    let mut pieces = Vec::new();
    let mut listing = Vec::new();
    for (i, (path, bytes)) in files.iter().enumerate() {
        let l = file_lba[i];
        listing.push((path.clone(), l, bytes.len() as u64));
        if l < head_end {
            let a = l as usize * SECTOR;
            data[a..a + bytes.len()].copy_from_slice(bytes);
        } else {
            pieces.push((l, bytes.clone()));
        }
    }
    if let Some(l1) = opt.layer1_start {
        // Layer 1 volume descriptors (PCSX2 looks for CD001 at layer1 + 16).
        let mut d = vec![0u8; 2 * SECTOR];
        d[..SECTOR].copy_from_slice(&pvd);
        d[SECTOR..].copy_from_slice(&term);
        let size = (total - l1) as u32;
        d[80..88].copy_from_slice(&both32(size));
        pieces.push((l1 + 16, d));
    }
    pieces.sort_by_key(|p| p.0);
    for w in pieces.windows(2) {
        if w[0].0 + (w[0].1.len() as u64).div_ceil(SECTOR as u64) > w[1].0 {
            return Err(format!("overlapping data at LBA {} and {}", w[0].0, w[1].0));
        }
    }
    Ok(Image { data, pieces, total_sectors: total, files: listing })
}

#[cfg(test)]
mod tests {
    use super::super::iso::Iso;
    use super::super::MemSource;
    use super::*;

    #[test]
    fn roundtrip_tree_and_placement() {
        let big: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
        let files = vec![
            ("SYSTEM.CNF".to_string(), b"BOOT2 = cdrom0:\\MAIN.ELF;1\r\n".to_vec()),
            ("DATA/SUB/DEEP.BIN".to_string(), vec![9u8; 3000]),
            ("DATA/A.TXT".to_string(), b"a".to_vec()),
            ("FAR.BIN".to_string(), big.clone()),
            ("EMPTY.DAT".to_string(), vec![]),
        ];
        let opt = Options { placements: vec![("FAR.BIN".into(), 5000)], total_sectors: Some(6000), ..Options::default() };
        let img = build(&files, &opt).unwrap();
        assert_eq!(img.total_sectors, 6000);
        let mut src = MemSource(img.flatten());
        let iso = Iso::open(&mut src).unwrap();
        assert_eq!(iso.volume_id, "PS2TEST");
        assert_eq!(iso.volume_sectors, 6000);
        let e = iso.lookup(&mut src, "cdrom0:\\DATA\\SUB\\DEEP.BIN;1").unwrap();
        assert_eq!(iso.read_file(&mut src, &e, 1 << 20).unwrap(), vec![9u8; 3000]);
        let e = iso.lookup(&mut src, "far.bin").unwrap();
        assert_eq!(e.lba, 5000);
        assert_eq!(iso.read_file(&mut src, &e, 1 << 20).unwrap(), big);
        assert_eq!(iso.lookup(&mut src, "EMPTY.DAT").unwrap().size, 0);
        assert!(iso.lookup(&mut src, "DATA").unwrap().dir);
        assert!(iso.lookup(&mut src, "NOPE").is_none());
        let names: Vec<String> = iso.list(&mut src, &iso.root.clone()).into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["DATA", "EMPTY.DAT", "FAR.BIN", "SYSTEM.CNF"]);
    }

    #[test]
    fn dual_layer_descriptor() {
        let files = vec![("SYSTEM.CNF".to_string(), b"BOOT2 = cdrom0:\\MAIN.ELF;1\r\n".to_vec())];
        let opt = Options { layer1_start: Some(3000), total_sectors: Some(5000), udf_vrs: true, ..Options::default() };
        let img = build(&files, &opt).unwrap();
        let mut src = MemSource(img.flatten());
        let iso = Iso::open(&mut src).unwrap();
        assert_eq!(iso.volume_sectors, 3000);
        assert_eq!(iso.find_layer1(&mut src), Some(3000));
    }
}
