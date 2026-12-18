//! Minimal ISO 9660 reader: primary volume descriptor, directory lookup, file reads.

use super::{SectorSource, SECTOR};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub lba: u64,
    pub size: u64,
    pub dir: bool,
    /// Name without the `;1` version suffix.
    pub name: String,
}

pub struct Iso {
    pub root: Entry,
    pub volume_id: String,
    /// Volume space size from the primary volume descriptor.
    pub volume_sectors: u64,
}

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Normalised name for comparisons: upper case, no `;version`, no trailing dot.
fn norm(name: &str) -> String {
    let n = name.split(';').next().unwrap_or("");
    n.trim_end_matches('.').to_ascii_uppercase()
}

fn parse_record(r: &[u8]) -> Option<Entry> {
    if r.len() < 34 {
        return None;
    }
    let nlen = r[32] as usize;
    let raw = r.get(33..33 + nlen)?;
    let name = match raw {
        [0] => ".".to_string(),
        [1] => "..".to_string(),
        _ => norm(&String::from_utf8_lossy(raw)),
    };
    Some(Entry { lba: le32(r, 2) as u64, size: le32(r, 10) as u64, dir: r[25] & 2 != 0, name })
}

impl Iso {
    /// Finds the primary volume descriptor (sectors 16..32).
    pub fn open(src: &mut dyn SectorSource) -> Option<Iso> {
        let mut b = [0u8; SECTOR];
        for lba in 16..32u64 {
            if lba >= src.sectors() || src.read(lba, &mut b).is_err() {
                return None;
            }
            if &b[1..6] != b"CD001" {
                return None;
            }
            match b[0] {
                1 => {
                    let root = parse_record(&b[156..190])?;
                    let volume_id = String::from_utf8_lossy(&b[40..72]).trim_end().to_string();
                    return Some(Iso { root, volume_id, volume_sectors: le32(&b, 80) as u64 });
                }
                255 => return None,
                _ => {}
            }
        }
        None
    }

    /// Entries of a directory (without `.` and `..`).
    pub fn list(&self, src: &mut dyn SectorSource, dir: &Entry) -> Vec<Entry> {
        let mut out = Vec::new();
        let n = dir.size.div_ceil(SECTOR as u64).min(256);
        let mut b = [0u8; SECTOR];
        for s in 0..n {
            if src.read(dir.lba + s, &mut b).is_err() {
                break;
            }
            let mut o = 0;
            while o < SECTOR {
                let len = b[o] as usize;
                if len == 0 || o + len > SECTOR {
                    break; // rest of the sector is padding
                }
                if let Some(e) = parse_record(&b[o..o + len]) {
                    if e.name != "." && e.name != ".." {
                        out.push(e);
                    }
                }
                o += len;
            }
        }
        out
    }

    /// Looks up a path such as `SYSTEM.CNF`, `DATA\MAIN.ELF;1` or `cdrom0:\SLUS_200.02;1`.
    pub fn lookup(&self, src: &mut dyn SectorSource, path: &str) -> Option<Entry> {
        let path = path.split_once(':').map_or(path, |(_, p)| p);
        let mut cur = self.root.clone();
        for part in path.split(['\\', '/']).filter(|p| !p.is_empty()) {
            if !cur.dir {
                return None;
            }
            let want = norm(part);
            cur = self.list(src, &cur).into_iter().find(|e| e.name == want)?;
        }
        Some(cur)
    }

    /// Reads a whole file (at most `max` bytes).
    pub fn read_file(&self, src: &mut dyn SectorSource, e: &Entry, max: usize) -> Result<Vec<u8>, String> {
        let len = (e.size as usize).min(max);
        let mut buf = vec![0u8; len.div_ceil(SECTOR) * SECTOR];
        if !buf.is_empty() {
            src.read(e.lba, &mut buf)?;
        }
        buf.truncate(len);
        Ok(buf)
    }

    /// Start of layer 1 on a dual-layer DVD image: layer 0's volume descriptor gives the layer
    /// size, and layer 1 starts with its own descriptors 16 sectors in (PCSX2 looks for the
    /// same).
    pub fn find_layer1(&self, src: &mut dyn SectorSource) -> Option<u64> {
        let l1 = self.volume_sectors;
        if l1 < 16 || l1 + 17 > src.sectors() {
            return None;
        }
        let mut b = [0u8; SECTOR];
        src.read(l1 + 16, &mut b).ok()?;
        (&b[1..6] == b"CD001").then_some(l1)
    }
}
