//! Disc images: sector sources, image layout detection, ISO 9660 lookup and the disc type the
//! drive reports.
//!
//! A disc is read as 2048-byte user-data sectors addressed by LBA (`SectorSource`). Native
//! builds read a file (`FileSource`); the browser build imports `env.disc_read(lba, count, ptr)`
//! (`HostSource`), which the worker implements with `FileReaderSync` on slices of the user's
//! `File`, so the image never has to fit into wasm memory.
//!
//! Supported layouts (`probe_layout`): plain 2048-byte ISO images (CD or DVD size) and raw
//! 2352-byte CD images (`.bin`, user data at offset 16 for mode 1 or 24 for mode 2 form 1).
//! CHD, CSO/ZSO, cue sheets and compressed images are rejected with a message.

pub mod iso;
pub mod mkiso;

pub const SECTOR: usize = 2048;
/// Largest CD image we treat as a CD (80 min = 360 000 sectors, plus some overburn).
pub const CD_MAX_SECTORS: u64 = 405_000;
/// Single-layer DVD-5 capacity in 2048-byte sectors.
pub const DVD_SL_SECTORS: u64 = 2_295_104;
/// Bytes of the image start `probe_layout` wants to see.
pub const PROBE_BYTES: usize = 64 * 1024;

/// Disc type codes as the drive reports them in register 0x0F (PCSX2 `CDVD_TYPE_*`).
pub const TYPE_NODISC: u8 = 0x00;
pub const TYPE_DETECT: u8 = 0x01;
pub const TYPE_PSCD: u8 = 0x10;
pub const TYPE_PS2CD: u8 = 0x12;
pub const TYPE_PS2DVD: u8 = 0x14;
pub const TYPE_CDDA: u8 = 0xFD;
pub const TYPE_DVDV: u8 = 0xFE;
pub const TYPE_ILLEGAL: u8 = 0xFF;

/// 2048-byte sectors of user data addressed by LBA.
pub trait SectorSource: Send {
    /// Number of user-data sectors in the image.
    fn sectors(&self) -> u64;
    /// Fill `buf` (a multiple of 2048 bytes) with the sectors starting at `lba`.
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), String>;
}

/// How user data sits in the image file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Bytes per image block: 2048 (ISO) or 2352 (raw CD).
    pub block: u32,
    /// Offset of the 2048 user-data bytes inside a block (0, 16 or 24).
    pub data_off: u32,
    /// Raw image without any data track (audio CD).
    pub audio: bool,
}

impl Layout {
    pub const ISO: Layout = Layout { block: 2048, data_off: 0, audio: false };
    /// Packed form passed across the wasm boundary: block | data_off << 16 | audio << 31.
    pub fn pack(self) -> u32 {
        self.block | self.data_off << 16 | (self.audio as u32) << 31
    }
    pub fn unpack(v: u32) -> Layout {
        Layout { block: v & 0xFFFF, data_off: (v >> 16) & 0x7FFF, audio: v >> 31 != 0 }
    }
    pub fn is_raw(self) -> bool {
        self.block == 2352
    }
}

const SYNC: [u8; 12] = [0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0];

fn has_cd001(head: &[u8], off: usize) -> bool {
    head.get(off + 1..off + 6) == Some(b"CD001")
}

/// Detects the image layout from its first bytes (`PROBE_BYTES`, or the whole file if
/// smaller) and its size. Unsupported formats return a message for the user.
pub fn probe_layout(head: &[u8], file_size: u64) -> Result<Layout, String> {
    let starts = |m: &[u8]| head.len() >= m.len() && &head[..m.len()] == m;
    if starts(b"MComprHD") {
        return Err("CHD-Abbilder werden nicht unterstützt (bitte als .iso entpacken, z. B. mit chdman extractdvd/extractcd)".into());
    }
    if starts(b"CISO") || starts(b"ZISO") {
        return Err("CSO/ZSO-Abbilder werden nicht unterstützt (bitte in .iso umwandeln)".into());
    }
    if starts(&[0x1F, 0x8B]) || starts(b"PK\x03\x04") || starts(b"7z\xBC\xAF") || starts(b"Rar!") || starts(b"\xFD7zXZ") {
        return Err("Komprimierte Archive werden nicht unterstützt (bitte zuerst entpacken)".into());
    }
    if starts(b"ECM\0") {
        return Err("ECM-Abbilder werden nicht unterstützt (bitte mit unecm entpacken)".into());
    }
    let text = head.iter().take(4096).all(|&b| b == b'\t' || b == b'\r' || b == b'\n' || (0x20..0x7F).contains(&b));
    if text && !head.is_empty() {
        let s = String::from_utf8_lossy(&head[..head.len().min(4096)]).to_ascii_uppercase();
        if s.contains("FILE") && s.contains("TRACK") {
            return Err("Cue-Sheets werden nicht unterstützt: bitte die .bin-Datei direkt laden (nur Abbilder mit einer Datei)".into());
        }
        return Err("Textdatei, kein Disc-Abbild".into());
    }
    if file_size < 17 * 2048 {
        return Err(format!("Datei zu klein für ein Disc-Abbild ({file_size} Bytes)"));
    }
    if head.len() >= 12 && head[..12] == SYNC {
        // Raw CD: sector 0 has a sync pattern; mode byte at 15.
        if file_size % 2352 != 0 {
            return Err(format!("Rohes CD-Abbild mit ungerader Größe ({file_size} Bytes, kein Vielfaches von 2352)"));
        }
        let data_off = match head[15] {
            1 => 16,
            2 => 24,
            m => return Err(format!("Rohes CD-Abbild mit unbekanntem Sektormodus {m}")),
        };
        return Ok(Layout { block: 2352, data_off, audio: false });
    }
    if has_cd001(head, 16 * 2048) {
        return Ok(Layout::ISO);
    }
    // ISO 9660 descriptor at sector 16 of a raw image without sync at sector 0 (should not
    // happen, but cheap to check), then UDF-only DVD images.
    for off in [16usize, 24] {
        if has_cd001(head, 16 * 2352 + off) && file_size % 2352 == 0 {
            return Ok(Layout { block: 2352, data_off: off as u32, audio: false });
        }
    }
    if (16..20).any(|s| head.get(s * 2048 + 1..s * 2048 + 6).is_some_and(|m| m == b"BEA01" || m == b"NSR02" || m == b"NSR03")) {
        return Ok(Layout::ISO);
    }
    if file_size % 2352 == 0 && file_size / 2352 <= CD_MAX_SECTORS {
        // No data track anywhere in the head: treat as an audio CD (single-file .bin).
        return Ok(Layout { block: 2352, data_off: 0, audio: true });
    }
    Err("Unbekanntes Abbild-Format: weder ISO 9660 (2048 Bytes/Sektor) noch rohes CD-Abbild (2352 Bytes/Sektor)".into())
}

/// Number of user-data sectors in an image of `file_size` bytes.
pub fn sector_count(layout: Layout, file_size: u64) -> u64 {
    file_size / layout.block as u64
}

/// Raw / ISO image file (native builds).
#[cfg(not(target_arch = "wasm32"))]
pub struct FileSource {
    file: std::fs::File,
    layout: Layout,
    sectors: u64,
    raw: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileSource {
    /// Opens an image and detects its layout.
    pub fn open(path: &std::path::Path) -> Result<(FileSource, Layout), String> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut head = vec![0u8; PROBE_BYTES.min(size as usize)];
        file.read_exact(&mut head).map_err(|e| e.to_string())?;
        let layout = probe_layout(&head, size)?;
        Ok((FileSource { file, layout, sectors: sector_count(layout, size), raw: Vec::new() }, layout))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SectorSource for FileSource {
    fn sectors(&self) -> u64 {
        self.sectors
    }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), String> {
        use std::io::{Read, Seek, SeekFrom};
        let n = (buf.len() / SECTOR) as u64;
        if lba + n > self.sectors {
            return Err(format!("LBA {lba}+{n} hinter dem Ende ({})", self.sectors));
        }
        let bs = self.layout.block as usize;
        self.file.seek(SeekFrom::Start(lba * bs as u64)).map_err(|e| e.to_string())?;
        if bs == SECTOR {
            return self.file.read_exact(buf).map_err(|e| e.to_string());
        }
        self.raw.resize(n as usize * bs, 0);
        self.file.read_exact(&mut self.raw).map_err(|e| e.to_string())?;
        extract(self.layout, &self.raw, buf);
        Ok(())
    }
}

/// In-memory image of 2048-byte sectors (tests; small generated images).
pub struct MemSource(pub Vec<u8>);

impl SectorSource for MemSource {
    fn sectors(&self) -> u64 {
        (self.0.len() / SECTOR) as u64
    }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), String> {
        let a = lba as usize * SECTOR;
        let s = self.0.get(a..a + buf.len()).ok_or_else(|| format!("LBA {lba} hinter dem Ende"))?;
        buf.copy_from_slice(s);
        Ok(())
    }
}

/// Copies the user data of `buf.len() / 2048` raw blocks of `layout` from `raw`.
fn extract(layout: Layout, raw: &[u8], buf: &mut [u8]) {
    let bs = layout.block as usize;
    let off = if layout.audio { 0 } else { layout.data_off as usize };
    for (i, out) in buf.chunks_mut(SECTOR).enumerate() {
        out.copy_from_slice(&raw[i * bs + off..i * bs + off + SECTOR]);
    }
}

/// Image provided by the JavaScript host (`env.disc_read`, see web/worker.js). The image is
/// not copied into wasm memory: the host reads the requested blocks from the `File`.
#[cfg(target_arch = "wasm32")]
pub struct HostSource {
    pub sectors: u64,
    pub layout: Layout,
    raw: Vec<u8>,
}

#[cfg(target_arch = "wasm32")]
impl HostSource {
    pub fn new(sectors: u64, layout: Layout) -> HostSource {
        HostSource { sectors, layout, raw: Vec::new() }
    }
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Reads `count` raw blocks of the image (block size from `ps2_disc_probe`, 2048 for
    /// ISO images) starting at block `lba` into `ptr`; returns the number of blocks read,
    /// or a negative value on error.
    fn disc_read(lba: u32, count: u32, ptr: *mut u8) -> i32;
}

#[cfg(target_arch = "wasm32")]
impl SectorSource for HostSource {
    fn sectors(&self) -> u64 {
        self.sectors
    }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), String> {
        let n = (buf.len() / SECTOR) as u32;
        if lba + n as u64 > self.sectors {
            return Err(format!("LBA {lba}+{n} hinter dem Ende ({})", self.sectors));
        }
        let r = if self.layout.block as usize == SECTOR {
            unsafe { disc_read(lba as u32, n, buf.as_mut_ptr()) }
        } else {
            self.raw.resize(n as usize * self.layout.block as usize, 0);
            let r = unsafe { disc_read(lba as u32, n, self.raw.as_mut_ptr()) };
            if r == n as i32 {
                extract(self.layout, &self.raw, buf);
            }
            r
        };
        if r == n as i32 {
            Ok(())
        } else {
            Err(format!("Lesefehler bei LBA {lba} ({n} Sektoren): {r}"))
        }
    }
}

/// What kind of disc the drive sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscInfo {
    /// Register 0x0F value (`TYPE_*`).
    pub type_code: u8,
    /// Media is a DVD (reads with ReadDvd, 2064-byte sectors).
    pub dvd: bool,
    /// User-data sectors.
    pub sectors: u64,
    /// First LBA of layer 1 on a dual-layer DVD.
    pub layer1_start: Option<u64>,
    /// Boot file from SYSTEM.CNF (`BOOT2` for PS2, `BOOT` for PS1), e.g. `cdrom0:\SLUS_200.02;1`.
    pub boot: Option<String>,
    /// Serial derived from the boot file name the way PCSX2 does (`SLUS-20002`).
    pub serial: Option<String>,
    /// Volume identifier from the primary volume descriptor.
    pub volume_id: String,
}

impl DiscInfo {
    pub fn type_name(&self) -> &'static str {
        type_name(self.type_code)
    }
}

pub fn type_name(t: u8) -> &'static str {
    match t {
        TYPE_NODISC => "keine Disc",
        TYPE_DETECT => "wird erkannt",
        TYPE_PSCD => "PS1-CD",
        0x11 => "PS1-CD mit Audio",
        TYPE_PS2CD => "PS2-CD",
        0x13 => "PS2-CD mit Audio",
        TYPE_PS2DVD => "PS2-DVD",
        TYPE_CDDA => "Audio-CD",
        TYPE_DVDV => "DVD-Video",
        _ => "unbekannt",
    }
}

/// Serial as PCSX2 derives it from the boot file name: `cdrom0:\SLUS_200.02;1` -> `SLUS-20002`.
pub fn serial_from_boot(boot: &str) -> Option<String> {
    let name = boot.rsplit(['\\', '/', ':']).next()?;
    let name = name.split(';').next()?.trim();
    // Expect 4 letters, '_' or '-', then digits with one '.'.
    let b = name.as_bytes();
    if b.len() < 10 || !b[..4].iter().all(|c| c.is_ascii_alphabetic()) || !(b[4] == b'_' || b[4] == b'-') {
        return None;
    }
    let digits: String = name[5..].chars().filter(|c| *c != '.').collect();
    if digits.len() != 5 || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(format!("{}-{}", name[..4].to_ascii_uppercase(), digits))
}

/// Value of `key` (`BOOT2`, `BOOT`, `VMODE`, ...) in a SYSTEM.CNF text.
pub fn cnf_value(cnf: &str, key: &str) -> Option<String> {
    for line in cnf.lines() {
        let mut it = line.splitn(2, '=');
        let k = it.next()?.trim();
        if k.eq_ignore_ascii_case(key) {
            return it.next().map(|v| v.trim().to_string());
        }
    }
    None
}

/// Determines the disc type, boot file and layer layout (see the module docs).
pub fn analyze(src: &mut dyn SectorSource, layout: Layout) -> DiscInfo {
    let sectors = src.sectors();
    let mut info = DiscInfo {
        type_code: TYPE_ILLEGAL,
        dvd: false,
        sectors,
        layer1_start: None,
        boot: None,
        serial: None,
        volume_id: String::new(),
    };
    if layout.audio {
        info.type_code = TYPE_CDDA;
        return info;
    }
    let fs = iso::Iso::open(src);
    let udf = (16..24).any(|s| {
        let mut b = [0u8; SECTOR];
        src.read(s, &mut b).is_ok() && (&b[1..6] == b"BEA01" || &b[1..6] == b"NSR02" || &b[1..6] == b"NSR03")
    });
    // Raw 2352 images are CDs. A 2048 image is a DVD if it carries a UDF volume recognition
    // sequence (DVD-ROM mastering) or does not fit on a CD.
    info.dvd = !layout.is_raw() && (udf || sectors > CD_MAX_SECTORS);
    let Some(fs) = fs else {
        info.type_code = TYPE_ILLEGAL;
        return info;
    };
    info.volume_id = fs.volume_id.clone();
    if info.dvd {
        info.layer1_start = fs.find_layer1(src);
    }
    let cnf = fs.lookup(src, "SYSTEM.CNF").and_then(|e| fs.read_file(src, &e, 64 * 1024).ok());
    let cnf = cnf.map(|b| String::from_utf8_lossy(&b).into_owned());
    if let Some(cnf) = &cnf {
        if let Some(b) = cnf_value(cnf, "BOOT2") {
            info.type_code = if info.dvd { TYPE_PS2DVD } else { TYPE_PS2CD };
            info.serial = serial_from_boot(&b);
            info.boot = Some(b);
            return info;
        }
        if let Some(b) = cnf_value(cnf, "BOOT") {
            info.type_code = TYPE_PSCD;
            info.serial = serial_from_boot(&b);
            info.boot = Some(b);
            return info;
        }
    }
    if info.dvd && fs.lookup(src, "VIDEO_TS").is_some() {
        info.type_code = TYPE_DVDV;
        return info;
    }
    info.type_code = TYPE_ILLEGAL;
    info
}

/// An inserted disc: the sector source plus what `analyze` found.
pub struct Disc {
    pub src: Box<dyn SectorSource>,
    pub layout: Layout,
    pub info: DiscInfo,
    /// File name shown in the UI.
    pub name: String,
}

impl Disc {
    pub fn new(mut src: Box<dyn SectorSource>, layout: Layout, name: &str) -> Disc {
        let info = analyze(src.as_mut(), layout);
        Disc { src, layout, info, name: name.to_string() }
    }

    /// Opens an image file (native).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &std::path::Path) -> Result<Disc, String> {
        let (src, layout) = FileSource::open(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Disc::new(Box::new(src), layout, &name))
    }

    /// Human-readable summary (UI status line, logs).
    pub fn describe(&self) -> String {
        let i = &self.info;
        let mut s = format!("{} ({}, {} Sektoren", self.name, i.type_name(), i.sectors);
        if self.layout.is_raw() {
            s += ", Roh-CD 2352";
        }
        if let Some(l) = i.layer1_start {
            s += &format!(", zweischichtig ab LBA {l}");
        }
        s += ")";
        if let Some(b) = &i.boot {
            s += &format!(" Start: {b}");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serials() {
        assert_eq!(serial_from_boot("cdrom0:\\SLUS_200.02;1").as_deref(), Some("SLUS-20002"));
        assert_eq!(serial_from_boot("cdrom:\\SCES_123.45;1").as_deref(), Some("SCES-12345"));
        assert_eq!(serial_from_boot("cdrom0:\\MAIN.ELF;1"), None);
        assert_eq!(cnf_value("BOOT2 = cdrom0:\\X.ELF;1\r\nVER = 1.00\r\n", "boot2").as_deref(), Some("cdrom0:\\X.ELF;1"));
        assert_eq!(cnf_value("BOOT2 = a\n", "BOOT"), None);
    }

    #[test]
    fn layouts() {
        let mut iso = vec![0u8; 20 * 2048];
        iso[16 * 2048 + 1..16 * 2048 + 6].copy_from_slice(b"CD001");
        assert_eq!(probe_layout(&iso, 20 * 2048), Ok(Layout::ISO));
        let mut raw = vec![0u8; 20 * 2352];
        raw[..12].copy_from_slice(&SYNC);
        raw[15] = 2;
        assert_eq!(probe_layout(&raw, 20 * 2352), Ok(Layout { block: 2352, data_off: 24, audio: false }));
        assert!(probe_layout(b"MComprHD\0\0\0\0", 1 << 20).unwrap_err().contains("CHD"));
        assert!(probe_layout(b"CISO\0\0\0\0", 1 << 20).unwrap_err().contains("CSO"));
        assert!(probe_layout(b"FILE \"game.bin\" BINARY\r\n  TRACK 01 MODE2/2352\r\n", 60).unwrap_err().contains("Cue"));
        assert!(probe_layout(&vec![0x55u8; 40000], 40000 * 3).is_err());
        let l = Layout { block: 2352, data_off: 24, audio: false };
        assert_eq!(Layout::unpack(l.pack()), l);
        let a = Layout { block: 2352, data_off: 0, audio: true };
        assert_eq!(Layout::unpack(a.pack()), a);
    }

    #[test]
    fn analyze_generated_images() {
        use mkiso::{build, Options};
        let cnf = b"BOOT2 = cdrom0:\\SLPS_999.99;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n".to_vec();
        let files = vec![("SYSTEM.CNF".to_string(), cnf.clone()), ("SLPS_999.99".to_string(), vec![1u8; 5000])];
        let img = build(&files, &Options::default()).unwrap();
        let mut src = MemSource(img.data.clone());
        let info = analyze(&mut src, Layout::ISO);
        assert_eq!(info.type_code, TYPE_PS2CD);
        assert!(!info.dvd);
        assert_eq!(info.boot.as_deref(), Some("cdrom0:\\SLPS_999.99;1"));
        assert_eq!(info.serial.as_deref(), Some("SLPS-99999"));
        // UDF recognition sequence: DVD.
        let img = build(&files, &Options { udf_vrs: true, ..Options::default() }).unwrap();
        let info = analyze(&mut MemSource(img.data), Layout::ISO);
        assert_eq!(info.type_code, TYPE_PS2DVD);
        assert!(info.dvd);
        // PS1 disc.
        let files1 = vec![("SYSTEM.CNF".to_string(), b"BOOT = cdrom:\\SLES_000.01;1\r\n".to_vec())];
        let img = build(&files1, &Options::default()).unwrap();
        assert_eq!(analyze(&mut MemSource(img.data), Layout::ISO).type_code, TYPE_PSCD);
        // Plain data disc.
        let img = build(&[("README.TXT".to_string(), b"hi".to_vec())], &Options::default()).unwrap();
        assert_eq!(analyze(&mut MemSource(img.data), Layout::ISO).type_code, TYPE_ILLEGAL);
    }
}
