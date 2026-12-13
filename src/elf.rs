//! ELF32 little-endian MIPS loader.

use crate::bus::Bus;

const PT_LOAD: u32 = 1;
const EM_MIPS: u16 = 8;

fn u16_at(d: &[u8], o: usize) -> Result<u16, String> {
    d.get(o..o + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| format!("ELF truncated reading u16 at 0x{o:x}"))
}

fn u32_at(d: &[u8], o: usize) -> Result<u32, String> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| format!("ELF truncated reading u32 at 0x{o:x}"))
}

/// Copy all PT_LOAD segments into RAM and return the entry point.
pub fn load(data: &[u8], bus: &mut Bus) -> Result<u32, String> {
    if data.len() < 0x34 {
        return Err(format!("not an ELF file: only {} bytes", data.len()));
    }
    if &data[0..4] != b"\x7fELF" {
        return Err("not an ELF file: bad magic".into());
    }
    if data[4] != 1 {
        return Err("unsupported ELF class (expected ELF32)".into());
    }
    if data[5] != 1 {
        return Err("unsupported ELF endianness (expected little endian)".into());
    }
    let e_type = u16_at(data, 0x10)?;
    if e_type != 2 {
        return Err(format!("unsupported ELF type {e_type} (expected ET_EXEC)"));
    }
    let machine = u16_at(data, 0x12)?;
    if machine != EM_MIPS {
        return Err(format!("unsupported ELF machine {machine} (expected MIPS)"));
    }
    let entry = u32_at(data, 0x18)?;
    let phoff = u32_at(data, 0x1C)? as usize;
    let phentsize = u16_at(data, 0x2A)? as usize;
    let phnum = u16_at(data, 0x2C)? as usize;
    if phnum == 0 {
        return Err("ELF has no program headers".into());
    }
    if phentsize < 0x20 {
        return Err(format!("bad ELF program header size {phentsize}"));
    }

    let mut loaded = 0usize;
    for i in 0..phnum {
        let ph = phoff
            .checked_add(i * phentsize)
            .ok_or("ELF program header offset overflow")?;
        if ph + 0x20 > data.len() {
            return Err(format!("ELF program header {i} is outside the file"));
        }
        if u32_at(data, ph)? != PT_LOAD {
            continue;
        }
        let offset = u32_at(data, ph + 4)? as usize;
        let vaddr = u32_at(data, ph + 8)?;
        let filesz = u32_at(data, ph + 16)? as usize;
        let memsz = u32_at(data, ph + 20)? as usize;
        if memsz == 0 && filesz == 0 {
            continue;
        }
        if filesz > memsz {
            return Err(format!("segment {i}: p_filesz 0x{filesz:x} > p_memsz 0x{memsz:x}"));
        }
        let end_in_file = offset
            .checked_add(filesz)
            .ok_or_else(|| format!("segment {i}: file range overflow"))?;
        if end_in_file > data.len() {
            return Err(format!(
                "segment {i}: file range 0x{offset:x}..0x{end_in_file:x} beyond end of file (0x{:x})",
                data.len()
            ));
        }
        let dest = (vaddr & 0x1FFF_FFFF) as usize;
        let dest_end = dest
            .checked_add(memsz)
            .ok_or_else(|| format!("segment {i}: destination overflow"))?;
        if dest_end > bus.ram.len() {
            return Err(format!(
                "segment {i}: vaddr 0x{vaddr:08x} size 0x{memsz:x} does not fit in RAM"
            ));
        }
        bus.ram[dest..dest + filesz].copy_from_slice(&data[offset..end_in_file]);
        bus.ram[dest + filesz..dest_end].fill(0);
        loaded += 1;
    }
    if loaded == 0 {
        return Err("ELF has no loadable (PT_LOAD) segments".into());
    }
    if (entry & 0x1FFF_FFFF) as usize >= bus.ram.len() {
        return Err(format!("ELF entry point 0x{entry:08x} is outside RAM"));
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal ELF with one PT_LOAD segment.
    pub fn build(entry: u32, vaddr: u32, payload: &[u8], memsz: u32) -> Vec<u8> {
        let mut v = vec![0u8; 0x54];
        v[0..4].copy_from_slice(b"\x7fELF");
        v[4] = 1;
        v[5] = 1;
        v[6] = 1;
        v[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        v[0x12..0x14].copy_from_slice(&8u16.to_le_bytes());
        v[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        v[0x18..0x1C].copy_from_slice(&entry.to_le_bytes());
        v[0x1C..0x20].copy_from_slice(&0x34u32.to_le_bytes());
        v[0x28..0x2A].copy_from_slice(&0x34u16.to_le_bytes());
        v[0x2A..0x2C].copy_from_slice(&0x20u16.to_le_bytes());
        v[0x2C..0x2E].copy_from_slice(&1u16.to_le_bytes());
        let ph = 0x34;
        v[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        v[ph + 4..ph + 8].copy_from_slice(&0x54u32.to_le_bytes());
        v[ph + 8..ph + 12].copy_from_slice(&vaddr.to_le_bytes());
        v[ph + 12..ph + 16].copy_from_slice(&vaddr.to_le_bytes());
        v[ph + 16..ph + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        v[ph + 20..ph + 24].copy_from_slice(&memsz.to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn loads_segment_and_zero_fills() {
        let mut bus = Bus::new();
        bus.ram[0x100008..0x100010].fill(0xAA);
        let elf = build(0x0010_0000, 0x0010_0000, &[1, 2, 3, 4], 8);
        assert_eq!(load(&elf, &mut bus), Ok(0x0010_0000));
        assert_eq!(&bus.ram[0x100000..0x100008], &[1, 2, 3, 4, 0, 0, 0, 0]);
        assert_eq!(bus.ram[0x100008], 0xAA);
    }

    #[test]
    fn kseg_vaddr_is_masked() {
        let mut bus = Bus::new();
        let elf = build(0x8010_0000, 0x8010_0000, &[9, 9], 2);
        assert_eq!(load(&elf, &mut bus), Ok(0x8010_0000));
        assert_eq!(bus.ram[0x100000], 9);
    }

    #[test]
    fn rejects_bad_input() {
        let mut bus = Bus::new();
        assert!(load(&[0; 10], &mut bus).is_err());
        let mut e = build(0x100000, 0x100000, &[1], 1);
        e[0] = 0;
        assert!(load(&e, &mut bus).unwrap_err().contains("magic"));
        let mut e = build(0x100000, 0x100000, &[1], 1);
        e[4] = 2;
        assert!(load(&e, &mut bus).unwrap_err().contains("ELF32"));
        let mut e = build(0x100000, 0x100000, &[1], 1);
        e[0x12] = 3;
        assert!(load(&e, &mut bus).unwrap_err().contains("MIPS"));
        // Segment beyond RAM.
        let e = build(0x100000, 0x0200_0000, &[1], 1);
        assert!(load(&e, &mut bus).unwrap_err().contains("RAM"));
        // Truncated file.
        let mut e = build(0x100000, 0x100000, &[1, 2, 3, 4], 4);
        e.truncate(0x56);
        assert!(load(&e, &mut bus).unwrap_err().contains("beyond end"));
    }
}
