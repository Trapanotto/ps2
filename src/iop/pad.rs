//! DualShock / DualShock 2 controller protocol (the byte stream after the 0x01 device byte).
//!
//! Poll (0x42) reply: `FF id 5A` + buttons (2 bytes, active low) + optionally the four stick
//! bytes (rx ry lx ly) + 12 pressure bytes. `id` = 0x41 digital, 0x73 analog, 0x79 analog
//! with pressure, 0xF3 while in config mode. Pressure values are derived from the digital
//! state (0 or 255).

/// Bit positions of the DualShock button word (active high in `Bus::pad_buttons`).
pub const BTN_SELECT: u16 = 1 << 0;
pub const BTN_L3: u16 = 1 << 1;
pub const BTN_R3: u16 = 1 << 2;
pub const BTN_START: u16 = 1 << 3;
pub const BTN_UP: u16 = 1 << 4;
pub const BTN_RIGHT: u16 = 1 << 5;
pub const BTN_DOWN: u16 = 1 << 6;
pub const BTN_LEFT: u16 = 1 << 7;
pub const BTN_L2: u16 = 1 << 8;
pub const BTN_R2: u16 = 1 << 9;
pub const BTN_L1: u16 = 1 << 10;
pub const BTN_R1: u16 = 1 << 11;
pub const BTN_TRIANGLE: u16 = 1 << 12;
pub const BTN_CIRCLE: u16 = 1 << 13;
pub const BTN_CROSS: u16 = 1 << 14;
pub const BTN_SQUARE: u16 = 1 << 15;

/// Order of the 12 pressure bytes of the 0x79 reply.
const PRESSURE_ORDER: [u16; 12] = [
    BTN_RIGHT, BTN_LEFT, BTN_UP, BTN_DOWN, BTN_TRIANGLE, BTN_CIRCLE, BTN_CROSS, BTN_SQUARE, BTN_L1, BTN_R1,
    BTN_L2, BTN_R2,
];

#[derive(Clone)]
pub struct Pad {
    pub connected: bool,
    /// Config (escape) mode, entered with 0x43.
    pub config: bool,
    /// Analog mode (red LED); digital otherwise.
    pub analog: bool,
    /// Mode is locked (the analog button cannot change it).
    pub locked: bool,
    /// Bit mask of the reply bytes enabled with 0x4F (bit n = byte n after the header).
    pub mask: u32,
    /// Vibration mapping set with 0x4D (byte i of the poll command -> motor).
    pub mapping: [u8; 6],
    /// Motor state decoded from the last poll: [small (0 / 255), large (0..255)].
    pub rumble: [u8; 2],
    /// Right stick x/y, left stick x/y (0..255, 128 = centre).
    pub rx: u8,
    pub ry: u8,
    pub lx: u8,
    pub ly: u8,
}

impl Pad {
    pub fn new(connected: bool) -> Self {
        Self {
            connected,
            config: false,
            analog: false,
            locked: false,
            mask: 0x03,
            mapping: [0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF],
            rumble: [0, 0],
            rx: 0x80,
            ry: 0x80,
            lx: 0x80,
            ly: 0x80,
        }
    }

    /// Number of reply data bytes after the header in poll replies for the current mode.
    fn poll_bytes(&self) -> usize {
        if !self.analog {
            2
        } else if self.mask & 0x3FFFF == 0x3FFFF {
            18
        } else {
            6
        }
    }

    /// Reply ID byte (high nibble = type, low nibble = reply halfwords).
    pub fn id(&self) -> u8 {
        if self.config {
            0xF3
        } else {
            match self.poll_bytes() {
                2 => 0x41,
                6 => 0x73,
                _ => 0x79,
            }
        }
    }

    /// Process a command packet (`input[0]` = 0x01) and build the reply of the same length.
    /// `buttons` is the active-high button state.
    pub fn transfer(&mut self, input: &[u8], buttons: u16) -> Vec<u8> {
        let len = input.len();
        let cmd = input.get(1).copied().unwrap_or(0);
        let p = input.get(3).copied().unwrap_or(0);
        let id = self.id();
        let b = !buttons;
        let (data, filler): (Vec<u8>, u8) = match cmd {
            0x42 => {
                if !self.config {
                    self.update_rumble(input);
                }
                let mut d = vec![b as u8, (b >> 8) as u8];
                if self.analog && !self.config {
                    d.extend_from_slice(&[self.rx, self.ry, self.lx, self.ly]);
                    if self.poll_bytes() == 18 {
                        for m in PRESSURE_ORDER {
                            d.push(if buttons & m != 0 { 0xFF } else { 0x00 });
                        }
                    }
                }
                (d, 0xFF)
            }
            0x43 => {
                let d = if self.config { vec![0; 6] } else { vec![b as u8, (b >> 8) as u8] };
                self.config = p == 1;
                (d, 0)
            }
            0x44 => {
                if self.config {
                    self.analog = p == 1;
                    self.locked = input.get(4).copied().unwrap_or(0) == 3;
                    if !self.analog {
                        self.mask = 0x03;
                    }
                }
                (vec![0; 6], 0)
            }
            0x45 => (vec![0x03, 0x02, self.analog as u8, 0x02, 0x01, 0x00], 0),
            0x46 => {
                if p == 0 {
                    (vec![0x00, 0x00, 0x01, 0x02, 0x00, 0x0A], 0)
                } else {
                    (vec![0x00, 0x00, 0x01, 0x01, 0x01, 0x14], 0)
                }
            }
            0x47 => (vec![0x00, 0x00, 0x02, 0x00, 0x01, 0x00], 0),
            0x4C => (vec![0x00, 0x00, 0x00, if p == 0 { 0x04 } else { 0x07 }, 0x00, 0x00], 0),
            0x4D => {
                let old = self.mapping.to_vec();
                for i in 0..6 {
                    if let Some(v) = input.get(3 + i) {
                        self.mapping[i] = *v;
                    }
                }
                (old, 0xFF)
            }
            0x4F => {
                let m = |i: usize| input.get(3 + i).copied().unwrap_or(0) as u32;
                self.mask = m(0) | m(1) << 8 | (m(2) & 0x03) << 16 | 0x03;
                (vec![0x00, 0x00, 0x00, 0x00, 0x5A, 0x00], 0)
            }
            // Query the reply bytes that can be enabled with 0x4F: none in digital mode,
            // 18 bits (buttons, sticks, pressure) in analog mode.
            0x41 => {
                if self.analog {
                    (vec![0xFF, 0xFF, 0x03, 0x00, 0x00, 0x5A], 0)
                } else {
                    (vec![0; 6], 0)
                }
            }
            // Set pressure VREF parameter (analog mode only).
            0x40 if self.analog => (vec![0x00, 0x00, 0x02, 0x00, 0x00, 0x5A], 0),
            _ => (vec![0; 6], 0), // 0x40 in digital mode, unknown
        };
        let mut out = vec![filler; len];
        let hdr = [0xFF, id, 0x5A];
        for (i, v) in hdr.iter().chain(data.iter()).enumerate() {
            if i < len {
                out[i] = *v;
            }
        }
        out
    }

    /// Decode the motor bytes of a poll command through the 0x4D mapping.
    fn update_rumble(&mut self, input: &[u8]) {
        let mut small = None;
        let mut large = None;
        for (i, m) in self.mapping.iter().enumerate() {
            let v = input.get(3 + i).copied().unwrap_or(0);
            match *m {
                0x00 => small = Some(if v & 1 != 0 { 0xFF } else { 0 }),
                0x01 => large = Some(v),
                _ => {}
            }
        }
        self.rumble = [small.unwrap_or(0), large.unwrap_or(0)];
    }
}
