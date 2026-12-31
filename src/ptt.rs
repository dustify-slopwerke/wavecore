//! Push-to-talk keying for live transmissions.
//!
//! Four back-ends cover the common station layouts:
//!
//! * [`Ptt::Serial`] toggles RTS or DTR on a serial port (`/dev/ttyUSB0`,
//!   `/dev/ttyACM0`, or a USB-serial adapter wired to the radio's PTT line).
//! * [`Ptt::Cm108`] drives a GPIO pin on a CM108/CM119 USB sound fob through
//!   its `/dev/hidrawN` output report (PTT is normally GPIO 3).
//! * [`Ptt::Command`] runs a user-supplied shell command for keying, for
//!   stations driven by `rigctl` or another GPIO helper.
//! * [`Ptt::None`] keys nothing (VOX, or a sound-card interface with internal
//!   PTT).
//!
//! The serial back-end keeps the line in raw mode with `CLOCAL` set and
//! `HUPCL` cleared, so the port does not drop or reset the modem lines when
//! the process exits.  It unkeys on drop.

#[cfg(unix)]
use std::path::PathBuf;
use std::process::Command;

use anyhow::{Context, Result, bail};

/// Which modem-control line carries PTT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PttLine {
    Rts,
    Dtr,
}

impl PttLine {
    pub fn parse(text: &str) -> Result<Self> {
        match text.to_ascii_lowercase().as_str() {
            "rts" => Ok(Self::Rts),
            "dtr" => Ok(Self::Dtr),
            other => bail!("unknown PTT line {other:?} (expected rts or dtr)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rts => "rts",
            Self::Dtr => "dtr",
        }
    }
}

/// A keyable PTT output.
pub enum Ptt {
    None,
    #[cfg(unix)]
    Serial(SerialPtt),
    #[cfg(unix)]
    Cm108(Cm108Ptt),
    Command(CommandPtt),
}

impl Ptt {
    pub fn key(&mut self) -> Result<()> {
        match self {
            Ptt::None => Ok(()),
            #[cfg(unix)]
            Ptt::Serial(p) => p.key(),
            #[cfg(unix)]
            Ptt::Cm108(p) => p.key(),
            Ptt::Command(p) => p.key(),
        }
    }

    pub fn unkey(&mut self) -> Result<()> {
        match self {
            Ptt::None => Ok(()),
            #[cfg(unix)]
            Ptt::Serial(p) => p.unkey(),
            #[cfg(unix)]
            Ptt::Cm108(p) => p.unkey(),
            Ptt::Command(p) => p.unkey(),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Ptt::None => "none (VOX / internal PTT)".to_string(),
            #[cfg(unix)]
            Ptt::Serial(p) => p.describe(),
            #[cfg(unix)]
            Ptt::Cm108(p) => p.describe(),
            Ptt::Command(p) => format!("command: {:?}", p.on),
        }
    }
}

/// Electrical level to drive for a requested keyed/unkeyed state.
#[cfg_attr(not(any(unix, test)), allow(dead_code))]
fn line_high(asserted: bool, active_high: bool) -> bool {
    asserted == active_high
}

/// Whether an observed electrical level means "transmit".
#[cfg_attr(not(any(unix, test)), allow(dead_code))]
fn asserted_from_high(high: bool, active_high: bool) -> bool {
    high == active_high
}

/// PTT through RTS or DTR on a serial port (Linux/Unix).
#[cfg(unix)]
pub struct SerialPtt {
    fd: std::os::fd::RawFd,
    line: PttLine,
    /// True when asserting the line means a high electrical level.
    active_high: bool,
    keyed: bool,
    path: PathBuf,
}

#[cfg(unix)]
impl SerialPtt {
    pub fn open(path: PathBuf, line: PttLine, active_high: bool) -> Result<Self> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let cpath = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("serial port path {:?} contains a NUL", path))?;
        let fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("opening serial port {}", path.display()));
        }

        // Put the port in raw mode.  Crucially, clear HUPCL so closing the
        // process (or the port) does not drop DTR/RTS and reset the radio
        // interface, and set CLOCAL so modem control lines are not driven by
        // carrier detect.
        let mut tio: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut tio) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err).with_context(|| format!("reading termios for {}", path.display()));
        }
        unsafe { libc::cfmakeraw(&mut tio) };
        tio.c_cflag |= libc::CLOCAL | libc::CREAD;
        tio.c_cflag &= !libc::HUPCL;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &tio) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err).with_context(|| format!("configuring {}", path.display()));
        }

        let mut ptt = Self {
            fd,
            line,
            active_high,
            keyed: false,
            path,
        };
        // Start unkeyed and prove the line is controllable now rather than at
        // the first transmission.
        ptt.set_line(false)?;
        Ok(ptt)
    }

    fn bit(&self) -> libc::c_int {
        match self.line {
            PttLine::Rts => libc::TIOCM_RTS,
            PttLine::Dtr => libc::TIOCM_DTR,
        }
    }

    fn set_line(&mut self, asserted: bool) -> Result<()> {
        let high = line_high(asserted, self.active_high);
        let request = if high { libc::TIOCMBIS } else { libc::TIOCMBIC };
        let mut arg = self.bit();
        let rc = unsafe { libc::ioctl(self.fd, request, &mut arg as *mut libc::c_int) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!("setting {} on {}", self.line.as_str(), self.path.display())
            });
        }
        Ok(())
    }

    pub fn key(&mut self) -> Result<()> {
        self.set_line(true)?;
        self.keyed = true;
        Ok(())
    }

    pub fn unkey(&mut self) -> Result<()> {
        self.set_line(false)?;
        self.keyed = false;
        Ok(())
    }

    /// Read back the modem-control bits currently set on the port.
    pub fn read_lines(&self) -> Result<libc::c_int> {
        let mut bits: libc::c_int = 0;
        let rc = unsafe { libc::ioctl(self.fd, libc::TIOCMGET, &mut bits as *mut libc::c_int) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("reading modem lines from {}", self.path.display()));
        }
        Ok(bits)
    }

    /// True when the configured line is asserted at the electrical level that
    /// means "transmit".
    pub fn is_asserted(&self) -> Result<bool> {
        let high = self.read_lines()? & self.bit() != 0;
        Ok(asserted_from_high(high, self.active_high))
    }

    pub fn describe(&self) -> String {
        format!(
            "{} on {} ({})",
            self.line.as_str(),
            self.path.display(),
            if self.active_high {
                "active high"
            } else {
                "active low"
            }
        )
    }
}

#[cfg(unix)]
impl Drop for SerialPtt {
    fn drop(&mut self) {
        if self.keyed {
            let _ = self.set_line(false);
        }
        unsafe { libc::close(self.fd) };
    }
}

/// Bit mask for a 1-based CM108/CM119 GPIO number.
pub fn cm108_mask(gpio: u8) -> Result<u8> {
    if !(1..=8).contains(&gpio) {
        bail!("CM108 GPIO must be 1-8, got {gpio}");
    }
    Ok(1 << (gpio - 1))
}

/// The five-byte HID output report used by CM108/CM119 GPIO.
pub fn cm108_report(state: u8) -> [u8; 5] {
    [0x00, state, 0x00, 0x00, 0x00]
}

/// PTT through a CM108/CM119 USB sound fob's HID GPIO (Linux hidraw).
#[cfg(unix)]
#[derive(Debug)]
pub struct Cm108Ptt {
    file: std::fs::File,
    mask: u8,
    /// True when a high GPIO level means "transmit".
    active_high: bool,
    keyed: bool,
    path: PathBuf,
    gpio: u8,
}

#[cfg(unix)]
impl Cm108Ptt {
    /// Open `/dev/hidrawN` and leave the GPIO in the unkeyed state.
    pub fn open(path: PathBuf, gpio: u8, active_high: bool) -> Result<Self> {
        let mask = cm108_mask(gpio)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("opening CM108 hidraw device {}", path.display()))?;
        let mut ptt = Self {
            file,
            mask,
            active_high,
            keyed: false,
            path,
            gpio,
        };
        ptt.write_state(false)?;
        Ok(ptt)
    }

    fn write_state(&mut self, keyed: bool) -> Result<()> {
        use std::io::Write;
        let high = line_high(keyed, self.active_high);
        let state = if high { self.mask } else { 0 };
        self.file
            .write_all(&cm108_report(state))
            .with_context(|| format!("writing CM108 GPIO report to {}", self.path.display()))?;
        let _ = self.file.flush();
        Ok(())
    }

    pub fn key(&mut self) -> Result<()> {
        self.write_state(true)?;
        self.keyed = true;
        Ok(())
    }

    pub fn unkey(&mut self) -> Result<()> {
        self.write_state(false)?;
        self.keyed = false;
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!(
            "CM108 GPIO{} on {} ({})",
            self.gpio,
            self.path.display(),
            if self.active_high {
                "active high"
            } else {
                "active low"
            }
        )
    }
}

#[cfg(unix)]
impl Drop for Cm108Ptt {
    fn drop(&mut self) {
        if self.keyed {
            let _ = self.write_state(false);
        }
    }
}

/// PTT driven by shell commands.
pub struct CommandPtt {
    on: String,
    off: String,
    keyed: bool,
}

impl CommandPtt {
    pub fn new(on: String, off: String) -> Self {
        Self {
            on,
            off,
            keyed: false,
        }
    }

    fn run(cmd: &str) -> Result<()> {
        #[cfg(windows)]
        let mut command = {
            let mut c = Command::new("cmd");
            c.args(["/C", cmd]);
            c
        };
        #[cfg(not(windows))]
        let mut command = {
            let mut c = Command::new("sh");
            c.args(["-c", cmd]);
            c
        };
        let status = command
            .status()
            .with_context(|| format!("running PTT command {cmd:?}"))?;
        if !status.success() {
            bail!("PTT command {cmd:?} failed with {status}");
        }
        Ok(())
    }

    pub fn key(&mut self) -> Result<()> {
        Self::run(&self.on)?;
        self.keyed = true;
        Ok(())
    }

    pub fn unkey(&mut self) -> Result<()> {
        Self::run(&self.off)?;
        self.keyed = false;
        Ok(())
    }
}

impl Drop for CommandPtt {
    fn drop(&mut self) {
        if self.keyed {
            let _ = Self::run(&self.off);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_parsing() {
        assert_eq!(PttLine::parse("RTS").unwrap(), PttLine::Rts);
        assert_eq!(PttLine::parse("dtr").unwrap(), PttLine::Dtr);
        assert!(PttLine::parse("cts").is_err());
    }

    #[test]
    fn none_ptt_is_a_noop() {
        let mut p = Ptt::None;
        p.key().unwrap();
        p.unkey().unwrap();
        assert!(p.describe().contains("none"));
    }

    #[cfg(unix)]
    #[test]
    fn command_ptt_runs_on_and_off() {
        let path = std::env::temp_dir().join(format!("wavecore-ptt-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let on = format!("printf 'on\\n' >> '{}'", path.display());
        let off = format!("printf 'off\\n' >> '{}'", path.display());
        let mut p = Ptt::Command(CommandPtt::new(on, off));
        p.key().unwrap();
        p.unkey().unwrap();
        let log = std::fs::read_to_string(&path).unwrap();
        assert_eq!(log, "on\noff\n");
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn command_ptt_unkeys_on_drop() {
        let path =
            std::env::temp_dir().join(format!("wavecore-ptt-drop-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let on = format!("printf 'on\n' >> '{}'", path.display());
        let off = format!("printf 'off\n' >> '{}'", path.display());
        {
            let mut p = CommandPtt::new(on, off);
            p.key().unwrap();
        }
        let log = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_file(&path);
        assert_eq!(log, "on\noff\n");
    }

    #[cfg(unix)]
    #[test]
    fn command_ptt_propagates_failure() {
        let mut p = Ptt::Command(CommandPtt::new("exit 3".into(), "true".into()));
        assert!(p.key().is_err());
    }

    #[test]
    fn line_level_logic() {
        // Active high: keyed -> high, unkeyed -> low.
        assert!(line_high(true, true));
        assert!(!line_high(false, true));
        // Active low: keyed -> low, unkeyed -> high.
        assert!(!line_high(true, false));
        assert!(line_high(false, false));

        for active_high in [true, false] {
            for asserted in [true, false] {
                let high = line_high(asserted, active_high);
                assert_eq!(asserted_from_high(high, active_high), asserted);
            }
        }
    }

    #[test]
    fn cm108_gpio_masks_and_report_layout() {
        assert_eq!(cm108_mask(1).unwrap(), 0x01);
        assert_eq!(cm108_mask(3).unwrap(), 0x04);
        assert_eq!(cm108_mask(8).unwrap(), 0x80);
        assert!(cm108_mask(0).is_err());
        assert!(cm108_mask(9).is_err());
        // Report number 0, GPIO byte second, three pad bytes.
        assert_eq!(cm108_report(0), [0, 0, 0, 0, 0]);
        assert_eq!(cm108_report(0x04), [0, 0x04, 0, 0, 0]);
    }

    #[cfg(unix)]
    #[test]
    fn cm108_open_reports_a_missing_device() {
        let path = std::env::temp_dir().join("wavecore-missing-hidraw-device");
        let error = Cm108Ptt::open(path, 3, true).expect_err("missing device");
        assert!(error.to_string().contains("hidraw"));
    }

    /// Opt-in hardware check.  Point `WAVECORE_PTT_TEST_PORT` at a serial
    /// port wired to a radio (or a loopback plug) to exercise the real
    /// TIOCMBIS/TIOCMBIC path.  Linux PTYs do not implement those ioctls, so
    /// this cannot run without a real tty driver.
    #[cfg(unix)]
    #[test]
    fn serial_ptt_field_check() {
        let Ok(port) = std::env::var("WAVECORE_PTT_TEST_PORT")
            .or_else(|_| std::env::var("AX25MODEM_PTT_TEST_PORT"))
        else {
            eprintln!("skipped: set WAVECORE_PTT_TEST_PORT to exercise real serial PTT");
            return;
        };
        let line = std::env::var("WAVECORE_PTT_TEST_LINE")
            .or_else(|_| std::env::var("AX25MODEM_PTT_TEST_LINE"))
            .ok()
            .and_then(|l| PttLine::parse(&l).ok())
            .unwrap_or(PttLine::Rts);
        let mut p = SerialPtt::open(PathBuf::from(&port), line, true).unwrap();
        assert!(!p.is_asserted().unwrap(), "line starts unkeyed");
        p.key().unwrap();
        assert!(p.is_asserted().unwrap(), "line keyed");
        p.unkey().unwrap();
        assert!(!p.is_asserted().unwrap(), "line released");
    }

    #[cfg(unix)]
    #[test]
    fn serial_ptt_rejects_non_tty() {
        let err = SerialPtt::open(PathBuf::from("/dev/null"), PttLine::Rts, true)
            .err()
            .expect("opening /dev/null as a serial port must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("/dev/null"), "{msg}");
    }
}
