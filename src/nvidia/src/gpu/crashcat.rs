//! GSP / LIBOS CrashCat Firmware Crash Report Decoder (`NV_CRASHCAT_PACKET`).
//!
//! Decodes binary GSP-RM / PMU RISC-V CrashCat report packets (`NV_CRASHCAT_CAUSE_TYPE`,
//! faulting `PC`, `partition`, `task`, and trap cause) into structured diagnostics for `dmesg`.

use nv_rs_abi::NvStatus;

/// CrashCat packet magic signature (`"CCAT"` in little-endian).
pub const CRASHCAT_MAGIC: u32 = 0x5441_4343;

/// `NV_CRASHCAT_CAUSE_TYPE` classifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CrashCatCause {
    Exception = 1,
    Timeout = 2,
    Watchdog = 3,
    Panic = 4,
    Unknown = 0xff,
}

impl CrashCatCause {
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Exception,
            2 => Self::Timeout,
            3 => Self::Watchdog,
            4 => Self::Panic,
            _ => Self::Unknown,
        }
    }
}

/// Decoded CrashCat firmware crash summary (`NVRM: %s watchdog timeout @ pc:0x%llx, partition:%u#%u, task:%u`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrashCatReport {
    pub version: u8,
    pub cause: CrashCatCause,
    pub partition_id: u8,
    pub task_id: u8,
    pub faulting_pc: u64,
    pub trap_cause: u64,
    pub trap_val: u64,
}

/// Parses a 32-byte little-endian CrashCat header packet.
pub fn decode_crashcat_packet(raw: &[u8]) -> Result<CrashCatReport, NvStatus> {
    if raw.len() < 32 {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }
    let magic = crate::le::idx::u32(raw, 0);
    if magic != CRASHCAT_MAGIC {
        return Err(NvStatus(0x25));
    }
    let version = raw[4];
    let cause = CrashCatCause::from_raw(raw[5]);
    let partition_id = raw[6];
    let task_id = raw[7];
    let faulting_pc = crate::le::idx::u64(raw, 8);
    let trap_cause = crate::le::idx::u64(raw, 16);
    let trap_val = crate::le::idx::u64(raw, 24);
    Ok(CrashCatReport {
        version,
        cause,
        partition_id,
        task_id,
        faulting_pc,
        trap_cause,
        trap_val,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_gsp_libos_crashcat_watchdog_packet() {
        let mut pkt = [0u8; 32];
        pkt[0..4].copy_from_slice(&CRASHCAT_MAGIC.to_le_bytes());
        pkt[4] = 1; // v1
        pkt[5] = CrashCatCause::Watchdog as u8;
        pkt[6] = 2; // partition 2
        pkt[7] = 5; // task 5
        pkt[8..16].copy_from_slice(&0x0000_0000_0040_1234u64.to_le_bytes());
        pkt[16..24].copy_from_slice(&0x8000_0000_0000_0007u64.to_le_bytes());
        pkt[24..32].copy_from_slice(&0xdead_beefu64.to_le_bytes());

        let rep = decode_crashcat_packet(&pkt).unwrap();
        assert_eq!(rep.cause, CrashCatCause::Watchdog);
        assert_eq!(rep.partition_id, 2);
        assert_eq!(rep.task_id, 5);
        assert_eq!(rep.faulting_pc, 0x40_1234);
        assert_eq!(decode_crashcat_packet(&[0u8; 32]), Err(NvStatus(0x25)));
    }
}
