//! Offline software model of GSP-RM's side of the page-ring transport, with fault injection
//! (test only).
//!
//! `LegacyGsp` plays the firmware side of `send_rpc*` / `recv_rpc*` / `wait_for_rm_init_done`
//! (0x30-byte element, XOR checksum): it consumes what the driver publishes in the command ring,
//! checks each element's checksum and `seqNum`, and writes scripted replies, numbered with its own
//! element counter, into the status ring behind its own head/tail registers. It keeps a clock that
//! only the driver's `delay_us` advances, can free the command ring at a set time, can repair a
//! status-ring byte on a given refresh (a transient bad read), and can publish status pages late. Real firmware behaviour is NOT
//! modelled; see docs/OFFLINE_TESTING.md.
//!
//! The element is the 580.178.04 one (`GSP_MSG_QUEUE_ELEMENT`, message_queue_priv.h:43-51:
//! checksum +0x20, seqNum +0x24, elemCount +0x28, RPC header +0x30), packed and checked with
//! master's `gsp_rpc` codec. Stock's own checks are in `GspMsgQueueSendCommand` /
//! `GspMsgQueueReceiveStatus` (580.178.04 message_queue_cpu.c:456, :608).
extern crate std;

use super::gsp_rpc::{
    pack_message, RpcHeader, MSG_PAGE_BYTES, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
};
use super::gsp_sequencer::SequencerHost;
use super::gsp_transport::write_ring_pages;
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

pub const NV_ERR_TIMEOUT: NvStatus = NvStatus(0x65);

/// One element the driver published, as the model decoded it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The element's `seqNum` (the queue's counter).
    pub seq_num: u32,
    pub function: u32,
    pub sequence: u32,
    pub payload: Vec<u8>,
    pub pages: u32,
}

fn rd32(b: &[u8], o: usize) -> u32 {
    crate::le::idx::u32(b, o)
}

/// Firmware side of the legacy page-ring transport (`send_rpc`, 0x30-byte
/// element, XOR checksum) with its own head/tail registers.
pub struct LegacyGsp {
    pub ring_pages: u32,
    pub cmd_head: u32,
    pub cmd_tail: u32,
    pub msg_head: u32,
    pub msg_tail: u32,
    pub requests: Vec<Request>,
    pub violations: Vec<String>,
    /// `seqNum` of the next status element [`Self::reply`] writes.
    pub msg_seq: u32,
    /// Microseconds the driver has spent in `delay_us`.
    pub elapsed_us: u64,
    /// Once `elapsed_us` reaches this, GSP takes everything in the command ring.
    pub drain_cmdq_at_us: Option<u64>,
    /// Number of `refresh_msgq` calls (one per read of a status element, plus one when a read finds
    /// more of the element's pages queued).
    pub refreshes: u32,
    /// Number of reads of the status queue's producer index (`NV_PGSP_QUEUE_TAIL(0)`).
    pub head_reads: u32,
    /// `(read, head)`: on the first producer-index read (1-based) at or after `read`, `msg_head` is
    /// set to `head`; the adjustment is consumed on that read (pages written with the head set back,
    /// published late).
    pub late_head: Option<(u32, u32)>,
    /// `(refresh, offset, byte)`: on that refresh (1-based), store `byte` at `offset` of the status ring.
    pub repair_on_refresh: Option<(u32, usize, u8)>,
    /// A write of the status queue's consumer index (`NV_PGSP_MSGQ_TAIL(0)`) fails with this status
    /// and stores nothing.
    pub fail_msgq_tail_write: Option<NvStatus>,
    expected_seq: Option<u32>,
}

impl LegacyGsp {
    pub fn new(ring_pages: u32) -> Self {
        Self {
            ring_pages,
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
            requests: Vec::new(),
            violations: Vec::new(),
            msg_seq: 0,
            elapsed_us: 0,
            drain_cmdq_at_us: None,
            refreshes: 0,
            head_reads: 0,
            late_head: None,
            repair_on_refresh: None,
            fail_msgq_tail_write: None,
            expected_seq: None,
        }
    }

    /// Consumes everything the driver published in `cmdq`, validating each element's checksum and
    /// that its `seqNum` follows the previous one. The RPC header's sequence is recorded, not checked:
    /// it is the RPC layer's counter, which a failed send also advances.
    pub fn process(&mut self, cmdq: &[u8]) {
        while self.cmd_tail != self.cmd_head {
            let mut first = vec![0u8; MSG_PAGE_BYTES];
            super::gsp_transport::read_ring_pages(
                cmdq,
                self.ring_pages,
                self.cmd_tail,
                1,
                &mut first,
            )
            .unwrap();
            let pages = rd32(&first, 0x28);
            if pages == 0 || pages > self.ring_pages {
                self.violations.push(format!("bad elem_count {pages}"));
                self.cmd_tail = self.cmd_head;
                return;
            }
            let mut frame = vec![0u8; pages as usize * MSG_PAGE_BYTES];
            super::gsp_transport::read_ring_pages(
                cmdq,
                self.ring_pages,
                self.cmd_tail,
                pages,
                &mut frame,
            )
            .unwrap();
            match super::gsp_rpc::unpack_message(&frame) {
                Ok((seq, rpc, payload)) => {
                    if let Some(want) = self.expected_seq {
                        if seq != want {
                            self.violations.push(format!("seqNum {seq} want {want}"));
                        }
                    }
                    self.expected_seq = Some(seq.wrapping_add(1));
                    self.requests.push(Request {
                        seq_num: seq,
                        function: rpc.function,
                        sequence: rpc.sequence,
                        payload: payload.to_vec(),
                        pages,
                    });
                }
                Err(e) => self.violations.push(format!("element rejected: {e:?}")),
            }
            self.cmd_tail = (self.cmd_tail + pages) % self.ring_pages;
        }
    }

    /// Writes one reply element into `msgq`, numbered with the next `msg_seq`.
    pub fn reply(&mut self, msgq: &mut [u8], rpc: &RpcHeader, payload: &[u8]) {
        let seq = self.msg_seq;
        self.msg_seq += 1;
        self.reply_numbered(msgq, seq, rpc, payload);
    }

    /// Writes one reply element with the `seq_num` given, without touching `msg_seq`.
    pub fn reply_numbered(&mut self, msgq: &mut [u8], seq: u32, rpc: &RpcHeader, payload: &[u8]) {
        let mut frame = vec![0u8; MSG_PAGE_BYTES * 4];
        let (total, _) = pack_message(&mut frame, seq, rpc, payload).unwrap();
        self.write_raw(msgq, &frame[..total]);
    }

    pub fn write_raw(&mut self, msgq: &mut [u8], bytes: &[u8]) {
        self.msg_head = write_ring_pages(msgq, self.ring_pages, self.msg_head, bytes).unwrap();
    }
}

impl RegisterIo for LegacyGsp {
    fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
        match off {
            NV_PGSP_CMDQ_TAIL_0 => {
                if self
                    .drain_cmdq_at_us
                    .is_some_and(|at| self.elapsed_us >= at)
                {
                    self.cmd_tail = self.cmd_head;
                }
                Ok(self.cmd_tail)
            }
            NV_PGSP_QUEUE_TAIL_0 => {
                self.head_reads += 1;
                if let Some((at, head)) = self.late_head {
                    if self.head_reads >= at {
                        self.msg_head = head;
                        self.late_head = None;
                    }
                }
                Ok(self.msg_head)
            }
            _ => Err(NvStatus(0x51)),
        }
    }
    fn write32(&mut self, off: u32, value: u32) -> Result<(), NvStatus> {
        match off {
            NV_PGSP_QUEUE_HEAD_0 => self.cmd_head = value,
            NV_PGSP_MSGQ_TAIL_0 => match self.fail_msgq_tail_write {
                Some(status) => return Err(status),
                None => self.msg_tail = value,
            },
            _ => return Err(NvStatus(0x51)),
        }
        Ok(())
    }
    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        self.refreshes += 1;
        if let Some((at, offset, byte)) = self.repair_on_refresh {
            if at == self.refreshes {
                ring[offset] = byte;
            }
        }
        Ok(())
    }
}

impl SequencerHost for LegacyGsp {
    fn delay_us(&mut self, us: u32) {
        self.elapsed_us += u64::from(us);
    }
    fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
