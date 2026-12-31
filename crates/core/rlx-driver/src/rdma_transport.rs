// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native RDMA Verbs transport (`librdma` on macOS TB4/USB4, `libibverbs` on
//! Linux RoCEv2/InfiniBand) implementing [`Transport`] and
//! [`SymmetricTransport`].
//!
//! Two architectural properties make this cleanly testable and portable across
//! `odin` (RoCEv2 RC), `fedora` (RoCEv2 + USB4 bridge), and `zeus` (Apple
//! Thunderbolt RDMA UC):
//!
//! 1. **Thin C verbs shim (`rdma_verbs_shim.c`, feature `rdma`)**: calls the
//!    platform's own `<infiniband/verbs.h>` inline `ibv_post_send` /
//!    `ibv_post_recv` / `ibv_poll_cq` / `ibv_reg_mr`, avoiding Linux-vs-macOS
//!    struct-offset ABI drift.
//! 2. **Pluggable [`RdmaChannel`] abstraction**: decouples two-sided message
//!    chunking/demux, barrier, and one-sided RC-vs-UC fallback from the QP
//!    backend, so [`InMemoryRdmaFabric`] exercises every protocol invariant in
//!    `cargo test` without physical RDMA links, while [`NativeRdmaChannel`]
//!    drives real QPs under `--features rdma`.

use crate::symmetric::{CollectiveError, Rank, SymmetricBuffer, SymmetricTransport};
use crate::transport::{Transport, default_barrier};
use std::collections::{HashMap, VecDeque};
#[cfg(feature = "rdma")]
use std::io::{self, Read, Write};
#[cfg(feature = "rdma")]
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Fixed 4-byte slot frame magic (`"RLXR"`).
pub const SLOT_MAGIC: u32 = 0x524C_5852;
/// Fixed slot frame header length in bytes.
pub const SLOT_HEADER_LEN: usize = 28;
/// Default RDMA slot payload+header size.
pub const DEFAULT_SLOT_BYTES: usize = 4096;

/// Control/data tags for bulk disaggregated session snapshot transfer over [`RdmaTransport`].
pub const SNAPSHOT_TAG_META: u32 = 0x534E_4150;
pub const SNAPSHOT_TAG_CTRL: u32 = 0x534E_4151;
pub const SNAPSHOT_TAG_DATA: u32 = 0x534E_4152;
pub const SNAPSHOT_TAG_ACK: u32 = 0x534E_4153;

/// Telemetry from [`RdmaTransport::send_snapshot`] / [`RdmaTransport::recv_snapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTransferStats {
    pub bytes: usize,
    pub checksum: u64,
    pub chunks: usize,
    pub one_sided_rdma: bool,
    pub elapsed_ms: f64,
}

impl SnapshotTransferStats {
    pub fn gbps(&self) -> f64 {
        if self.elapsed_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes as f64 * 8.0) / (self.elapsed_ms * 1e6)
    }
}

#[inline]
fn snapshot_fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Verify an end-to-end snapshot payload against its expected 64-bit FNV-1a checksum.
pub fn verify_snapshot_checksum(payload: &[u8], expected: u64) -> Result<(), CollectiveError> {
    let got = snapshot_fnv1a_64(payload);
    if got != expected {
        return Err(CollectiveError::TransportError {
            reason: format!(
                "RDMA snapshot checksum mismatch: expected 0x{expected:016x}, got 0x{got:016x}"
            ),
        });
    }
    Ok(())
}

const WIRE_PREFIX: &str = "RLXRDMA1";

/// Selected RDMA transport backend (`RLX_RDMA_BACKEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RdmaBackend {
    /// Automatic backend selection (native Verbs).
    #[default]
    Auto,
    /// Native `libibverbs` / `librdma` / MelonDMA backend.
    Verbs,
    /// Apple AQC113 Ring-1 poll-mode RoCEv2 (`libaqc_roce.dylib`) <-> Linux `libibv_roce_peer.so` ABI v2.
    AqcSoftRoce,
    /// Pure TCP baseline for apples-to-apples A/B benchmarking.
    Tcp,
}

impl RdmaBackend {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "verbs" | "ibverbs" | "rdma" => Ok(Self::Verbs),
            "aqc-softroce" | "aqc_softroce" | "aqc" | "softroce" => Ok(Self::AqcSoftRoce),
            "tcp" => Ok(Self::Tcp),
            other => Err(format!(
                "invalid RLX_RDMA_BACKEND={other:?}; expected auto, verbs, aqc-softroce, or tcp"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Verbs => "verbs",
            Self::AqcSoftRoce => "aqc-softroce",
            Self::Tcp => "tcp",
        }
    }
}

/// RDMA queue-pair mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RdmaQpType {
    /// Reliable Connection — supports one-sided `RDMA_WRITE` and `RDMA_READ`.
    #[default]
    Rc,
    /// Unreliable Connection — required by Apple Thunderbolt RDMA (`rdma_en*`),
    /// uses framed `PUT`/`GET` messages over `IBV_WR_SEND` when one-sided read
    /// is unsupported.
    Uc,
}

impl RdmaQpType {
    #[cfg(feature = "rdma")]
    fn as_ffi_flag(self) -> std::ffi::c_int {
        match self {
            Self::Rc => 0,
            Self::Uc => 1,
        }
    }
}

/// Configuration for [`NativeRdmaChannel`] and [`RdmaTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaConfig {
    /// Verbs device name (e.g. `"rocep4s0f0"`, `"rdma_en6"`). `None` picks the
    /// first device returned by `ibv_get_device_list`.
    pub device: Option<String>,
    /// GID table index for RoCEv2 / Thunderbolt GRH addressing.
    pub gid_index: u32,
    /// Queue-pair transport mode (`Rc` or `Uc`).
    pub qp_type: RdmaQpType,
    /// Path MTU in bytes (`256`, `512`, `1024`, `2048`, `4096`).
    pub mtu: u32,
    /// Send/recv work-request queue depth.
    pub q_depth: u32,
    /// Total registered slot buffer size in bytes (includes [`SLOT_HEADER_LEN`]).
    pub slot_bytes: usize,
    /// Number of pre-posted RX and TX ring slots per peer QP.
    pub num_slots: u32,
    /// Selected RDMA backend implementation.
    pub backend: RdmaBackend,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self {
            device: None,
            gid_index: 0,
            qp_type: RdmaQpType::Rc,
            mtu: 1024,
            q_depth: 256,
            slot_bytes: DEFAULT_SLOT_BYTES,
            num_slots: 256,
            backend: RdmaBackend::Auto,
        }
    }
}

impl RdmaConfig {
    /// Validate configuration invariants before opening any verbs context.
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.mtu, 256 | 512 | 1024 | 2048 | 4096) {
            return Err(format!(
                "invalid RDMA MTU {}; expected 256, 512, 1024, 2048, or 4096",
                self.mtu
            ));
        }
        if self.slot_bytes < 64 || self.slot_bytes % 4 != 0 || self.slot_bytes <= SLOT_HEADER_LEN {
            return Err(format!(
                "RDMA slot_bytes ({}) must be >= 64, 4-byte aligned, and exceed header length ({SLOT_HEADER_LEN})",
                self.slot_bytes
            ));
        }
        if self.q_depth == 0 {
            return Err("RDMA q_depth must be >= 1".to_string());
        }
        if self.num_slots == 0 {
            return Err("RDMA num_slots must be >= 1".to_string());
        }
        Ok(())
    }

    /// Build [`RdmaConfig`] from `RLX_RDMA_*` environment variables.
    pub fn from_env() -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Ok(dev) = rlx_ir::env::read("RLX_RDMA_DEV") {
            let trimmed = dev.trim();
            if !trimmed.is_empty() {
                cfg.device = Some(trimmed.to_string());
            }
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_GID_INDEX")
            && !v.trim().is_empty()
        {
            cfg.gid_index = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid RLX_RDMA_GID_INDEX: {v:?}"))?;
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_QP_TYPE") {
            let lower = v.trim().to_ascii_lowercase();
            match lower.as_str() {
                "" | "rc" => cfg.qp_type = RdmaQpType::Rc,
                "uc" => cfg.qp_type = RdmaQpType::Uc,
                _ => return Err(format!("invalid RLX_RDMA_QP_TYPE={v:?}; expected rc or uc")),
            }
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_MTU")
            && !v.trim().is_empty()
        {
            cfg.mtu = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid RLX_RDMA_MTU: {v:?}"))?;
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_Q_DEPTH")
            && !v.trim().is_empty()
        {
            cfg.q_depth = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid RLX_RDMA_Q_DEPTH: {v:?}"))?;
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_SLOT_BYTES")
            && !v.trim().is_empty()
        {
            cfg.slot_bytes = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid RLX_RDMA_SLOT_BYTES: {v:?}"))?;
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_NUM_SLOTS")
            && !v.trim().is_empty()
        {
            cfg.num_slots = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid RLX_RDMA_NUM_SLOTS: {v:?}"))?;
        }
        if let Ok(v) = rlx_ir::env::read("RLX_RDMA_BACKEND")
            && !v.trim().is_empty()
        {
            cfg.backend = RdmaBackend::parse(&v)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Queue-pair and remote-heap metadata exchanged over the TCP OOB handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaWireInfo {
    pub rank: u32,
    pub qpn: u32,
    pub gid: [u8; 16],
    pub heap_addr: u64,
    pub heap_rkey: u32,
    pub heap_len: u64,
    pub lid: u16,
}

impl RdmaWireInfo {
    /// Encode as a single newline-terminated ASCII control line.
    pub fn encode_line(&self) -> String {
        let mut gid_hex = String::with_capacity(32);
        for b in self.gid {
            use std::fmt::Write as _;
            let _ = write!(&mut gid_hex, "{b:02x}");
        }
        format!(
            "{WIRE_PREFIX} {} {:x} {} {:x} {:x} {:x} {:x}\n",
            self.rank, self.qpn, gid_hex, self.heap_addr, self.heap_rkey, self.heap_len, self.lid
        )
    }

    /// Parse a line produced by [`Self::encode_line`].
    pub fn decode_line(line: &str) -> Result<Self, String> {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if (parts.len() != 7 && parts.len() != 8) || parts[0] != WIRE_PREFIX {
            return Err(format!("invalid RDMA OOB handshake line: {line:?}"));
        }
        let rank = parts[1]
            .parse::<u32>()
            .map_err(|_| format!("invalid rank in RDMA OOB line: {:?}", parts[1]))?;
        let qpn = u32::from_str_radix(parts[2], 16)
            .map_err(|_| format!("invalid qpn in RDMA OOB line: {:?}", parts[2]))?;
        let gid_str = parts[3];
        if gid_str.len() != 32 {
            return Err(format!("invalid gid length in RDMA OOB line: {gid_str:?}"));
        }
        let mut gid = [0u8; 16];
        for i in 0..16 {
            gid[i] = u8::from_str_radix(&gid_str[2 * i..2 * i + 2], 16)
                .map_err(|_| format!("invalid gid hex in RDMA OOB line: {gid_str:?}"))?;
        }
        let heap_addr = u64::from_str_radix(parts[4], 16)
            .map_err(|_| format!("invalid heap_addr in RDMA OOB line: {:?}", parts[4]))?;
        let heap_rkey = u32::from_str_radix(parts[5], 16)
            .map_err(|_| format!("invalid heap_rkey in RDMA OOB line: {:?}", parts[5]))?;
        let heap_len = u64::from_str_radix(parts[6], 16)
            .map_err(|_| format!("invalid heap_len in RDMA OOB line: {:?}", parts[6]))?;
        let lid = if parts.len() == 8 {
            u16::from_str_radix(parts[7], 16)
                .map_err(|_| format!("invalid lid in RDMA OOB line: {:?}", parts[7]))?
        } else {
            0
        };

        Ok(Self {
            rank,
            qpn,
            gid,
            heap_addr,
            heap_rkey,
            heap_len,
            lid,
        })
    }
}

/// Wire frame kinds carried inside RDMA `IBV_WR_SEND` slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RdmaFrameKind {
    Send = 1,
    Put = 2,
    PutAck = 3,
    GetReq = 4,
    GetResp = 5,
}

impl RdmaFrameKind {
    fn from_u8(v: u8) -> Result<Self, CollectiveError> {
        match v {
            1 => Ok(Self::Send),
            2 => Ok(Self::Put),
            3 => Ok(Self::PutAck),
            4 => Ok(Self::GetReq),
            5 => Ok(Self::GetResp),
            _ => Err(CollectiveError::TransportError {
                reason: format!("unknown RDMA frame kind {v}"),
            }),
        }
    }
}

/// Fixed-size header preceding every chunk inside an RDMA slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotHeader {
    pub kind: RdmaFrameKind,
    pub flags: u8,
    pub arg_a: u32,
    pub arg_b: u32,
    pub msg_id: u32,
    pub chunk_idx: u16,
    pub total_chunks: u16,
    pub payload_len: u32,
}

/// Serialize a [`SlotHeader`] + chunk `payload` into a wire slot buffer.
pub fn encode_slot(hdr: &SlotHeader, payload: &[u8]) -> Result<Vec<u8>, CollectiveError> {
    if hdr.payload_len as usize != payload.len() {
        return Err(CollectiveError::TransportError {
            reason: format!(
                "slot header payload_len {} != actual slice len {}",
                hdr.payload_len,
                payload.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(SLOT_HEADER_LEN + payload.len());
    out.extend_from_slice(&SLOT_MAGIC.to_le_bytes());
    out.push(hdr.kind as u8);
    out.push(hdr.flags);
    out.extend_from_slice(&hdr.chunk_idx.to_le_bytes());
    out.extend_from_slice(&hdr.total_chunks.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&hdr.arg_a.to_le_bytes());
    out.extend_from_slice(&hdr.arg_b.to_le_bytes());
    out.extend_from_slice(&hdr.msg_id.to_le_bytes());
    out.extend_from_slice(&hdr.payload_len.to_le_bytes());
    debug_assert_eq!(out.len(), SLOT_HEADER_LEN);
    out.extend_from_slice(payload);
    Ok(out)
}

/// Deserialize a slot frame into `(SlotHeader, payload_slice)`.
pub fn decode_slot(bytes: &[u8]) -> Result<(SlotHeader, &[u8]), CollectiveError> {
    if bytes.len() < SLOT_HEADER_LEN {
        return Err(CollectiveError::TransportError {
            reason: format!(
                "truncated RDMA slot header: {} < {SLOT_HEADER_LEN}",
                bytes.len()
            ),
        });
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != SLOT_MAGIC {
        return Err(CollectiveError::TransportError {
            reason: format!("bad RDMA slot magic: 0x{magic:08x}"),
        });
    }
    let kind = RdmaFrameKind::from_u8(bytes[4])?;
    let flags = bytes[5];
    let chunk_idx = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    let total_chunks = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
    let arg_a = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let arg_b = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let msg_id = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let payload_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let plen = payload_len as usize;
    if bytes.len() < SLOT_HEADER_LEN + plen {
        return Err(CollectiveError::TransportError {
            reason: format!(
                "truncated RDMA slot payload: have {}, header declares {}",
                bytes.len() - SLOT_HEADER_LEN,
                plen
            ),
        });
    }
    let hdr = SlotHeader {
        kind,
        flags,
        arg_a,
        arg_b,
        msg_id,
        chunk_idx,
        total_chunks,
        payload_len,
    };
    Ok((hdr, &bytes[SLOT_HEADER_LEN..SLOT_HEADER_LEN + plen]))
}

/// Abstract point-to-point RDMA queue pair between two ranks.
pub trait RdmaChannel: Send + Sync {
    /// Maximum encoded slot size in bytes (including [`SLOT_HEADER_LEN`]).
    fn slot_bytes(&self) -> usize;

    /// True if direct one-sided [`Self::rdma_write`] / [`Self::rdma_read`] into
    /// the peer's registered symmetric heap is available (e.g. RC QP with a
    /// registered remote MR).
    fn supports_one_sided_rdma(&self) -> bool;

    /// Send one encoded slot frame via `IBV_WR_SEND`.
    fn send_slot(&self, data: &[u8]) -> Result<(), CollectiveError>;

    /// Send a batch of encoded slot frames in order. Channels backed by native
    /// verbs pipeline WRs inside one send-queue window instead of waiting for a
    /// CQE per 4 KiB slot.
    fn send_slots(&self, frames: &[Vec<u8>]) -> Result<(), CollectiveError> {
        for f in frames {
            self.send_slot(f)?;
        }
        Ok(())
    }

    /// Non-blocking poll for one received slot frame via `ibv_poll_cq`.
    /// Returns `Ok(None)` when the RX completion queue is empty.
    fn poll_recv_slot(&self) -> Result<Option<Vec<u8>>, CollectiveError>;

    /// One-sided RDMA write into the peer's symmetric heap at `remote_offset`.
    fn rdma_write(&self, remote_offset: u64, src: &[u8]) -> Result<(), CollectiveError>;

    /// One-sided RDMA read from the peer's symmetric heap at `remote_offset`.
    fn rdma_read(&self, remote_offset: u64, dst: &mut [u8]) -> Result<(), CollectiveError>;

    /// Release resources cleanly when the transport shuts down.
    fn close(&self) {}
}

// ---------------------------------------------------------------------------
// Pure-Rust in-memory RDMA channel fabric (for offline deterministic tests)
// ---------------------------------------------------------------------------

struct InMemoryEndpointState {
    rx_queue: Mutex<VecDeque<Vec<u8>>>,
    heap: Arc<RwLock<Vec<u8>>>,
}

/// In-memory RDMA mesh connecting `world` ranks for hermetic unit/integration tests.
pub struct InMemoryRdmaFabric {
    world: u32,
    slot_bytes: usize,
    rc_mode: bool,
    heaps: Vec<Arc<RwLock<Vec<u8>>>>,
    queues: Vec<Vec<Option<Arc<InMemoryEndpointState>>>>,
    rdma_write_calls: Arc<AtomicUsize>,
    rdma_read_calls: Arc<AtomicUsize>,
}

impl InMemoryRdmaFabric {
    /// Create a full mesh of in-memory RDMA channels.
    ///
    /// `queues[src][dst]` delivers slots sent by `src` to `dst`, and exposes
    /// `dst`'s heap for one-sided `rdma_write` / `rdma_read` when `rc_mode` is
    /// true.
    pub fn create_mesh(world: u32, heap_bytes: usize, slot_bytes: usize, rc_mode: bool) -> Self {
        let heaps: Vec<_> = (0..world)
            .map(|_| Arc::new(RwLock::new(vec![0u8; heap_bytes])))
            .collect();
        let mut queues = Vec::with_capacity(world as usize);
        for src in 0..world {
            let mut row = Vec::with_capacity(world as usize);
            for dst in 0..world {
                if src == dst {
                    row.push(None);
                } else {
                    row.push(Some(Arc::new(InMemoryEndpointState {
                        rx_queue: Mutex::new(VecDeque::new()),
                        heap: Arc::clone(&heaps[dst as usize]),
                    })));
                }
            }
            queues.push(row);
        }
        Self {
            world,
            slot_bytes,
            rc_mode,
            heaps,
            queues,
            rdma_write_calls: Arc::new(AtomicUsize::new(0)),
            rdma_read_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Backing symmetric heap for `rank`.
    pub fn rank_heap(&self, rank: u32) -> Arc<RwLock<Vec<u8>>> {
        Arc::clone(&self.heaps[rank as usize])
    }

    /// Per-peer [`RdmaChannel`] vector indexed by peer rank (`channels[rank] == None`).
    pub fn channels_for(&self, rank: u32) -> Vec<Option<Arc<dyn RdmaChannel>>> {
        (0..self.world)
            .map(|peer| {
                if peer == rank {
                    None
                } else {
                    let tx_target = Arc::clone(
                        self.queues[rank as usize][peer as usize]
                            .as_ref()
                            .expect("off-diagonal queue"),
                    );
                    let rx_source = Arc::clone(
                        self.queues[peer as usize][rank as usize]
                            .as_ref()
                            .expect("off-diagonal queue"),
                    );
                    let ch: Arc<dyn RdmaChannel> = Arc::new(InMemoryRdmaChannel {
                        slot_bytes: self.slot_bytes,
                        rc_mode: self.rc_mode,
                        tx_target,
                        rx_source,
                        rdma_write_calls: Arc::clone(&self.rdma_write_calls),
                        rdma_read_calls: Arc::clone(&self.rdma_read_calls),
                    });
                    Some(ch)
                }
            })
            .collect()
    }

    /// Number of direct one-sided `rdma_write` calls observed across the mesh.
    pub fn rdma_write_count(&self) -> usize {
        self.rdma_write_calls.load(Ordering::Relaxed)
    }

    /// Number of direct one-sided `rdma_read` calls observed across the mesh.
    pub fn rdma_read_count(&self) -> usize {
        self.rdma_read_calls.load(Ordering::Relaxed)
    }
}

/// One in-memory bidirectional peer channel inside [`InMemoryRdmaFabric`].
pub struct InMemoryRdmaChannel {
    slot_bytes: usize,
    rc_mode: bool,
    tx_target: Arc<InMemoryEndpointState>,
    rx_source: Arc<InMemoryEndpointState>,
    rdma_write_calls: Arc<AtomicUsize>,
    rdma_read_calls: Arc<AtomicUsize>,
}

impl RdmaChannel for InMemoryRdmaChannel {
    fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    fn supports_one_sided_rdma(&self) -> bool {
        self.rc_mode
    }

    fn send_slot(&self, data: &[u8]) -> Result<(), CollectiveError> {
        if data.len() > self.slot_bytes {
            return Err(CollectiveError::TransportError {
                reason: format!("slot len {} exceeds {}", data.len(), self.slot_bytes),
            });
        }
        self.tx_target
            .rx_queue
            .lock()
            .unwrap()
            .push_back(data.to_vec());
        Ok(())
    }

    fn poll_recv_slot(&self) -> Result<Option<Vec<u8>>, CollectiveError> {
        Ok(self.rx_source.rx_queue.lock().unwrap().pop_front())
    }

    fn rdma_write(&self, remote_offset: u64, src: &[u8]) -> Result<(), CollectiveError> {
        if !self.rc_mode {
            return Err(CollectiveError::TransportError {
                reason: "RDMA_WRITE disabled in UC mode".to_string(),
            });
        }
        let off = remote_offset as usize;
        let mut heap = self.tx_target.heap.write().unwrap();
        if off.checked_add(src.len()).is_none_or(|end| end > heap.len()) {
            return Err(CollectiveError::TransportError {
                reason: "RDMA_WRITE offset out of range".to_string(),
            });
        }
        heap[off..off + src.len()].copy_from_slice(src);
        self.rdma_write_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn rdma_read(&self, remote_offset: u64, dst: &mut [u8]) -> Result<(), CollectiveError> {
        if !self.rc_mode {
            return Err(CollectiveError::TransportError {
                reason: "RDMA_READ unsupported in UC mode".to_string(),
            });
        }
        let off = remote_offset as usize;
        let heap = self.tx_target.heap.read().unwrap();
        if off.checked_add(dst.len()).is_none_or(|end| end > heap.len()) {
            return Err(CollectiveError::TransportError {
                reason: "RDMA_READ offset out of range".to_string(),
            });
        }
        dst.copy_from_slice(&heap[off..off + dst.len()]);
        self.rdma_read_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Native libibverbs / Apple librdma channel (`--features rdma`)
// ---------------------------------------------------------------------------

#[cfg(feature = "rdma")]
mod native {
    use super::*;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    const RLX_RDMA_OK: c_int = 0;
    const RLX_RDMA_RECV_EMPTY: c_int = 0;
    const RLX_RDMA_RECV_DATA: c_int = 1;

    #[repr(C)]
    struct RlxRdmaEp {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RlxRdmaInfoFfi {
        heap_addr: u64,
        heap_len: u64,
        qpn: u32,
        heap_rkey: u32,
        gid: [u8; 16],
        lid: u16,
        _pad: u16,
    }

    unsafe extern "C" {
        fn rlx_rdma_list_devices(out_buf: *mut c_char, out_cap: usize) -> c_int;

        fn rlx_rdma_open(
            dev_name: *const c_char,
            gid_index: c_int,
            qp_type_flag: c_int,
            mtu_bytes: u32,
            q_depth: u32,
            slot_bytes: u32,
            num_slots: u32,
            heap_ptr: *mut c_void,
            heap_len: usize,
            out_info: *mut RlxRdmaInfoFfi,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut RlxRdmaEp;

        fn rlx_rdma_connect(
            ep: *mut RlxRdmaEp,
            remote: *const RlxRdmaInfoFfi,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;

        fn rlx_rdma_send_slot(ep: *mut RlxRdmaEp, data: *const c_void, len: u32) -> c_int;

        fn rlx_rdma_send_frames(
            ep: *mut RlxRdmaEp,
            ptrs: *const *const c_void,
            lens: *const u32,
            count: u32,
        ) -> c_int;

        fn rlx_rdma_poll_recv(
            ep: *mut RlxRdmaEp,
            out_buf: *mut c_void,
            out_cap: u32,
            out_len: *mut u32,
        ) -> c_int;

        fn rlx_rdma_write(
            ep: *mut RlxRdmaEp,
            remote_offset: u64,
            src: *const c_void,
            len: u32,
        ) -> c_int;

        fn rlx_rdma_read(
            ep: *mut RlxRdmaEp,
            remote_offset: u64,
            dst: *mut c_void,
            len: u32,
        ) -> c_int;

        fn rlx_rdma_close(ep: *mut RlxRdmaEp);
    }

    fn c_err_to_string(buf: &[c_char]) -> String {
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Enumerate RDMA device names visible to `ibv_get_device_list`.
    pub fn list_rdma_devices() -> io::Result<Vec<String>> {
        let mut buf = vec![0 as c_char; 4096];
        let rc = unsafe { rlx_rdma_list_devices(buf.as_mut_ptr(), buf.len()) };
        if rc < 0 {
            return Err(io::Error::other(format!(
                "rlx_rdma_list_devices failed with code {rc}"
            )));
        }
        if rc == 0 {
            return Ok(Vec::new());
        }
        let s = c_err_to_string(&buf);
        Ok(s.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToOwned::to_owned)
            .collect())
    }

    struct EpHandle(*mut RlxRdmaEp);
    // Safety: TX path and RX CQ poll use separate CQs and are synchronized
    // independently by `tx_lock` / `rx_lock` on `NativeRdmaChannel`.
    unsafe impl Send for EpHandle {}
    unsafe impl Sync for EpHandle {}

    impl Drop for EpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { rlx_rdma_close(self.0) };
                self.0 = std::ptr::null_mut();
            }
        }
    }

    /// Native QP channel backed by `<infiniband/verbs.h>` via `rdma_verbs_shim.c`.
    pub struct NativeRdmaChannel {
        ep: EpHandle,
        tx_lock: Mutex<()>,
        rx_buf: Mutex<Vec<u8>>,
        slot_bytes: usize,
        one_sided_ok: bool,
    }

    impl NativeRdmaChannel {
        /// Open an endpoint and register the process's symmetric heap MR.
        pub(super) fn open(
            rank: u32,
            cfg: &RdmaConfig,
            heap_ptr: *mut u8,
            heap_len: usize,
        ) -> io::Result<(Self, RdmaWireInfo)> {
            cfg.validate()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let dev_c = match cfg.device.as_deref() {
                Some(d) => Some(CString::new(d).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "device name contains NUL")
                })?),
                None => None,
            };
            let dev_ptr = dev_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
            let mut ffi_info = RlxRdmaInfoFfi::default();
            let mut err_buf = [0 as c_char; 512];
            let ep = unsafe {
                rlx_rdma_open(
                    dev_ptr,
                    cfg.gid_index as c_int,
                    cfg.qp_type.as_ffi_flag(),
                    cfg.mtu,
                    cfg.q_depth,
                    cfg.slot_bytes as u32,
                    cfg.num_slots,
                    heap_ptr as *mut c_void,
                    heap_len,
                    &mut ffi_info,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if ep.is_null() {
                return Err(io::Error::other(format!(
                    "rlx_rdma_open failed: {}",
                    c_err_to_string(&err_buf)
                )));
            }
            let wire = RdmaWireInfo {
                rank,
                qpn: ffi_info.qpn,
                gid: ffi_info.gid,
                heap_addr: ffi_info.heap_addr,
                heap_rkey: ffi_info.heap_rkey,
                heap_len: ffi_info.heap_len,
                lid: ffi_info.lid,
            };
            let ch = Self {
                ep: EpHandle(ep),
                tx_lock: Mutex::new(()),
                rx_buf: Mutex::new(vec![0u8; cfg.slot_bytes]),
                slot_bytes: cfg.slot_bytes,
                one_sided_ok: false,
            };
            Ok((ch, wire))
        }

        /// Transition QP `INIT -> RTR -> RTS` and record peer MR info.
        pub(super) fn connect(&mut self, remote: &RdmaWireInfo, qp_type: RdmaQpType) -> io::Result<()> {
            let ffi_remote = RlxRdmaInfoFfi {
                heap_addr: remote.heap_addr,
                heap_len: remote.heap_len,
                qpn: remote.qpn,
                heap_rkey: remote.heap_rkey,
                gid: remote.gid,
                lid: remote.lid,
                _pad: 0,
            };
            let mut err_buf = [0 as c_char; 512];
            let rc = unsafe {
                rlx_rdma_connect(
                    self.ep.0,
                    &ffi_remote,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != RLX_RDMA_OK {
                return Err(io::Error::other(format!(
                    "rlx_rdma_connect failed ({rc}): {}",
                    c_err_to_string(&err_buf)
                )));
            }
            self.one_sided_ok =
                qp_type == RdmaQpType::Rc && remote.heap_addr != 0 && remote.heap_rkey != 0;
            Ok(())
        }
    }

    impl RdmaChannel for NativeRdmaChannel {
        fn slot_bytes(&self) -> usize {
            self.slot_bytes
        }

        fn supports_one_sided_rdma(&self) -> bool {
            self.one_sided_ok
        }

        fn send_slot(&self, data: &[u8]) -> Result<(), CollectiveError> {
            let _g = self.tx_lock.lock().unwrap();
            let rc = unsafe {
                rlx_rdma_send_slot(self.ep.0, data.as_ptr() as *const c_void, data.len() as u32)
            };
            if rc != RLX_RDMA_OK {
                return Err(CollectiveError::TransportError {
                    reason: format!("rlx_rdma_send_slot failed with code {rc}"),
                });
            }
            Ok(())
        }

        fn send_slots(&self, frames: &[Vec<u8>]) -> Result<(), CollectiveError> {
            if frames.is_empty() {
                return Ok(());
            }
            if frames.len() == 1 {
                return self.send_slot(&frames[0]);
            }
            let ptrs: Vec<*const c_void> =
                frames.iter().map(|f| f.as_ptr() as *const c_void).collect();
            let lens: Vec<u32> = frames.iter().map(|f| f.len() as u32).collect();
            let _g = self.tx_lock.lock().unwrap();
            let rc = unsafe {
                rlx_rdma_send_frames(
                    self.ep.0,
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    frames.len() as u32,
                )
            };
            if rc != RLX_RDMA_OK {
                return Err(CollectiveError::TransportError {
                    reason: format!("rlx_rdma_send_frames failed with code {rc}"),
                });
            }
            Ok(())
        }

        fn poll_recv_slot(&self) -> Result<Option<Vec<u8>>, CollectiveError> {
            let mut buf = self.rx_buf.lock().unwrap();
            let mut out_len: u32 = 0;
            let rc = unsafe {
                rlx_rdma_poll_recv(
                    self.ep.0,
                    buf.as_mut_ptr() as *mut c_void,
                    buf.len() as u32,
                    &mut out_len,
                )
            };
            if rc < 0 {
                return Err(CollectiveError::TransportError {
                    reason: format!("rlx_rdma_poll_recv failed with code {rc}"),
                });
            }
            if rc == RLX_RDMA_RECV_EMPTY {
                return Ok(None);
            }
            debug_assert_eq!(rc, RLX_RDMA_RECV_DATA);
            Ok(Some(buf[..out_len as usize].to_vec()))
        }

        fn rdma_write(&self, remote_offset: u64, src: &[u8]) -> Result<(), CollectiveError> {
            if !self.one_sided_ok {
                return Err(CollectiveError::TransportError {
                    reason: "one-sided RDMA_WRITE not available on this channel".to_string(),
                });
            }
            let _g = self.tx_lock.lock().unwrap();
            let rc = unsafe {
                rlx_rdma_write(
                    self.ep.0,
                    remote_offset,
                    src.as_ptr() as *const c_void,
                    src.len() as u32,
                )
            };
            if rc != RLX_RDMA_OK {
                return Err(CollectiveError::TransportError {
                    reason: format!("rlx_rdma_write failed with code {rc}"),
                });
            }
            Ok(())
        }

        fn rdma_read(&self, remote_offset: u64, dst: &mut [u8]) -> Result<(), CollectiveError> {
            if !self.one_sided_ok {
                return Err(CollectiveError::TransportError {
                    reason: "one-sided RDMA_READ not available on this channel".to_string(),
                });
            }
            let _g = self.tx_lock.lock().unwrap();
            let rc = unsafe {
                rlx_rdma_read(
                    self.ep.0,
                    remote_offset,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len() as u32,
                )
            };
            if rc != RLX_RDMA_OK {
                return Err(CollectiveError::TransportError {
                    reason: format!("rlx_rdma_read failed with code {rc}"),
                });
            }
            Ok(())
        }
    }
}

#[cfg(feature = "rdma")]
pub use native::{NativeRdmaChannel, list_rdma_devices};

// ---------------------------------------------------------------------------
// RdmaTransport: full-mesh Transport + SymmetricTransport over RdmaChannels
// ---------------------------------------------------------------------------

struct ReassemblyEntry {
    total_chunks: u16,
    received: u16,
    chunks: Vec<Option<Vec<u8>>>,
}

struct RdmaInner {
    rank: u32,
    world: u32,
    heap_size: usize,
    heap: Arc<RwLock<Vec<u8>>>,
    channels: Vec<Option<Arc<dyn RdmaChannel>>>,
    tx_locks: Vec<Mutex<()>>,
    next_msg_id: AtomicU32,
    inbox: Mutex<HashMap<(u32, u32), VecDeque<Vec<u8>>>>,
    inbox_cv: Condvar,
    put_acks: Mutex<HashMap<u32, bool>>,
    put_acks_cv: Condvar,
    get_resps: Mutex<HashMap<u32, Vec<u8>>>,
    get_resps_cv: Condvar,
    shutdown: AtomicBool,
    epoch: Instant,
    last_activity_ns: AtomicU64,
}

impl RdmaInner {
    #[inline]
    fn touch_activity(&self) {
        self.last_activity_ns
            .store(self.epoch.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn channel(&self, peer: u32) -> Result<&Arc<dyn RdmaChannel>, CollectiveError> {
        self.channels
            .get(peer as usize)
            .and_then(|opt| opt.as_ref())
            .ok_or(CollectiveError::UnknownRank {
                rank: Rank(peer),
                num_ranks: self.world,
            })
    }

    fn send_framed(
        &self,
        peer: u32,
        kind: RdmaFrameKind,
        arg_a: u32,
        arg_b: u32,
        payload: &[u8],
    ) -> Result<u32, CollectiveError> {
        let ch = self.channel(peer)?;
        let max_body = ch.slot_bytes().saturating_sub(SLOT_HEADER_LEN);
        if max_body == 0 {
            return Err(CollectiveError::TransportError {
                reason: "RDMA slot too small for frame payload".to_string(),
            });
        }
        let msg_id = self.next_msg_id.fetch_add(1, Ordering::Relaxed);
        let chunks: Vec<&[u8]> = if payload.is_empty() {
            vec![&[]]
        } else {
            payload.chunks(max_body).collect()
        };
        if chunks.len() > u16::MAX as usize {
            return Err(CollectiveError::TransportError {
                reason: format!("RDMA payload requires {} chunks (> u16::MAX)", chunks.len()),
            });
        }
        let total_chunks = chunks.len() as u16;
        let _tx_guard = self.tx_locks[peer as usize].lock().unwrap();
        self.touch_activity();
        if chunks.len() == 1 {
            let chunk = chunks[0];
            let hdr = SlotHeader {
                kind,
                flags: 0,
                arg_a,
                arg_b,
                msg_id,
                chunk_idx: 0,
                total_chunks,
                payload_len: chunk.len() as u32,
            };
            let frame = encode_slot(&hdr, chunk)?;
            ch.send_slot(&frame)?;
        } else {
            let mut frames = Vec::with_capacity(chunks.len());
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let hdr = SlotHeader {
                    kind,
                    flags: 0,
                    arg_a,
                    arg_b,
                    msg_id,
                    chunk_idx: idx as u16,
                    total_chunks,
                    payload_len: chunk.len() as u32,
                };
                frames.push(encode_slot(&hdr, chunk)?);
            }
            ch.send_slots(&frames)?;
        }
        Ok(msg_id)
    }

    fn deliver_complete(&self, peer: u32, hdr: &SlotHeader, body: Vec<u8>) {
        match hdr.kind {
            RdmaFrameKind::Send => {
                let mut map = self.inbox.lock().unwrap();
                map.entry((peer, hdr.arg_a)).or_default().push_back(body);
                self.inbox_cv.notify_all();
            }
            RdmaFrameKind::Put => {
                if body.len() >= 8 {
                    let offset = u64::from_le_bytes(body[0..8].try_into().unwrap()) as usize;
                    let data = &body[8..];
                    {
                        let mut heap = self.heap.write().unwrap();
                        if offset
                            .checked_add(data.len())
                            .is_some_and(|end| end <= heap.len())
                        {
                            heap[offset..offset + data.len()].copy_from_slice(data);
                        }
                    }
                }
                let _ = self.send_framed(peer, RdmaFrameKind::PutAck, hdr.arg_b, 0, &[]);
            }
            RdmaFrameKind::PutAck => {
                let mut acks = self.put_acks.lock().unwrap();
                acks.insert(hdr.arg_a, true);
                self.put_acks_cv.notify_all();
            }
            RdmaFrameKind::GetReq => {
                if body.len() == 12 {
                    let offset = u64::from_le_bytes(body[0..8].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
                    let req_id = hdr.arg_b;
                    let slice = {
                        let heap = self.heap.read().unwrap();
                        let end = offset.saturating_add(len).min(heap.len());
                        if offset <= heap.len() && end - offset == len {
                            heap[offset..end].to_vec()
                        } else {
                            Vec::new()
                        }
                    };
                    let _ = self.send_framed(peer, RdmaFrameKind::GetResp, req_id, 0, &slice);
                }
            }
            RdmaFrameKind::GetResp => {
                let mut resps = self.get_resps.lock().unwrap();
                resps.insert(hdr.arg_a, body);
                self.get_resps_cv.notify_all();
            }
        }
    }
}

fn poller_spin_budget() -> u32 {
    static SPINS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SPINS.get_or_init(|| {
        std::env::var("RLX_RDMA_POLL_SPINS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(2048)
    })
}

fn poller_active_window_ns() -> u64 {
    static WINDOW_NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW_NS.get_or_init(|| {
        let ms = std::env::var("RLX_RDMA_ACTIVE_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(5);
        ms.saturating_mul(1_000_000)
    })
}

fn elevate_poller_qos() {
    #[cfg(target_os = "macos")]
    {
        // QOS_CLASS_USER_INTERACTIVE = 0x21 keeps the RDMA RX CQ poll thread
        // scheduled immediately on a P-core during tight lockstep collectives.
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
}

fn poller_loop(inner: Arc<RdmaInner>, peer: u32, ch: Arc<dyn RdmaChannel>) {
    elevate_poller_qos();
    let mut reassembly: HashMap<u32, ReassemblyEntry> = HashMap::new();
    let mut idle_spins: u32 = 0;
    let spin_budget = poller_spin_budget();
    let yield_budget = spin_budget.saturating_mul(2);
    let active_window_ns = poller_active_window_ns();

    while !inner.shutdown.load(Ordering::Relaxed) {
        match ch.poll_recv_slot() {
            Ok(Some(raw)) => {
                idle_spins = 0;
                inner.touch_activity();
                let Ok((hdr, slice)) = decode_slot(&raw) else {
                    continue;
                };
                if hdr.total_chunks <= 1 {
                    inner.deliver_complete(peer, &hdr, slice.to_vec());
                    continue;
                }
                let entry = reassembly
                    .entry(hdr.msg_id)
                    .or_insert_with(|| ReassemblyEntry {
                        total_chunks: hdr.total_chunks,
                        received: 0,
                        chunks: vec![None; hdr.total_chunks as usize],
                    });
                let idx = hdr.chunk_idx as usize;
                if idx < entry.chunks.len() && entry.chunks[idx].is_none() {
                    entry.chunks[idx] = Some(slice.to_vec());
                    entry.received += 1;
                }
                if entry.received == entry.total_chunks {
                    let complete = reassembly.remove(&hdr.msg_id).unwrap();
                    let total_len: usize = complete
                        .chunks
                        .iter()
                        .map(|c| c.as_ref().map_or(0, Vec::len))
                        .sum();
                    let mut merged = Vec::with_capacity(total_len);
                    for part in complete.chunks.into_iter().flatten() {
                        merged.extend_from_slice(&part);
                    }
                    inner.deliver_complete(peer, &hdr, merged);
                }
            }
            Ok(None) => {
                let now_ns = inner.epoch.elapsed().as_nanos() as u64;
                let last_ns = inner.last_activity_ns.load(Ordering::Relaxed);
                let since_ns = now_ns.saturating_sub(last_ns);
                idle_spins = idle_spins.saturating_add(1);
                if since_ns < active_window_ns || idle_spins < spin_budget {
                    std::hint::spin_loop();
                } else if idle_spins < yield_budget {
                    thread::yield_now();
                } else {
                    thread::sleep(Duration::from_micros(500));
                }
            }
            Err(_) => {
                inner.shutdown.store(true, Ordering::SeqCst);
                {
                    let _g = inner.inbox.lock();
                    inner.inbox_cv.notify_all();
                }
                {
                    let _g = inner.put_acks.lock();
                    inner.put_acks_cv.notify_all();
                }
                {
                    let _g = inner.get_resps.lock();
                    inner.get_resps_cv.notify_all();
                }
                break;
            }
        }
    }
}

/// Full-mesh RDMA transport implementing [`Transport`] and [`SymmetricTransport`].
pub struct RdmaTransport {
    inner: Arc<RdmaInner>,
    pollers: Mutex<Vec<JoinHandle<()>>>,
}

impl RdmaTransport {
    /// Construct an [`RdmaTransport`] from an already-created per-peer
    /// [`RdmaChannel`] table and shared heap backing.
    pub fn from_channels(
        rank: u32,
        world: u32,
        heap: Arc<RwLock<Vec<u8>>>,
        channels: Vec<Option<Arc<dyn RdmaChannel>>>,
    ) -> Result<Self, CollectiveError> {
        if world == 0 || rank >= world || channels.len() != world as usize {
            return Err(CollectiveError::TransportError {
                reason: format!(
                    "invalid RdmaTransport topology: rank={rank}, world={world}, channels={}",
                    channels.len()
                ),
            });
        }
        let heap_size = heap.read().unwrap().len();
        let tx_locks = (0..world).map(|_| Mutex::new(())).collect();
        let inner = Arc::new(RdmaInner {
            rank,
            world,
            heap_size,
            heap,
            channels,
            tx_locks,
            next_msg_id: AtomicU32::new(1),
            inbox: Mutex::new(HashMap::new()),
            inbox_cv: Condvar::new(),
            put_acks: Mutex::new(HashMap::new()),
            put_acks_cv: Condvar::new(),
            get_resps: Mutex::new(HashMap::new()),
            get_resps_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            epoch: Instant::now(),
            last_activity_ns: AtomicU64::new(0),
        });
        let mut pollers = Vec::new();
        for (peer_idx, opt) in inner.channels.iter().enumerate() {
            if let Some(ch) = opt {
                let inner_c = Arc::clone(&inner);
                let ch_c = Arc::clone(ch);
                let peer = peer_idx as u32;
                pollers.push(thread::spawn(move || poller_loop(inner_c, peer, ch_c)));
            }
        }
        Ok(Self {
            inner,
            pollers: Mutex::new(pollers),
        })
    }

    fn bounds_check(&self, buf: SymmetricBuffer) -> Result<(), CollectiveError> {
        if buf.rank.0 >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: buf.rank,
                num_ranks: self.inner.world,
            });
        }
        if buf
            .offset
            .checked_add(buf.len)
            .is_none_or(|end| end > self.inner.heap_size)
        {
            return Err(CollectiveError::OutOfBounds {
                rank: buf.rank,
                offset: buf.offset,
                len: buf.len,
                heap_size: self.inner.heap_size,
            });
        }
        Ok(())
    }

    /// Push a bulk disaggregated session snapshot (`RLXQ4SN1`) to `dst_rank`.
    ///
    /// - In **RC mode** (`supports_one_sided_rdma()` with a symmetric heap >= 4 KiB):
    ///   pipelines chunks directly into `dst_rank`'s symmetric heap via one-sided
    ///   `RDMA_WRITE` (`SymmetricTransport::put`), synchronizing staging window
    ///   credits with 8-byte control / 4-byte ack tags.
    /// - In **UC mode** (e.g. Apple Thunderbolt RDMA `rdma_en*`): streams framed
    ///   `<= 256 KiB` chunks over `IBV_WR_SEND` so multi-100 MiB snapshots never
    ///   exceed the 16-bit per-message slot cap.
    ///
    /// End-to-end 64-bit FNV-1a integrity is checked by [`Self::recv_snapshot`].
    pub fn send_snapshot(
        &self,
        dst_rank: u32,
        payload: &[u8],
    ) -> Result<SnapshotTransferStats, CollectiveError> {
        if dst_rank >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: Rank(dst_rank),
                num_ranks: self.inner.world,
            });
        }
        if dst_rank == self.inner.rank {
            return Err(CollectiveError::TransportError {
                reason: "send_snapshot cannot target self rank".to_string(),
            });
        }
        let t0 = Instant::now();
        let ch = self.inner.channel(dst_rank)?;
        let checksum = snapshot_fnv1a_64(payload);
        let one_sided = ch.supports_one_sided_rdma() && self.inner.heap_size >= 4096;
        let max_uc_chunk = (ch.slot_bytes().saturating_sub(SLOT_HEADER_LEN).max(64))
            .saturating_mul(256)
            .min(256 * 1024);
        let chunk_bytes = if one_sided {
            self.inner.heap_size.min(4 * 1024 * 1024)
        } else {
            max_uc_chunk.max(1024)
        };
        let num_chunks = if payload.is_empty() {
            0u32
        } else {
            payload.len().div_ceil(chunk_bytes) as u32
        };

        let mut meta = [0u8; 28];
        meta[0] = u8::from(one_sided);
        meta[4..8].copy_from_slice(&(chunk_bytes as u32).to_le_bytes());
        meta[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        meta[16..24].copy_from_slice(&checksum.to_le_bytes());
        meta[24..28].copy_from_slice(&num_chunks.to_le_bytes());
        self.send_bytes(dst_rank, SNAPSHOT_TAG_META, &meta)?;

        if one_sided {
            for (idx, slice) in payload.chunks(chunk_bytes).enumerate() {
                self.put(
                    SymmetricBuffer {
                        rank: Rank(dst_rank),
                        offset: 0,
                        len: slice.len(),
                    },
                    slice,
                )?;
                let mut ctrl = [0u8; 8];
                ctrl[0..4].copy_from_slice(&(idx as u32).to_le_bytes());
                ctrl[4..8].copy_from_slice(&(slice.len() as u32).to_le_bytes());
                self.send_bytes(dst_rank, SNAPSHOT_TAG_CTRL, &ctrl)?;
                let ack = self.recv_bytes(dst_rank, SNAPSHOT_TAG_ACK)?;
                if ack.len() != 4
                    || u32::from_le_bytes(ack[0..4].try_into().unwrap()) != idx as u32
                {
                    return Err(CollectiveError::TransportError {
                        reason: format!("unexpected RDMA snapshot chunk ack at idx={idx}"),
                    });
                }
            }
        } else {
            for slice in payload.chunks(chunk_bytes) {
                self.send_bytes(dst_rank, SNAPSHOT_TAG_DATA, slice)?;
            }
        }

        let final_ack = self.recv_bytes(dst_rank, SNAPSHOT_TAG_ACK)?;
        if final_ack.len() != 4 || u32::from_le_bytes(final_ack[0..4].try_into().unwrap()) != 0 {
            return Err(CollectiveError::TransportError {
                reason: "remote peer rejected RDMA snapshot (checksum or size mismatch)".to_string(),
            });
        }
        Ok(SnapshotTransferStats {
            bytes: payload.len(),
            checksum,
            chunks: num_chunks as usize,
            one_sided_rdma: one_sided,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Receive a bulk disaggregated session snapshot sent by [`Self::send_snapshot`]
    /// from `src_rank`, verifying byte length and 64-bit FNV-1a checksum.
    pub fn recv_snapshot(
        &self,
        src_rank: u32,
    ) -> Result<(Vec<u8>, SnapshotTransferStats), CollectiveError> {
        if src_rank >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: Rank(src_rank),
                num_ranks: self.inner.world,
            });
        }
        let t0 = Instant::now();
        let meta = self.recv_bytes(src_rank, SNAPSHOT_TAG_META)?;
        if meta.len() != 28 {
            return Err(CollectiveError::TransportError {
                reason: format!("bad RDMA snapshot metadata len {}", meta.len()),
            });
        }
        let one_sided = meta[0] != 0;
        let total_len = u64::from_le_bytes(meta[8..16].try_into().unwrap()) as usize;
        let want_checksum = u64::from_le_bytes(meta[16..24].try_into().unwrap());
        let num_chunks = u32::from_le_bytes(meta[24..28].try_into().unwrap()) as usize;

        let mut out = Vec::with_capacity(total_len);
        if one_sided {
            for expected_idx in 0..num_chunks {
                let ctrl = self.recv_bytes(src_rank, SNAPSHOT_TAG_CTRL)?;
                if ctrl.len() != 8 {
                    return Err(CollectiveError::TransportError {
                        reason: format!("bad RDMA snapshot ctrl len {}", ctrl.len()),
                    });
                }
                let idx = u32::from_le_bytes(ctrl[0..4].try_into().unwrap()) as usize;
                let len = u32::from_le_bytes(ctrl[4..8].try_into().unwrap()) as usize;
                if idx != expected_idx || len > self.inner.heap_size {
                    return Err(CollectiveError::TransportError {
                        reason: format!(
                            "out-of-order or oversized RDMA snapshot chunk idx={idx} expected={expected_idx} len={len}"
                        ),
                    });
                }
                {
                    let heap = self.inner.heap.read().unwrap();
                    out.extend_from_slice(&heap[..len]);
                }
                self.send_bytes(src_rank, SNAPSHOT_TAG_ACK, &(idx as u32).to_le_bytes())?;
            }
        } else {
            for _ in 0..num_chunks {
                let chunk = self.recv_bytes(src_rank, SNAPSHOT_TAG_DATA)?;
                out.extend_from_slice(&chunk);
            }
        }

        let ok = out.len() == total_len && verify_snapshot_checksum(&out, want_checksum).is_ok();
        let status: u32 = if ok { 0 } else { 1 };
        self.send_bytes(src_rank, SNAPSHOT_TAG_ACK, &status.to_le_bytes())?;
        if out.len() != total_len {
            return Err(CollectiveError::LengthMismatch {
                expected: total_len,
                got: out.len(),
            });
        }
        verify_snapshot_checksum(&out, want_checksum)?;
        Ok((
            out,
            SnapshotTransferStats {
                bytes: total_len,
                checksum: want_checksum,
                chunks: num_chunks,
                one_sided_rdma: one_sided,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

#[cfg(feature = "rdma")]
impl RdmaTransport {
    /// Bind a TCP OOB listener at `peers[rank]`, exchange [`RdmaWireInfo`] with
    /// all peers, and bring up native RDMA QPs.
    pub fn bind(
        rank: u32,
        world: u32,
        peers: Vec<SocketAddr>,
        heap_bytes: usize,
        cfg: RdmaConfig,
    ) -> io::Result<Self> {
        if rank >= world || peers.len() != world as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid rank/world/peers for RdmaTransport::bind",
            ));
        }
        let listener = TcpListener::bind(peers[rank as usize])?;
        Self::from_listener(rank, world, listener, peers, heap_bytes, cfg)
    }

    /// Bring up native RDMA QPs using an already-bound TCP OOB listener.
    pub fn from_listener(
        rank: u32,
        world: u32,
        listener: TcpListener,
        peers: Vec<SocketAddr>,
        heap_bytes: usize,
        cfg: RdmaConfig,
    ) -> io::Result<Self> {
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut heap_vec = vec![0u8; heap_bytes];
        let heap_ptr = heap_vec.as_mut_ptr();
        let heap_len = heap_vec.len();

        let mut local_channels: Vec<Option<NativeRdmaChannel>> = (0..world).map(|_| None).collect();
        let mut local_infos: Vec<Option<RdmaWireInfo>> = (0..world).map(|_| None).collect();
        for p in 0..world {
            if p == rank {
                continue;
            }
            let (ch, wire) = NativeRdmaChannel::open(rank, &cfg, heap_ptr, heap_len)?;
            eprintln!(
                "[rlx-rdma] rank={rank} open ok peer={p} lid={} qpn=0x{:x}",
                wire.lid, wire.qpn
            );
            local_channels[p as usize] = Some(ch);
            local_infos[p as usize] = Some(wire);
        }

        // TCP OOB exchange matching NetTransport's deadlock-free ordering:
        // lower rank accepts, higher rank dials. Keep streams open across
        // QP transitions so we can barrier on READY after every QP is in RTS.
        let mut remote_infos: Vec<Option<RdmaWireInfo>> = (0..world).map(|_| None).collect();
        let mut oob_streams: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();
        for p in (rank + 1)..world {
            let mut stream = connect_oob_retry(peers[p as usize])?;
            stream.set_nodelay(true).ok();
            let line = local_infos[p as usize]
                .as_ref()
                .expect("local wire info")
                .encode_line();
            stream.write_all(line.as_bytes())?;
            stream.flush()?;
            let peer_info = read_oob_line(&mut stream)?;
            if peer_info.rank != p {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected RDMA OOB rank {p}, got {}", peer_info.rank),
                ));
            }
            remote_infos[p as usize] = Some(peer_info);
            oob_streams[p as usize] = Some(stream);
        }

        let mut expect: std::collections::BTreeSet<u32> = (0..rank).collect();
        while !expect.is_empty() {
            let (mut stream, _) = listener.accept()?;
            stream.set_nodelay(true).ok();
            let peer_info = read_oob_line(&mut stream)?;
            let p = peer_info.rank;
            if !expect.remove(&p) {
                continue;
            }
            let line = local_infos[p as usize]
                .as_ref()
                .expect("local wire info")
                .encode_line();
            stream.write_all(line.as_bytes())?;
            stream.flush()?;
            remote_infos[p as usize] = Some(peer_info);
            oob_streams[p as usize] = Some(stream);
        }
        eprintln!("[rlx-rdma] rank={rank} oob exchanged");

        let mut channels: Vec<Option<Arc<dyn RdmaChannel>>> = Vec::with_capacity(world as usize);
        for p in 0..world {
            if p == rank {
                channels.push(None);
                continue;
            }
            let mut ch = local_channels[p as usize]
                .take()
                .expect("local channel present");
            let remote = remote_infos[p as usize]
                .as_ref()
                .expect("remote wire info present");
            ch.connect(remote, cfg.qp_type)?;
            channels.push(Some(Arc::new(ch)));
        }
        eprintln!("[rlx-rdma] rank={rank} qp connected + rx armed");

        // Sync over OOB TCP after every QP has transitioned to RTS and pre-posted
        // RX slots so UC first-send never races a peer entering RTR.
        for stream in oob_streams.iter_mut().flatten() {
            stream.write_all(b"R")?;
            stream.flush()?;
        }
        for mut stream in oob_streams.into_iter().flatten() {
            let mut ack = [0u8; 1];
            stream.read_exact(&mut ack)?;
            let _ = stream.shutdown(Shutdown::Both);
        }
        eprintln!("[rlx-rdma] rank={rank} ready barrier ok");

        let heap = Arc::new(RwLock::new(heap_vec));
        Self::from_channels(rank, world, heap, channels).map_err(|e| io::Error::other(e.to_string()))
    }
}

#[cfg(feature = "rdma")]
fn connect_oob_retry(addr: SocketAddr) -> io::Result<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut last: Option<io::Error> = None;
    loop {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
            Ok(s) => return Ok(s),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(last.unwrap_or(e));
                }
                last = Some(e);
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

#[cfg(feature = "rdma")]
fn read_oob_line(stream: &mut TcpStream) -> io::Result<RdmaWireInfo> {
    let mut buf = Vec::with_capacity(128);
    let mut byte = [0u8; 1];
    loop {
        let n = stream.read(&mut byte)?;
        if n == 0 {
            break;
        }
        buf.push(byte[0]);
        if byte[0] == b'\n' || buf.len() > 512 {
            break;
        }
    }
    let s = std::str::from_utf8(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    RdmaWireInfo::decode_line(s).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

impl Drop for RdmaTransport {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        for ch in self.inner.channels.iter().flatten() {
            ch.close();
        }
        let handles = std::mem::take(&mut *self.pollers.lock().unwrap());
        for h in handles {
            let _ = h.join();
        }
    }
}

impl Transport for RdmaTransport {
    fn rank(&self) -> u32 {
        self.inner.rank
    }

    fn world_size(&self) -> u32 {
        self.inner.world
    }

    fn send_bytes(&self, to: u32, tag: u32, bytes: &[u8]) -> Result<(), CollectiveError> {
        if to >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: Rank(to),
                num_ranks: self.inner.world,
            });
        }
        if to == self.inner.rank {
            let mut map = self.inner.inbox.lock().unwrap();
            map.entry((to, tag)).or_default().push_back(bytes.to_vec());
            self.inner.inbox_cv.notify_all();
            return Ok(());
        }
        let _ = self
            .inner
            .send_framed(to, RdmaFrameKind::Send, tag, 0, bytes)?;
        Ok(())
    }

    fn recv_bytes(&self, from: u32, tag: u32) -> Result<Vec<u8>, CollectiveError> {
        if from >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: Rank(from),
                num_ranks: self.inner.world,
            });
        }
        let mut map = self.inner.inbox.lock().unwrap();
        loop {
            if let Some(q) = map.get_mut(&(from, tag))
                && let Some(msg) = q.pop_front()
            {
                return Ok(msg);
            }
            if self.inner.shutdown.load(Ordering::Relaxed) {
                return Err(CollectiveError::TransportError {
                    reason: "RDMA transport shut down".to_string(),
                });
            }
            map = self.inner.inbox_cv.wait(map).unwrap();
        }
    }

    fn recv_bytes_timeout(
        &self,
        from: u32,
        tag: u32,
        timeout: Duration,
    ) -> Result<Option<Vec<u8>>, CollectiveError> {
        if from >= self.inner.world {
            return Err(CollectiveError::UnknownRank {
                rank: Rank(from),
                num_ranks: self.inner.world,
            });
        }
        let deadline = Instant::now() + timeout;
        let mut map = self.inner.inbox.lock().unwrap();
        loop {
            if let Some(q) = map.get_mut(&(from, tag))
                && let Some(msg) = q.pop_front()
            {
                return Ok(Some(msg));
            }
            if self.inner.shutdown.load(Ordering::Relaxed) {
                return Err(CollectiveError::TransportError {
                    reason: "RDMA transport shut down".to_string(),
                });
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            let (guard, _) = self.inner.inbox_cv.wait_timeout(map, left).unwrap();
            map = guard;
        }
    }

    fn barrier(&self) -> Result<(), CollectiveError> {
        default_barrier(self)
    }
}

impl SymmetricTransport for RdmaTransport {
    fn num_ranks(&self) -> u32 {
        self.inner.world
    }

    fn this_rank(&self) -> Rank {
        Rank(self.inner.rank)
    }

    fn put(&self, buf: SymmetricBuffer, src: &[u8]) -> Result<(), CollectiveError> {
        if src.len() != buf.len {
            return Err(CollectiveError::LengthMismatch {
                expected: buf.len,
                got: src.len(),
            });
        }
        self.bounds_check(buf)?;
        if buf.rank.0 == self.inner.rank {
            let mut heap = self.inner.heap.write().unwrap();
            heap[buf.offset..buf.offset + buf.len].copy_from_slice(src);
            return Ok(());
        }
        let ch = self.inner.channel(buf.rank.0)?;
        if ch.supports_one_sided_rdma() {
            return ch.rdma_write(buf.offset as u64, src);
        }

        // UC / non-RDMA-MR fallback: framed PUT + synchronous PutAck so any
        // subsequent `get()` or `barrier()` sees the updated heap bytes.
        let ack_id = self
            .inner
            .next_msg_id
            .fetch_add(1, Ordering::Relaxed);
        let mut payload = Vec::with_capacity(8 + src.len());
        payload.extend_from_slice(&(buf.offset as u64).to_le_bytes());
        payload.extend_from_slice(src);
        let _ = self.inner.send_framed(
            buf.rank.0,
            RdmaFrameKind::Put,
            0,
            ack_id,
            &payload,
        )?;
        let mut acks = self.inner.put_acks.lock().unwrap();
        while !acks.remove(&ack_id).unwrap_or(false) {
            if self.inner.shutdown.load(Ordering::Relaxed) {
                return Err(CollectiveError::TransportError {
                    reason: "RDMA transport shut down waiting for PUT ack".to_string(),
                });
            }
            acks = self.inner.put_acks_cv.wait(acks).unwrap();
        }
        Ok(())
    }

    fn get(&self, buf: SymmetricBuffer, dst: &mut [u8]) -> Result<(), CollectiveError> {
        if dst.len() != buf.len {
            return Err(CollectiveError::LengthMismatch {
                expected: buf.len,
                got: dst.len(),
            });
        }
        self.bounds_check(buf)?;
        if buf.rank.0 == self.inner.rank {
            let heap = self.inner.heap.read().unwrap();
            dst.copy_from_slice(&heap[buf.offset..buf.offset + buf.len]);
            return Ok(());
        }
        let ch = self.inner.channel(buf.rank.0)?;
        if ch.supports_one_sided_rdma() {
            return ch.rdma_read(buf.offset as u64, dst);
        }

        // UC / non-RDMA-MR fallback: framed GETREQ -> GETRESP.
        let req_id = self
            .inner
            .next_msg_id
            .fetch_add(1, Ordering::Relaxed);
        let mut req_payload = [0u8; 12];
        req_payload[0..8].copy_from_slice(&(buf.offset as u64).to_le_bytes());
        req_payload[8..12].copy_from_slice(&(buf.len as u32).to_le_bytes());
        let _ = self.inner.send_framed(
            buf.rank.0,
            RdmaFrameKind::GetReq,
            0,
            req_id,
            &req_payload,
        )?;
        let mut resps = self.inner.get_resps.lock().unwrap();
        loop {
            if let Some(data) = resps.remove(&req_id) {
                if data.len() != buf.len {
                    return Err(CollectiveError::LengthMismatch {
                        expected: buf.len,
                        got: data.len(),
                    });
                }
                dst.copy_from_slice(&data);
                return Ok(());
            }
            if self.inner.shutdown.load(Ordering::Relaxed) {
                return Err(CollectiveError::TransportError {
                    reason: "RDMA transport shut down waiting for GETRESP".to_string(),
                });
            }
            resps = self.inner.get_resps_cv.wait(resps).unwrap();
        }
    }

    fn barrier(&self) -> Result<(), CollectiveError> {
        default_barrier(self)
    }
}
