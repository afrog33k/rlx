// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Disaggregated P/D session snapshot wire framing (`RLXSNAP1` + streaming
//! `RLXSNAP2`) and bulk peer-to-peer transfer over TCP or any
//! [`rlx_driver::Transport`] (TCP, Thunderbolt, native RDMA RC/UC, or
//! in-memory fabrics).
//!
//! - **`RLXSNAP1`** (single-frame, 100% backward-compatible): carries a full
//!   `RLXQ4SN1` snapshot directly from prefill node to decode node with a
//!   64-bit FNV-1a integrity checksum and keep-alive stream framing.
//! - **`RLXSNAP2`** (streaming chunked / pipelined layer-overlap): streams a
//!   session as ordered `CHUNK` frames (`session_id`, `chunk_idx`,
//!   `total_chunks`, `payload_len`, per-chunk 64-bit FNV-1a checksum) followed
//!   by an `END_OF_SESSION` commit frame carrying the full-session checksum,
//!   over persistent pooled `TcpStream`s tuned with `TCP_NODELAY` and 4 MiB
//!   `SO_SNDBUF`/`SO_RCVBUF` — allowing layers `0..L` to transfer across
//!   10GbE / TB4 / RDMA while layers `L+1..N` are still computing prefill.

use rlx_driver::{CollectiveError, Transport};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// 8-byte binary stream magic preceding a direct `RLXSNAP1` snapshot push frame.
pub const RLXSNAP_MAGIC: &[u8; 8] = b"RLXSNAP1";
/// 8-byte binary stream magic preceding a streaming `RLXSNAP2` chunk/commit frame.
pub const RLXSNAP2_MAGIC: &[u8; 8] = b"RLXSNAP2";
/// 8-byte binary stream magic preceding a direct snapshot push acknowledgement.
pub const RLXACK_MAGIC: &[u8; 8] = b"RLXACK01";
/// Default [`Transport`] tag base for `RLXSNAP1` disaggregated session transfers.
pub const SESSION_FABRIC_TAG_BASE: u32 = 0x5345_5353; // "SESS"
/// Default [`Transport`] tag base for `RLXSNAP2` streaming chunked transfers.
pub const SESSION_FABRIC_STREAM_TAG_BASE: u32 = SESSION_FABRIC_TAG_BASE + 2;

/// `RLXSNAP2` frame kind: payload chunk (`chunk_idx` of `total_chunks`).
pub const RLXSNAP2_KIND_CHUNK: u8 = 0x01;
/// `RLXSNAP2` frame kind: final `END_OF_SESSION` commit frame (0 payload bytes on wire).
pub const RLXSNAP2_KIND_END_OF_SESSION: u8 = 0x02;
/// `RLXSNAP2` header flag: sender skipped FNV-1a checksum (TCP/TB4 hardware CRC protects wire).
pub const RLXSNAP2_FLAG_NO_CSUM: u8 = 1 << 0;

/// Returns `true` when `RLXSNAP2` should omit software FNV-1a checksums by default.
/// Set `RLX_SNAP_CSUM=1|true|on` to force full FNV-1a checksumming.
#[inline]
pub fn snap_skip_csum_default() -> bool {
    !std::env::var("RLX_SNAP_CSUM")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

/// Maximum accepted model-id byte length in a snapshot frame.
pub const MAX_MODEL_ID_BYTES: usize = 256;
/// Maximum accepted snapshot payload size (2 GiB safety guard).
pub const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum accepted chunks per `RLXSNAP2` streaming session.
pub const MAX_STREAM_CHUNKS: u32 = 65_536;
/// Maximum accepted single-chunk payload size in `RLXSNAP2` (256 MiB guard).
pub const MAX_CHUNK_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// Default `SO_SNDBUF`/`SO_RCVBUF` socket buffer target (4 MiB) for 10GbE / TB4 links.
pub const DEFAULT_TCP_SOCKBUF_BYTES: usize = 4 * 1024 * 1024;
/// Default chunk size (2 MiB) when slicing a complete buffer into `RLXSNAP2` chunks.
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;
const RLXSNAP2_FIXED_HDR_AFTER_MAGIC: usize = 36;
const COALESCE_WRITE_MAX: usize = 64 * 1024;
const DEFAULT_POOL_IO_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_MAX_IDLE_PER_PEER: usize = 4;

/// Incrementally update a 64-bit FNV-1a checksum with another slice of bytes.
#[inline]
pub fn fnv1a_64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

/// Deterministic 64-bit FNV-1a checksum for fast end-to-end wire integrity checks.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Tune a [`TcpStream`] for low-latency, high-bandwidth P/D session streaming:
/// enables `TCP_NODELAY` and requests `sockbuf_bytes` (default 4 MiB) for both
/// `SO_SNDBUF` and `SO_RCVBUF`, stepping down gracefully if the host kernel caps
/// per-socket buffers lower (e.g. `kern.ipc.maxsockbuf` on macOS).
pub fn tune_tcp_stream(stream: &TcpStream, sockbuf_bytes: usize) {
    let _ = stream.set_nodelay(true);
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let target = sockbuf_bytes.clamp(64 * 1024, i32::MAX as usize);
        let candidates = [
            target,
            target.min(2 * 1024 * 1024),
            target.min(1024 * 1024),
            target.min(512 * 1024),
        ];
        for opt in [libc::SO_SNDBUF, libc::SO_RCVBUF] {
            for &sz in &candidates {
                let val = sz as libc::c_int;
                let rc = unsafe {
                    libc::setsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        opt,
                        (&val as *const libc::c_int).cast::<libc::c_void>(),
                        std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                    )
                };
                if rc == 0 {
                    break;
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            let one: libc::c_int = 1;
            let _ = unsafe {
                libc::setsockopt(
                    fd,
                    libc::IPPROTO_TCP,
                    libc::TCP_QUICKACK,
                    (&one as *const libc::c_int).cast::<libc::c_void>(),
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                )
            };
            if let Some(us) = std::env::var("RLX_TCP_BUSY_POLL_US")
                .ok()
                .and_then(|v| v.trim().parse::<libc::c_int>().ok())
                .filter(|&us| us > 0)
            {
                const SO_BUSY_POLL_OPT: libc::c_int = 46;
                let _ = unsafe {
                    libc::setsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        SO_BUSY_POLL_OPT,
                        (&us as *const libc::c_int).cast::<libc::c_void>(),
                        std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                    )
                };
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = sockbuf_bytes;
    }
}

/// Decoded `RLXSNAP1` direct peer push frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotFrame {
    pub model_id: String,
    pub checksum: u64,
    pub payload: Vec<u8>,
}

/// Decoded `RLXACK01` peer acknowledgement frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotAck {
    /// `0` = imported successfully, non-zero = error status code.
    pub status: u8,
    /// UTF-8 JSON body (import receipt or error JSON).
    pub body: String,
}

/// Transfer metrics returned by snapshot push/pull operations.
#[derive(Debug, Clone, PartialEq)]
pub struct FabricTransferStats {
    pub bytes: usize,
    pub checksum: u64,
    pub elapsed_ms: f64,
}

impl FabricTransferStats {
    pub fn gbps(&self) -> f64 {
        if self.elapsed_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes as f64 * 8.0) / (self.elapsed_ms * 1e6)
    }
}

/// Write a single `RLXSNAP1` frame into any synchronous writer.
///
/// Wire layout (all integers little-endian):
/// `RLXSNAP1` (8B) | `model_len: u32` | `model_utf8` | `checksum: u64` | `payload_len: u64` | `payload`
pub fn write_snapshot_frame<W: Write>(
    w: &mut W,
    model_id: &str,
    payload: &[u8],
) -> io::Result<u64> {
    let mbytes = model_id.as_bytes();
    if mbytes.is_empty() || mbytes.len() > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid model_id length {}", mbytes.len()),
        ));
    }
    if payload.len() > MAX_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("snapshot payload {} exceeds cap", payload.len()),
        ));
    }
    let csum = fnv1a_64(payload);
    let mut hdr = Vec::with_capacity(8 + 4 + mbytes.len() + 8 + 8);
    hdr.extend_from_slice(RLXSNAP_MAGIC);
    hdr.extend_from_slice(&(mbytes.len() as u32).to_le_bytes());
    hdr.extend_from_slice(mbytes);
    hdr.extend_from_slice(&csum.to_le_bytes());
    hdr.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(payload)?;
    w.flush()?;
    Ok(csum)
}

/// Read and checksum-verify one `RLXSNAP1` frame from `r`.
pub fn read_snapshot_frame<R: Read>(r: &mut R) -> io::Result<SnapshotFrame> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != RLXSNAP_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad RLXSNAP1 magic: {magic:?}"),
        ));
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)?;
    let mlen = u32::from_le_bytes(u32_buf) as usize;
    if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid model_id length {mlen}"),
        ));
    }
    let mut mbuf = vec![0u8; mlen];
    r.read_exact(&mut mbuf)?;
    let model_id = String::from_utf8(mbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}")))?;

    let mut u64_buf = [0u8; 8];
    r.read_exact(&mut u64_buf)?;
    let want_csum = u64::from_le_bytes(u64_buf);
    r.read_exact(&mut u64_buf)?;
    let plen = u64::from_le_bytes(u64_buf) as usize;
    if plen > MAX_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot payload length {plen} exceeds limit"),
        ));
    }
    let mut payload = vec![0u8; plen];
    r.read_exact(&mut payload)?;
    let got_csum = fnv1a_64(&payload);
    if got_csum != want_csum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXSNAP1 checksum mismatch: want 0x{want_csum:016x}, got 0x{got_csum:016x}"),
        ));
    }
    Ok(SnapshotFrame {
        model_id,
        checksum: got_csum,
        payload,
    })
}

/// Write a single `RLXACK01` frame into `w`.
pub fn write_snapshot_ack<W: Write>(w: &mut W, ack: &SnapshotAck) -> io::Result<()> {
    let body = ack.body.as_bytes();
    let mut hdr = Vec::with_capacity(8 + 1 + 4 + body.len());
    hdr.extend_from_slice(RLXACK_MAGIC);
    hdr.push(ack.status);
    hdr.extend_from_slice(&(body.len() as u32).to_le_bytes());
    hdr.extend_from_slice(body);
    w.write_all(&hdr)?;
    w.flush()
}

/// Read a single `RLXACK01` frame from `r`.
pub fn read_snapshot_ack<R: Read>(r: &mut R) -> io::Result<SnapshotAck> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != RLXACK_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad RLXACK01 magic: {magic:?}"),
        ));
    }
    let mut st = [0u8; 1];
    r.read_exact(&mut st)?;
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)?;
    let blen = u32::from_le_bytes(u32_buf) as usize;
    if blen > 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXACK01 body length {blen} exceeds 1 MiB"),
        ));
    }
    let mut bbuf = vec![0u8; blen];
    r.read_exact(&mut bbuf)?;
    let body = String::from_utf8(bbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("ack utf8: {e}")))?;
    Ok(SnapshotAck {
        status: st[0],
        body,
    })
}

// ── RLXSNAP2: Streaming Chunked / Pipelined Layer-Overlap Protocol ──────────

/// Frame kind inside the `RLXSNAP2` streaming session protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotStreamFrameKind {
    /// Carries chunk `chunk_idx` (e.g. layers `0..L`) with a per-chunk FNV-1a checksum.
    Chunk,
    /// Final `END_OF_SESSION` commit frame carrying `total_chunks`, total byte count,
    /// and the full-session FNV-1a checksum across all concatenated chunks.
    EndOfSession,
}

/// Decoded `RLXSNAP2` streaming frame header.
///
/// Wire layout (44 fixed bytes + `model_len` bytes, all integers little-endian):
/// `RLXSNAP2` (8B) | `kind: u8` | `flags: u8` | `model_len: u16` |
/// `session_id: u64` | `chunk_idx: u32` | `total_chunks: u32` |
/// `payload_len: u64` | `checksum: u64` | `model_utf8` | `[payload if kind == CHUNK]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotChunkHeader {
    pub kind: SnapshotStreamFrameKind,
    pub flags: u8,
    pub model_id: String,
    pub session_id: u64,
    pub chunk_idx: u32,
    pub total_chunks: u32,
    pub payload_len: u64,
    pub checksum: u64,
}

/// One decoded `RLXSNAP2` frame (`Chunk` with payload or `EndOfSession` with empty payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotChunkFrame {
    pub header: SnapshotChunkHeader,
    pub payload: Vec<u8>,
}

/// Complete, integrity-verified session reassembled from `RLXSNAP2` chunks + `END_OF_SESSION`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceivedStreamSession {
    pub model_id: String,
    pub session_id: u64,
    pub total_chunks: u32,
    pub checksum: u64,
    pub payload: Vec<u8>,
}

fn validate_model_id(model_id: &str) -> io::Result<&[u8]> {
    let mbytes = model_id.as_bytes();
    if mbytes.is_empty() || mbytes.len() > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid model_id length {}", mbytes.len()),
        ));
    }
    Ok(mbytes)
}

fn encode_rlxsnap2_header(
    kind: u8,
    flags: u8,
    mbytes: &[u8],
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload_len: u64,
    checksum: u64,
) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(8 + RLXSNAP2_FIXED_HDR_AFTER_MAGIC + mbytes.len());
    hdr.extend_from_slice(RLXSNAP2_MAGIC);
    hdr.push(kind);
    hdr.push(flags);
    hdr.extend_from_slice(&(mbytes.len() as u16).to_le_bytes());
    hdr.extend_from_slice(&session_id.to_le_bytes());
    hdr.extend_from_slice(&chunk_idx.to_le_bytes());
    hdr.extend_from_slice(&total_chunks.to_le_bytes());
    hdr.extend_from_slice(&payload_len.to_le_bytes());
    hdr.extend_from_slice(&checksum.to_le_bytes());
    hdr.extend_from_slice(mbytes);
    hdr
}

/// Write one `RLXSNAP2` payload chunk frame and return its per-chunk 64-bit FNV-1a checksum
/// (`0` when `no_csum` is true). Uses `write_vectored` for large payloads to avoid copying.
pub fn write_chunk_frame_with_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload: &[u8],
    no_csum: bool,
) -> io::Result<u64> {
    let mbytes = validate_model_id(model_id)?;
    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}"),
        ));
    }
    if payload.len() > MAX_CHUNK_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "RLXSNAP2 chunk payload {} exceeds cap {MAX_CHUNK_PAYLOAD_BYTES}",
                payload.len()
            ),
        ));
    }
    let flags = if no_csum { RLXSNAP2_FLAG_NO_CSUM } else { 0 };
    let csum = if no_csum { 0 } else { fnv1a_64(payload) };
    let hdr = encode_rlxsnap2_header(
        RLXSNAP2_KIND_CHUNK,
        flags,
        mbytes,
        session_id,
        chunk_idx,
        total_chunks,
        payload.len() as u64,
        csum,
    );
    if payload.len() <= COALESCE_WRITE_MAX {
        let mut combined = Vec::with_capacity(hdr.len() + payload.len());
        combined.extend_from_slice(&hdr);
        combined.extend_from_slice(payload);
        w.write_all(&combined)?;
    } else {
        let mut h_off = 0usize;
        let mut p_off = 0usize;
        while h_off < hdr.len() || p_off < payload.len() {
            let n = if h_off < hdr.len() {
                let bufs = [
                    io::IoSlice::new(&hdr[h_off..]),
                    io::IoSlice::new(&payload[p_off..]),
                ];
                w.write_vectored(&bufs)?
            } else {
                w.write(&payload[p_off..])?
            };
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "write zero sending RLXSNAP2 chunk",
                ));
            }
            let h_rem = hdr.len() - h_off;
            if n < h_rem {
                h_off += n;
            } else {
                h_off = hdr.len();
                p_off += n - h_rem;
            }
        }
    }
    w.flush()?;
    Ok(csum)
}

/// Write one `RLXSNAP2` payload chunk frame and return its per-chunk 64-bit FNV-1a checksum.
pub fn write_chunk_frame<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    chunk_idx: u32,
    total_chunks: u32,
    payload: &[u8],
) -> io::Result<u64> {
    write_chunk_frame_with_flags(
        w,
        model_id,
        session_id,
        chunk_idx,
        total_chunks,
        payload,
        false,
    )
}

/// Write an `RLXSNAP2` `END_OF_SESSION` commit frame with explicit header flags.
pub fn write_end_of_session_frame_with_flags<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    total_chunks: u32,
    total_bytes: u64,
    session_checksum: u64,
    no_csum: bool,
) -> io::Result<()> {
    let mbytes = validate_model_id(model_id)?;
    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}"),
        ));
    }
    if total_bytes > MAX_SNAPSHOT_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RLXSNAP2 total_bytes {total_bytes} exceeds cap {MAX_SNAPSHOT_BYTES}"),
        ));
    }
    let flags = if no_csum { RLXSNAP2_FLAG_NO_CSUM } else { 0 };
    let hdr = encode_rlxsnap2_header(
        RLXSNAP2_KIND_END_OF_SESSION,
        flags,
        mbytes,
        session_id,
        total_chunks,
        total_chunks,
        total_bytes,
        session_checksum,
    );
    w.write_all(&hdr)?;
    w.flush()
}

/// Write an `RLXSNAP2` `END_OF_SESSION` commit frame carrying `total_chunks`,
/// total assembled bytes, and the full-session 64-bit FNV-1a checksum.
pub fn write_end_of_session_frame<W: Write>(
    w: &mut W,
    model_id: &str,
    session_id: u64,
    total_chunks: u32,
    total_bytes: u64,
    session_checksum: u64,
) -> io::Result<()> {
    write_end_of_session_frame_with_flags(
        w,
        model_id,
        session_id,
        total_chunks,
        total_bytes,
        session_checksum,
        false,
    )
}

/// Read and checksum-verify one `RLXSNAP2` frame after its leading 8-byte
/// `RLXSNAP2` magic has already been consumed.
pub fn read_chunk_frame_after_magic<R: Read>(r: &mut R) -> io::Result<SnapshotChunkFrame> {
    let mut fixed = [0u8; RLXSNAP2_FIXED_HDR_AFTER_MAGIC];
    r.read_exact(&mut fixed)?;
    let kind = match fixed[0] {
        RLXSNAP2_KIND_CHUNK => SnapshotStreamFrameKind::Chunk,
        RLXSNAP2_KIND_END_OF_SESSION => SnapshotStreamFrameKind::EndOfSession,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown RLXSNAP2 frame kind 0x{other:02x}"),
            ));
        }
    };
    let flags = fixed[1];
    if flags & !RLXSNAP2_FLAG_NO_CSUM != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported RLXSNAP2 header flags 0x{flags:02x}"),
        ));
    }
    let no_csum = (flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
    let mlen = u16::from_le_bytes([fixed[2], fixed[3]]) as usize;
    if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid RLXSNAP2 model_id length {mlen}"),
        ));
    }
    let session_id = u64::from_le_bytes(fixed[4..12].try_into().unwrap());
    let chunk_idx = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
    let total_chunks = u32::from_le_bytes(fixed[16..20].try_into().unwrap());
    let payload_len = u64::from_le_bytes(fixed[20..28].try_into().unwrap());
    let checksum = u64::from_le_bytes(fixed[28..36].try_into().unwrap());

    if total_chunks > MAX_STREAM_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("RLXSNAP2 total_chunks {total_chunks} exceeds limit {MAX_STREAM_CHUNKS}"),
        ));
    }

    let mut mbuf = vec![0u8; mlen];
    r.read_exact(&mut mbuf)?;
    let model_id = String::from_utf8(mbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}")))?;

    let payload = match kind {
        SnapshotStreamFrameKind::Chunk => {
            let plen = usize::try_from(payload_len).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("RLXSNAP2 chunk payload length {payload_len} overflows usize"),
                )
            })?;
            if plen > MAX_CHUNK_PAYLOAD_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "RLXSNAP2 chunk payload length {plen} exceeds limit {MAX_CHUNK_PAYLOAD_BYTES}"
                    ),
                ));
            }
            let mut buf = vec![0u8; plen];
            r.read_exact(&mut buf)?;
            if !no_csum {
                let got = fnv1a_64(&buf);
                if got != checksum {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 chunk {chunk_idx} checksum mismatch: want 0x{checksum:016x}, got 0x{got:016x}"
                        ),
                    ));
                }
            }
            buf
        }
        SnapshotStreamFrameKind::EndOfSession => {
            if payload_len > MAX_SNAPSHOT_BYTES as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "RLXSNAP2 END_OF_SESSION payload_len {payload_len} exceeds limit {MAX_SNAPSHOT_BYTES}"
                    ),
                ));
            }
            Vec::new()
        }
    };

    Ok(SnapshotChunkFrame {
        header: SnapshotChunkHeader {
            kind,
            flags,
            model_id,
            session_id,
            chunk_idx,
            total_chunks,
            payload_len,
            checksum,
        },
        payload,
    })
}

/// Read and verify one `RLXSNAP2` frame including its leading 8-byte `RLXSNAP2` magic.
pub fn read_chunk_frame<R: Read>(r: &mut R) -> io::Result<SnapshotChunkFrame> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != RLXSNAP2_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad RLXSNAP2 magic: {magic:?}"),
        ));
    }
    read_chunk_frame_after_magic(r)
}

/// Pipelined streaming sender for `RLXSNAP2` session snapshots.
///
/// Designed so layer-by-layer prefill can call [`Self::send_chunk`] after each
/// layer group completes — overlapping network transmission over 10GbE / TB4 /
/// RDMA with downstream layer computation — then commit with [`Self::finish`] or
/// [`Self::finish_and_read_ack`].
pub struct ChunkedSnapshotSender<W: Write> {
    writer: W,
    model_id: String,
    session_id: u64,
    total_chunks_hint: u32,
    next_chunk_idx: u32,
    total_bytes: u64,
    running_checksum: u64,
    no_csum: bool,
    started_at: Instant,
}

impl<W: Write> ChunkedSnapshotSender<W> {
    /// Create a new streaming sender (checksum enabled by default for backward compatibility;
    /// call [`Self::with_no_csum`] or pass `snap_skip_csum_default()` on fast LAN/TB4 links).
    pub fn new(
        writer: W,
        model_id: impl Into<String>,
        session_id: u64,
        total_chunks_hint: u32,
    ) -> io::Result<Self> {
        let model_id = model_id.into();
        let _ = validate_model_id(&model_id)?;
        if total_chunks_hint > MAX_STREAM_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 total_chunks_hint {total_chunks_hint} exceeds cap {MAX_STREAM_CHUNKS}"
                ),
            ));
        }
        Ok(Self {
            writer,
            model_id,
            session_id,
            total_chunks_hint,
            next_chunk_idx: 0,
            total_bytes: 0,
            running_checksum: FNV1A_64_OFFSET_BASIS,
            no_csum: false,
            started_at: Instant::now(),
        })
    }

    /// Enable or disable software FNV-1a checksumming (`RLXSNAP2_FLAG_NO_CSUM`).
    pub fn with_no_csum(mut self, no_csum: bool) -> Self {
        self.no_csum = no_csum;
        if no_csum {
            self.running_checksum = 0;
        }
        self
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn chunks_sent(&self) -> u32 {
        self.next_chunk_idx
    }

    pub fn bytes_sent(&self) -> u64 {
        self.total_bytes
    }

    pub fn session_checksum(&self) -> u64 {
        self.running_checksum
    }

    /// Push the next ordered chunk immediately onto the wire and update the
    /// running full-session FNV-1a checksum.
    pub fn send_chunk(&mut self, payload: &[u8]) -> io::Result<u64> {
        if self.next_chunk_idx >= MAX_STREAM_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("RLXSNAP2 chunk count exceeds cap {MAX_STREAM_CHUNKS}"),
            ));
        }
        if self.total_chunks_hint > 0 && self.next_chunk_idx >= self.total_chunks_hint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 chunk_idx {} exceeds declared total_chunks_hint {}",
                    self.next_chunk_idx, self.total_chunks_hint
                ),
            ));
        }
        let next_total = self
            .total_bytes
            .checked_add(payload.len() as u64)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "RLXSNAP2 total_bytes overflow")
            })?;
        if next_total > MAX_SNAPSHOT_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("RLXSNAP2 total session size {next_total} exceeds cap {MAX_SNAPSHOT_BYTES}"),
            ));
        }
        let chunk_csum = write_chunk_frame_with_flags(
            &mut self.writer,
            &self.model_id,
            self.session_id,
            self.next_chunk_idx,
            self.total_chunks_hint,
            payload,
            self.no_csum,
        )?;
        if !self.no_csum {
            self.running_checksum = fnv1a_64_update(self.running_checksum, payload);
        }
        self.total_bytes = next_total;
        self.next_chunk_idx += 1;
        Ok(chunk_csum)
    }

    /// Convenience helper: split `full_payload` into `chunk_size` pieces and stream
    /// each chunk in order.
    pub fn send_sliced(&mut self, full_payload: &[u8], chunk_size: usize) -> io::Result<u32> {
        if chunk_size == 0 || chunk_size > MAX_CHUNK_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid RLXSNAP2 chunk_size {chunk_size}"),
            ));
        }
        for slice in full_payload.chunks(chunk_size) {
            self.send_chunk(slice)?;
        }
        Ok(self.next_chunk_idx)
    }

    /// Emit the final `END_OF_SESSION` commit frame and return the underlying
    /// writer (so pooled TCP connections can be kept alive) plus transfer stats.
    pub fn finish(mut self) -> io::Result<(W, FabricTransferStats)> {
        if self.total_chunks_hint > 0 && self.next_chunk_idx != self.total_chunks_hint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RLXSNAP2 sent {} chunks, expected total_chunks_hint {}",
                    self.next_chunk_idx, self.total_chunks_hint
                ),
            ));
        }
        write_end_of_session_frame_with_flags(
            &mut self.writer,
            &self.model_id,
            self.session_id,
            self.next_chunk_idx,
            self.total_bytes,
            self.running_checksum,
            self.no_csum,
        )?;
        let stats = FabricTransferStats {
            bytes: self.total_bytes as usize,
            checksum: self.running_checksum,
            elapsed_ms: self.started_at.elapsed().as_secs_f64() * 1e3,
        };
        Ok((self.writer, stats))
    }

    /// Emit `END_OF_SESSION`, read the peer's `RLXACK01` confirmation, and return
    /// the keep-alive stream + ack + end-to-end transfer stats.
    pub fn finish_and_read_ack(self) -> io::Result<(W, SnapshotAck, FabricTransferStats)>
    where
        W: Read,
    {
        let started_at = self.started_at;
        let (mut stream, mut stats) = self.finish()?;
        let ack = read_snapshot_ack(&mut stream)?;
        stats.elapsed_ms = started_at.elapsed().as_secs_f64() * 1e3;
        Ok((stream, ack, stats))
    }
}

/// Stateful streaming receiver for `RLXSNAP2` sessions.
///
/// Validates chunk order, `session_id` / `model_id` affinity, per-chunk FNV-1a
/// checksums, and the final `END_OF_SESSION` total-length + full-session FNV-1a
/// commit checksum before yielding a [`ReceivedStreamSession`].
#[derive(Debug)]
pub struct ChunkedSnapshotReceiver {
    started: bool,
    model_id: String,
    session_id: u64,
    expected_total_chunks: Option<u32>,
    next_chunk_idx: u32,
    running_checksum: u64,
    assembled: Vec<u8>,
}

impl Default for ChunkedSnapshotReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedSnapshotReceiver {
    pub fn new() -> Self {
        Self {
            started: false,
            model_id: String::new(),
            session_id: 0,
            expected_total_chunks: None,
            next_chunk_idx: 0,
            running_checksum: FNV1A_64_OFFSET_BASIS,
            assembled: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.started = false;
        self.model_id.clear();
        self.session_id = 0;
        self.expected_total_chunks = None;
        self.next_chunk_idx = 0;
        self.running_checksum = FNV1A_64_OFFSET_BASIS;
        self.assembled.clear();
    }

    /// Feed one decoded [`SnapshotChunkFrame`] into the assembler.
    ///
    /// Returns `Ok(None)` on intermediate chunks and
    /// `Ok(Some(ReceivedStreamSession))` once `END_OF_SESSION` passes all checks.
    pub fn feed_frame(
        &mut self,
        frame: SnapshotChunkFrame,
    ) -> io::Result<Option<ReceivedStreamSession>> {
        let hdr = frame.header;
        if hdr.flags & !RLXSNAP2_FLAG_NO_CSUM != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported RLXSNAP2 header flags 0x{:02x}", hdr.flags),
            ));
        }
        let no_csum = (hdr.flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
        match hdr.kind {
            SnapshotStreamFrameKind::Chunk => {
                if !self.started {
                    self.started = true;
                    self.model_id = hdr.model_id;
                    self.session_id = hdr.session_id;
                    if hdr.total_chunks > 0 {
                        self.expected_total_chunks = Some(hdr.total_chunks);
                    }
                } else {
                    if hdr.session_id != self.session_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 session_id mismatch: active {}, got {}",
                                self.session_id, hdr.session_id
                            ),
                        ));
                    }
                    if hdr.model_id != self.model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 model_id mismatch: active {:?}, got {:?}",
                                self.model_id, hdr.model_id
                            ),
                        ));
                    }
                    if hdr.total_chunks > 0 {
                        if let Some(exp) = self.expected_total_chunks
                            && exp != hdr.total_chunks
                        {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "RLXSNAP2 total_chunks mismatch: active {exp}, got {}",
                                    hdr.total_chunks
                                ),
                            ));
                        }
                        self.expected_total_chunks = Some(hdr.total_chunks);
                    }
                }
                if hdr.chunk_idx != self.next_chunk_idx {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 out-of-order chunk_idx: expected {}, got {}",
                            self.next_chunk_idx, hdr.chunk_idx
                        ),
                    ));
                }
                if let Some(exp) = self.expected_total_chunks
                    && hdr.chunk_idx >= exp
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("RLXSNAP2 chunk_idx {} >= total_chunks {exp}", hdr.chunk_idx),
                    ));
                }
                if self.next_chunk_idx >= MAX_STREAM_CHUNKS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("RLXSNAP2 chunk count exceeds limit {MAX_STREAM_CHUNKS}"),
                    ));
                }
                if frame.payload.len() as u64 != hdr.payload_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 chunk {} length mismatch: header {}, actual {}",
                            hdr.chunk_idx,
                            hdr.payload_len,
                            frame.payload.len()
                        ),
                    ));
                }
                if !no_csum {
                    let got_csum = fnv1a_64(&frame.payload);
                    if got_csum != hdr.checksum {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 chunk {} checksum mismatch: want 0x{:016x}, got 0x{got_csum:016x}",
                                hdr.chunk_idx, hdr.checksum
                            ),
                        ));
                    }
                }
                let next_len = self
                    .assembled
                    .len()
                    .checked_add(frame.payload.len())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 assembled size overflow",
                        )
                    })?;
                if next_len > MAX_SNAPSHOT_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 assembled session size {next_len} exceeds limit {MAX_SNAPSHOT_BYTES}"
                        ),
                    ));
                }
                if !no_csum {
                    self.running_checksum = fnv1a_64_update(self.running_checksum, &frame.payload);
                } else {
                    self.running_checksum = 0;
                }
                self.assembled.extend_from_slice(&frame.payload);
                self.next_chunk_idx += 1;
                Ok(None)
            }
            SnapshotStreamFrameKind::EndOfSession => {
                if !self.started {
                    if hdr.total_chunks != 0 || hdr.payload_len != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION arrived before chunks (declared total_chunks={}, payload_len={})",
                                hdr.total_chunks, hdr.payload_len
                            ),
                        ));
                    }
                    self.model_id = hdr.model_id;
                    self.session_id = hdr.session_id;
                } else {
                    if hdr.session_id != self.session_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION session_id mismatch: active {}, got {}",
                                self.session_id, hdr.session_id
                            ),
                        ));
                    }
                    if hdr.model_id != self.model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION model_id mismatch: active {:?}, got {:?}",
                                self.model_id, hdr.model_id
                            ),
                        ));
                    }
                    if let Some(exp) = self.expected_total_chunks
                        && exp != hdr.total_chunks
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "RLXSNAP2 END_OF_SESSION total_chunks mismatch: declared {exp}, commit {}",
                                hdr.total_chunks
                            ),
                        ));
                    }
                }
                if hdr.total_chunks != self.next_chunk_idx {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION chunk count mismatch: received {}, commit {}",
                            self.next_chunk_idx, hdr.total_chunks
                        ),
                    ));
                }
                if hdr.payload_len != self.assembled.len() as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION byte length mismatch: received {}, commit {}",
                            self.assembled.len(),
                            hdr.payload_len
                        ),
                    ));
                }
                if !no_csum && hdr.checksum != self.running_checksum {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "RLXSNAP2 END_OF_SESSION session checksum mismatch: want 0x{:016x}, got 0x{:016x}",
                            hdr.checksum, self.running_checksum
                        ),
                    ));
                }
                let session = ReceivedStreamSession {
                    model_id: std::mem::take(&mut self.model_id),
                    session_id: self.session_id,
                    total_chunks: self.next_chunk_idx,
                    checksum: self.running_checksum,
                    payload: std::mem::take(&mut self.assembled),
                };
                self.reset();
                Ok(Some(session))
            }
        }
    }

    /// Zero-copy streaming receive directly into a caller-owned reusable `out` buffer
    /// (avoids per-chunk `Vec<u8>` allocs and `extend_from_slice` copies).
    /// Returns `(model_id, session_id, total_chunks, checksum, total_bytes, stats)`.
    pub fn receive_from_into<R: Read>(
        r: &mut R,
        first_magic_consumed: bool,
        out: &mut Vec<u8>,
    ) -> io::Result<(String, u64, u32, u64, usize, FabricTransferStats)> {
        let t0 = Instant::now();
        let mut first = first_magic_consumed;
        let mut started = false;
        let mut model_id = String::new();
        let mut session_id = 0u64;
        let mut expected_total_chunks: Option<u32> = None;
        let mut next_chunk_idx = 0u32;
        let mut running_checksum = FNV1A_64_OFFSET_BASIS;
        let mut pos = 0usize;
        let mut mbuf = Vec::with_capacity(64);
        loop {
            if first {
                first = false;
            } else {
                let mut magic = [0u8; 8];
                r.read_exact(&mut magic)?;
                if &magic != RLXSNAP2_MAGIC {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("bad RLXSNAP2 magic: {magic:?}"),
                    ));
                }
            }
            let mut fixed = [0u8; RLXSNAP2_FIXED_HDR_AFTER_MAGIC];
            r.read_exact(&mut fixed)?;
            let kind = match fixed[0] {
                RLXSNAP2_KIND_CHUNK => SnapshotStreamFrameKind::Chunk,
                RLXSNAP2_KIND_END_OF_SESSION => SnapshotStreamFrameKind::EndOfSession,
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown RLXSNAP2 frame kind 0x{other:02x}"),
                    ));
                }
            };
            let flags = fixed[1];
            if flags & !RLXSNAP2_FLAG_NO_CSUM != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported RLXSNAP2 header flags 0x{flags:02x}"),
                ));
            }
            let no_csum = (flags & RLXSNAP2_FLAG_NO_CSUM) != 0;
            let mlen = u16::from_le_bytes([fixed[2], fixed[3]]) as usize;
            if mlen == 0 || mlen > MAX_MODEL_ID_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid RLXSNAP2 model_id length {mlen}"),
                ));
            }
            let sid = u64::from_le_bytes(fixed[4..12].try_into().unwrap());
            let chunk_idx = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
            let total_chunks = u32::from_le_bytes(fixed[16..20].try_into().unwrap());
            let payload_len = u64::from_le_bytes(fixed[20..28].try_into().unwrap());
            let checksum = u64::from_le_bytes(fixed[28..36].try_into().unwrap());
            if total_chunks > MAX_STREAM_CHUNKS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("RLXSNAP2 total_chunks {total_chunks} exceeds limit {MAX_STREAM_CHUNKS}"),
                ));
            }
            mbuf.resize(mlen, 0);
            r.read_exact(&mut mbuf)?;
            let frame_model = std::str::from_utf8(&mbuf).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("model_id utf8: {e}"))
            })?;
            match kind {
                SnapshotStreamFrameKind::Chunk => {
                    let plen = usize::try_from(payload_len).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "RLXSNAP2 chunk len overflow")
                    })?;
                    if plen > MAX_CHUNK_PAYLOAD_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("RLXSNAP2 chunk len {plen} exceeds cap"),
                        ));
                    }
                    if !started {
                        started = true;
                        model_id.clear();
                        model_id.push_str(frame_model);
                        session_id = sid;
                        if total_chunks > 0 {
                            expected_total_chunks = Some(total_chunks);
                        }
                        if no_csum {
                            running_checksum = 0;
                        }
                    } else if sid != session_id || frame_model != model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 session/model mismatch mid-stream",
                        ));
                    }
                    if chunk_idx != next_chunk_idx {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("RLXSNAP2 out-of-order chunk {chunk_idx} != {next_chunk_idx}"),
                        ));
                    }
                    let next_pos = pos.checked_add(plen).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "RLXSNAP2 size overflow")
                    })?;
                    if next_pos > MAX_SNAPSHOT_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 assembled session exceeds limit",
                        ));
                    }
                    if out.len() < next_pos {
                        out.resize(next_pos, 0);
                    }
                    r.read_exact(&mut out[pos..next_pos])?;
                    if !no_csum {
                        let got = fnv1a_64(&out[pos..next_pos]);
                        if got != checksum {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("RLXSNAP2 chunk {chunk_idx} checksum mismatch"),
                            ));
                        }
                        running_checksum = fnv1a_64_update(running_checksum, &out[pos..next_pos]);
                    }
                    pos = next_pos;
                    next_chunk_idx += 1;
                }
                SnapshotStreamFrameKind::EndOfSession => {
                    if !started {
                        if total_chunks != 0 || payload_len != 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "RLXSNAP2 END_OF_SESSION before chunks",
                            ));
                        }
                        model_id.push_str(frame_model);
                        session_id = sid;
                    } else if sid != session_id || frame_model != model_id {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION session/model mismatch",
                        ));
                    }
                    if let Some(exp) = expected_total_chunks
                        && exp != total_chunks
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION total_chunks mismatch",
                        ));
                    }
                    if total_chunks != next_chunk_idx || payload_len != pos as u64 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION count/bytes mismatch",
                        ));
                    }
                    if !no_csum && checksum != running_checksum {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "RLXSNAP2 END_OF_SESSION checksum mismatch",
                        ));
                    }
                    let csum_out = if no_csum { 0 } else { running_checksum };
                    let stats = FabricTransferStats {
                        bytes: pos,
                        checksum: csum_out,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    };
                    return Ok((model_id, session_id, next_chunk_idx, csum_out, pos, stats));
                }
            }
        }
    }

    /// Read a complete `RLXSNAP2` streaming session from `r` (starting at the
    /// first frame's 8-byte `RLXSNAP2` magic).
    pub fn receive_from<R: Read>(
        r: &mut R,
    ) -> io::Result<(ReceivedStreamSession, FabricTransferStats)> {
        let t0 = Instant::now();
        let mut rx = Self::new();
        loop {
            let frame = read_chunk_frame(r)?;
            if let Some(session) = rx.feed_frame(frame)? {
                let stats = FabricTransferStats {
                    bytes: session.payload.len(),
                    checksum: session.checksum,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                };
                return Ok((session, stats));
            }
        }
    }

    /// Read a complete `RLXSNAP2` streaming session when the caller has already
    /// consumed the first frame's 8-byte `RLXSNAP2` magic (auto-detect servers).
    pub fn receive_from_after_first_magic<R: Read>(
        r: &mut R,
    ) -> io::Result<(ReceivedStreamSession, FabricTransferStats)> {
        let t0 = Instant::now();
        let mut rx = Self::new();
        let mut first = true;
        loop {
            let frame = if first {
                first = false;
                read_chunk_frame_after_magic(r)?
            } else {
                read_chunk_frame(r)?
            };
            if let Some(session) = rx.feed_frame(frame)? {
                let stats = FabricTransferStats {
                    bytes: session.payload.len(),
                    checksum: session.checksum,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                };
                return Ok((session, stats));
            }
        }
    }
}

/// Persistent keep-alive `TcpStream` pool tuned with `TCP_NODELAY` and 4 MiB
/// `SO_SNDBUF`/`SO_RCVBUF` for 0-RTT `RLXSNAP1` and `RLXSNAP2` peer pushes.
pub struct SessionTcpPool {
    idle: Mutex<HashMap<String, Vec<TcpStream>>>,
    sockbuf_bytes: usize,
    io_timeout: Duration,
    max_idle_per_peer: usize,
}

impl Default for SessionTcpPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionTcpPool {
    pub fn new() -> Self {
        Self::with_sockbuf(DEFAULT_TCP_SOCKBUF_BYTES)
    }

    pub fn with_sockbuf(sockbuf_bytes: usize) -> Self {
        Self {
            idle: Mutex::new(HashMap::new()),
            sockbuf_bytes,
            io_timeout: DEFAULT_POOL_IO_TIMEOUT,
            max_idle_per_peer: DEFAULT_MAX_IDLE_PER_PEER,
        }
    }

    pub fn sockbuf_bytes(&self) -> usize {
        self.sockbuf_bytes
    }

    pub fn idle_count(&self, host_port: &str) -> usize {
        self.idle
            .lock()
            .unwrap()
            .get(host_port)
            .map_or(0, Vec::len)
    }

    fn pop_cached(&self, host_port: &str) -> Option<TcpStream> {
        self.idle
            .lock()
            .unwrap()
            .get_mut(host_port)
            .and_then(Vec::pop)
    }

    fn connect_tuned(&self, host_port: &str) -> io::Result<TcpStream> {
        let stream = TcpStream::connect(host_port)?;
        tune_tcp_stream(&stream, self.sockbuf_bytes);
        let _ = stream.set_read_timeout(Some(self.io_timeout));
        let _ = stream.set_write_timeout(Some(self.io_timeout));
        Ok(stream)
    }

    /// Borrow an idle persistent connection for `host_port`, or dial and tune a
    /// fresh `TCP_NODELAY` + 4 MiB `SO_SNDBUF`/`SO_RCVBUF` stream.
    pub fn checkout(&self, host_port: &str) -> io::Result<TcpStream> {
        if let Some(stream) = self.pop_cached(host_port) {
            return Ok(stream);
        }
        self.connect_tuned(host_port)
    }

    /// Return a healthy keep-alive stream to the pool for 0-RTT reuse.
    pub fn checkin(&self, host_port: &str, stream: TcpStream) {
        let mut map = self.idle.lock().unwrap();
        let bucket = map.entry(host_port.to_string()).or_default();
        if bucket.len() < self.max_idle_per_peer {
            bucket.push(stream);
        }
    }

    /// Push a single-frame `RLXSNAP1` snapshot over a pooled persistent TCP stream.
    pub fn push_rlxsnap1(
        &self,
        host_port: &str,
        model_id: &str,
        payload: &[u8],
    ) -> io::Result<(SnapshotAck, FabricTransferStats)> {
        if let Some(mut cached) = self.pop_cached(host_port) {
            let t0 = Instant::now();
            if let Ok(csum) = write_snapshot_frame(&mut cached, model_id, payload)
                && let Ok(ack) = read_snapshot_ack(&mut cached)
            {
                let stats = FabricTransferStats {
                    bytes: payload.len(),
                    checksum: csum,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                };
                self.checkin(host_port, cached);
                return Ok((ack, stats));
            }
        }
        let mut stream = self.connect_tuned(host_port)?;
        let t0 = Instant::now();
        let csum = write_snapshot_frame(&mut stream, model_id, payload)?;
        let ack = read_snapshot_ack(&mut stream)?;
        let stats = FabricTransferStats {
            bytes: payload.len(),
            checksum: csum,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        self.checkin(host_port, stream);
        Ok((ack, stats))
    }

    /// Stream an `RLXSNAP2` chunked snapshot (`chunk_size` slices + `END_OF_SESSION`)
    /// over a pooled persistent TCP stream and await `RLXACK01`.
    pub fn push_rlxsnap2(
        &self,
        host_port: &str,
        model_id: &str,
        session_id: u64,
        payload: &[u8],
        chunk_size: usize,
    ) -> io::Result<(SnapshotAck, FabricTransferStats)> {
        if chunk_size == 0 || chunk_size > MAX_CHUNK_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid RLXSNAP2 chunk_size {chunk_size}"),
            ));
        }
        let total_chunks = if payload.is_empty() {
            0
        } else {
            u32::try_from(payload.len().div_ceil(chunk_size)).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "RLXSNAP2 chunk count overflows u32",
                )
            })?
        };
        let _ = validate_model_id(model_id)?;
        if total_chunks > MAX_STREAM_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("RLXSNAP2 total_chunks {total_chunks} exceeds cap {MAX_STREAM_CHUNKS}"),
            ));
        }
        if let Some(cached) = self.pop_cached(host_port)
            && let Ok(mut sender) =
                ChunkedSnapshotSender::new(cached, model_id, session_id, total_chunks)
            && sender.send_sliced(payload, chunk_size).is_ok()
            && let Ok((stream, ack, stats)) = sender.finish_and_read_ack()
        {
            self.checkin(host_port, stream);
            return Ok((ack, stats));
        }
        let stream = self.connect_tuned(host_port)?;
        let mut sender = ChunkedSnapshotSender::new(stream, model_id, session_id, total_chunks)?;
        sender.send_sliced(payload, chunk_size)?;
        let (stream, ack, stats) = sender.finish_and_read_ack()?;
        self.checkin(host_port, stream);
        Ok((ack, stats))
    }
}

/// Push a framed `RLXSNAP1` session snapshot to `dst_rank` over any [`Transport`]
/// (`TcpTransport`, `ThunderboltTransport`, `RdmaTransport`, etc.) and await the
/// peer's `RLXACK01` confirmation.
pub fn push_snapshot_transport(
    transport: &dyn Transport,
    dst_rank: u32,
    model_id: &str,
    payload: &[u8],
) -> Result<(SnapshotAck, FabricTransferStats), CollectiveError> {
    let t0 = Instant::now();
    let mut buf = Vec::with_capacity(32 + model_id.len() + payload.len());
    let csum = write_snapshot_frame(&mut buf, model_id, payload).map_err(|e| {
        CollectiveError::TransportError {
            reason: format!("encode RLXSNAP1 frame: {e}"),
        }
    })?;
    transport.send_bytes(dst_rank, SESSION_FABRIC_TAG_BASE, &buf)?;
    let ack_bytes = transport.recv_bytes(dst_rank, SESSION_FABRIC_TAG_BASE + 1)?;
    let mut cur = io::Cursor::new(ack_bytes);
    let ack = read_snapshot_ack(&mut cur).map_err(|e| CollectiveError::TransportError {
        reason: format!("decode RLXACK01 frame: {e}"),
    })?;
    Ok((
        ack,
        FabricTransferStats {
            bytes: payload.len(),
            checksum: csum,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    ))
}

/// Receive one framed `RLXSNAP1` session snapshot from `src_rank` over `transport`,
/// run `on_import(&model_id, &payload)` to restore it, and send back `RLXACK01`.
pub fn pull_snapshot_transport<F>(
    transport: &dyn Transport,
    src_rank: u32,
    on_import: F,
) -> Result<(SnapshotFrame, FabricTransferStats), CollectiveError>
where
    F: FnOnce(&str, &[u8]) -> Result<String, String>,
{
    let t0 = Instant::now();
    let raw = transport.recv_bytes(src_rank, SESSION_FABRIC_TAG_BASE)?;
    let mut cur = io::Cursor::new(raw);
    let frame = read_snapshot_frame(&mut cur).map_err(|e| CollectiveError::TransportError {
        reason: format!("decode RLXSNAP1 frame: {e}"),
    })?;
    let ack = match on_import(&frame.model_id, &frame.payload) {
        Ok(body) => SnapshotAck { status: 0, body },
        Err(err) => SnapshotAck {
            status: 1,
            body: err,
        },
    };
    let mut ack_buf = Vec::with_capacity(16 + ack.body.len());
    write_snapshot_ack(&mut ack_buf, &ack).map_err(|e| CollectiveError::TransportError {
        reason: format!("encode RLXACK01 frame: {e}"),
    })?;
    transport.send_bytes(src_rank, SESSION_FABRIC_TAG_BASE + 1, &ack_buf)?;
    let stats = FabricTransferStats {
        bytes: frame.payload.len(),
        checksum: frame.checksum,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    Ok((frame, stats))
}

/// Push an `RLXSNAP2` chunked streaming session to `dst_rank` over any [`Transport`]
/// (`TcpTransport`, `ThunderboltTransport`, `RdmaTransport`, etc.), sending each
/// chunk as its own framed message followed by `END_OF_SESSION`, and await `RLXACK01`.
pub fn push_snapshot_chunked_transport(
    transport: &dyn Transport,
    dst_rank: u32,
    model_id: &str,
    session_id: u64,
    payload: &[u8],
    chunk_size: usize,
) -> Result<(SnapshotAck, FabricTransferStats), CollectiveError> {
    if chunk_size == 0 || chunk_size > MAX_CHUNK_PAYLOAD_BYTES {
        return Err(CollectiveError::TransportError {
            reason: format!("invalid RLXSNAP2 chunk_size {chunk_size}"),
        });
    }
    let t0 = Instant::now();
    let total_chunks = if payload.is_empty() {
        0u32
    } else {
        u32::try_from(payload.len().div_ceil(chunk_size)).map_err(|_| {
            CollectiveError::TransportError {
                reason: "RLXSNAP2 chunk count overflows u32".to_string(),
            }
        })?
    };
    let mut running_csum = FNV1A_64_OFFSET_BASIS;
    for (idx, chunk) in payload.chunks(chunk_size).enumerate() {
        let mut frame_buf = Vec::with_capacity(64 + model_id.len() + chunk.len());
        write_chunk_frame(
            &mut frame_buf,
            model_id,
            session_id,
            idx as u32,
            total_chunks,
            chunk,
        )
        .map_err(|e| CollectiveError::TransportError {
            reason: format!("encode RLXSNAP2 chunk {idx}: {e}"),
        })?;
        running_csum = fnv1a_64_update(running_csum, chunk);
        transport.send_bytes(dst_rank, SESSION_FABRIC_STREAM_TAG_BASE, &frame_buf)?;
    }
    let mut eos_buf = Vec::with_capacity(64 + model_id.len());
    write_end_of_session_frame(
        &mut eos_buf,
        model_id,
        session_id,
        total_chunks,
        payload.len() as u64,
        running_csum,
    )
    .map_err(|e| CollectiveError::TransportError {
        reason: format!("encode RLXSNAP2 END_OF_SESSION: {e}"),
    })?;
    transport.send_bytes(dst_rank, SESSION_FABRIC_STREAM_TAG_BASE, &eos_buf)?;

    let ack_bytes = transport.recv_bytes(dst_rank, SESSION_FABRIC_STREAM_TAG_BASE + 1)?;
    let mut cur = io::Cursor::new(ack_bytes);
    let ack = read_snapshot_ack(&mut cur).map_err(|e| CollectiveError::TransportError {
        reason: format!("decode RLXACK01 frame: {e}"),
    })?;
    Ok((
        ack,
        FabricTransferStats {
            bytes: payload.len(),
            checksum: running_csum,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    ))
}

/// Receive an `RLXSNAP2` chunked streaming session from `src_rank` over `transport`,
/// assemble and checksum-verify all chunks through `END_OF_SESSION`, run
/// `on_import(&model_id, &payload)`, and reply with `RLXACK01`.
pub fn pull_snapshot_chunked_transport<F>(
    transport: &dyn Transport,
    src_rank: u32,
    on_import: F,
) -> Result<(ReceivedStreamSession, FabricTransferStats), CollectiveError>
where
    F: FnOnce(&str, &[u8]) -> Result<String, String>,
{
    let t0 = Instant::now();
    let mut rx = ChunkedSnapshotReceiver::new();
    let session = loop {
        let raw = transport.recv_bytes(src_rank, SESSION_FABRIC_STREAM_TAG_BASE)?;
        let mut cur = io::Cursor::new(raw);
        let frame = read_chunk_frame(&mut cur).map_err(|e| CollectiveError::TransportError {
            reason: format!("decode RLXSNAP2 frame: {e}"),
        })?;
        if let Some(done) = rx
            .feed_frame(frame)
            .map_err(|e| CollectiveError::TransportError {
                reason: format!("assemble RLXSNAP2 session: {e}"),
            })?
        {
            break done;
        }
    };
    let ack = match on_import(&session.model_id, &session.payload) {
        Ok(body) => SnapshotAck { status: 0, body },
        Err(err) => SnapshotAck {
            status: 1,
            body: err,
        },
    };
    let mut ack_buf = Vec::with_capacity(16 + ack.body.len());
    write_snapshot_ack(&mut ack_buf, &ack).map_err(|e| CollectiveError::TransportError {
        reason: format!("encode RLXACK01 frame: {e}"),
    })?;
    transport.send_bytes(src_rank, SESSION_FABRIC_STREAM_TAG_BASE + 1, &ack_buf)?;
    let stats = FabricTransferStats {
        bytes: session.payload.len(),
        checksum: session.checksum,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    Ok((session, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_driver::rdma_transport::{InMemoryRdmaFabric, RdmaTransport};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn rlxsnap1_frame_and_ack_roundtrip_and_corruption_detection() {
        let payload: Vec<u8> = (0..65_537).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
        let mut wire = Vec::new();
        let csum = write_snapshot_frame(&mut wire, "qwen4", &payload).expect("write frame");

        let mut cur = io::Cursor::new(&wire);
        let decoded = read_snapshot_frame(&mut cur).expect("read frame");
        assert_eq!(decoded.model_id, "qwen4");
        assert_eq!(decoded.checksum, csum);
        assert_eq!(decoded.payload, payload);

        // Flip a payload bit -> checksum mismatch must reject.
        let mut corrupt = wire.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x01;
        let err = read_snapshot_frame(&mut io::Cursor::new(&corrupt)).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"), "{err}");

        // Bad magic must reject.
        let mut bad_magic = wire;
        bad_magic[0] = b'X';
        assert!(read_snapshot_frame(&mut io::Cursor::new(&bad_magic)).is_err());

        // Ack roundtrip.
        let ack = SnapshotAck {
            status: 0,
            body: r#"{"past_len":1364}"#.to_string(),
        };
        let mut abuf = Vec::new();
        write_snapshot_ack(&mut abuf, &ack).expect("write ack");
        let got_ack = read_snapshot_ack(&mut io::Cursor::new(&abuf)).expect("read ack");
        assert_eq!(got_ack, ack);
    }

    #[test]
    fn transport_push_and_pull_over_in_memory_rdma_rc_and_uc() {
        for rc_mode in [true, false] {
            let fabric = InMemoryRdmaFabric::create_mesh(2, 65_536, 4096, rc_mode);
            let t0 = Arc::new(
                RdmaTransport::from_channels(0, 2, fabric.rank_heap(0), fabric.channels_for(0))
                    .unwrap(),
            );
            let t1 = Arc::new(
                RdmaTransport::from_channels(1, 2, fabric.rank_heap(1), fabric.channels_for(1))
                    .unwrap(),
            );
            let payload: Vec<u8> = (0..131_072).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
            let expected = payload.clone();

            let recv_t = Arc::clone(&t1);
            let rx = thread::spawn(move || {
                pull_snapshot_transport(&*recv_t, 0, |model, bytes| {
                    assert_eq!(model, "qwen4");
                    assert_eq!(bytes.len(), 131_072);
                    Ok(r#"{"past_len":1364,"ok":true}"#.to_string())
                })
                .expect("pull snapshot")
            });

            let (ack, tx_stats) =
                push_snapshot_transport(&*t0, 1, "qwen4", &payload).expect("push snapshot");
            let (frame, rx_stats) = rx.join().unwrap();
            assert_eq!(ack.status, 0);
            assert!(ack.body.contains("1364"));
            assert_eq!(frame.payload, expected);
            assert_eq!(tx_stats.checksum, rx_stats.checksum);
            assert_eq!(tx_stats.bytes, 131_072);
        }
    }

    #[test]
    fn rlxsnap2_chunked_roundtrip_and_corruption_detection() {
        let payload: Vec<u8> = (0..100_003).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let expected_csum = fnv1a_64(&payload);

        // 1) Unknown-count layer-by-layer streaming (total_chunks_hint = 0).
        let mut wire = Vec::new();
        let mut tx = ChunkedSnapshotSender::new(&mut wire, "qwen4", 42, 0).expect("new sender");
        for layer_group in payload.chunks(16_384) {
            tx.send_chunk(layer_group).expect("send chunk");
        }
        assert_eq!(tx.session_id(), 42);
        assert_eq!(tx.chunks_sent(), 7);
        assert_eq!(tx.bytes_sent(), payload.len() as u64);
        assert_eq!(tx.session_checksum(), expected_csum);
        let (_, tx_stats) = tx.finish().expect("finish stream");
        assert_eq!(tx_stats.checksum, expected_csum);
        assert_eq!(tx_stats.bytes, payload.len());

        let (rx_sess, rx_stats) =
            ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&wire))
                .expect("receive stream");
        assert_eq!(rx_sess.model_id, "qwen4");
        assert_eq!(rx_sess.session_id, 42);
        assert_eq!(rx_sess.total_chunks, 7);
        assert_eq!(rx_sess.checksum, expected_csum);
        assert_eq!(rx_sess.payload, payload);
        assert_eq!(rx_stats.bytes, payload.len());

        // 2) Bit flip inside a chunk payload must be caught immediately by chunk checksum.
        let mut bad_chunk = wire.clone();
        bad_chunk[80] ^= 0x04;
        let err = ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&bad_chunk))
            .unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"), "{err}");

        // 3) Bad magic rejected.
        let mut bad_magic = wire.clone();
        bad_magic[7] = b'9';
        assert!(ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&bad_magic)).is_err());

        // 4) Corrupt END_OF_SESSION full-session checksum rejected even when all chunks are valid.
        let mut bad_eos = Vec::new();
        write_chunk_frame(&mut bad_eos, "qwen4", 99, 0, 2, b"layers_0_19").unwrap();
        write_chunk_frame(&mut bad_eos, "qwen4", 99, 1, 2, b"layers_20_39").unwrap();
        write_end_of_session_frame(&mut bad_eos, "qwen4", 99, 2, 23, expected_csum ^ 1).unwrap();
        let err =
            ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&bad_eos)).unwrap_err();
        assert!(
            err.to_string().contains("session checksum mismatch"),
            "{err}"
        );

        // 5) Out-of-order chunk_idx rejected.
        let mut ooo = Vec::new();
        write_chunk_frame(&mut ooo, "qwen4", 77, 1, 2, b"second_first").unwrap();
        let err = ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&ooo)).unwrap_err();
        assert!(err.to_string().contains("out-of-order chunk_idx"), "{err}");

        // 6) Mismatched session_id mid-stream rejected.
        let mut wrong_sid = Vec::new();
        write_chunk_frame(&mut wrong_sid, "qwen4", 10, 0, 2, b"part0").unwrap();
        write_chunk_frame(&mut wrong_sid, "qwen4", 11, 1, 2, b"part1").unwrap();
        let err =
            ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&wrong_sid)).unwrap_err();
        assert!(err.to_string().contains("session_id mismatch"), "{err}");

        // 7) Mismatched model_id mid-stream rejected.
        let mut wrong_model = Vec::new();
        write_chunk_frame(&mut wrong_model, "qwen4", 10, 0, 2, b"part0").unwrap();
        write_chunk_frame(&mut wrong_model, "other", 10, 1, 2, b"part1").unwrap();
        let err =
            ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&wrong_model)).unwrap_err();
        assert!(err.to_string().contains("model_id mismatch"), "{err}");

        // 8) Empty session (0 chunks + END_OF_SESSION) roundtrips cleanly.
        let mut empty_wire = Vec::new();
        let tx_empty = ChunkedSnapshotSender::new(&mut empty_wire, "qwen4", 5, 0).unwrap();
        let (_, empty_stats) = tx_empty.finish().unwrap();
        assert_eq!(empty_stats.bytes, 0);
        let (rx_empty, _) =
            ChunkedSnapshotReceiver::receive_from(&mut io::Cursor::new(&empty_wire)).unwrap();
        assert_eq!(rx_empty.total_chunks, 0);
        assert!(rx_empty.payload.is_empty());
    }

    #[test]
    fn rlxsnap2_loopback_tcp_pooled_streaming_and_layer_overlap() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap().to_string();
        let accepted = Arc::new(AtomicUsize::new(0));
        let imported = Arc::new(AtomicUsize::new(0));
        let accepted_srv = Arc::clone(&accepted);
        let imported_srv = Arc::clone(&imported);

        // Server speaks BOTH RLXSNAP1 and RLXSNAP2 on a persistent keep-alive TCP socket.
        let server = thread::spawn(move || {
            for incoming in listener.incoming().take(2) {
                let mut stream = incoming.expect("accept");
                tune_tcp_stream(&stream, DEFAULT_TCP_SOCKBUF_BYTES);
                accepted_srv.fetch_add(1, Ordering::SeqCst);
                loop {
                    let mut magic = [0u8; 8];
                    match stream.read_exact(&mut magic) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                        Err(e) => panic!("server read magic: {e}"),
                    }
                    let ack = if &magic == RLXSNAP2_MAGIC {
                        let (sess, _) =
                            ChunkedSnapshotReceiver::receive_from_after_first_magic(&mut stream)
                                .expect("recv rlxsnap2");
                        imported_srv.fetch_add(1, Ordering::SeqCst);
                        SnapshotAck {
                            status: 0,
                            body: format!(
                                r#"{{"proto":"rlxsnap2","sid":{},"chunks":{},"bytes":{},"csum":"{:016x}"}}"#,
                                sess.session_id,
                                sess.total_chunks,
                                sess.payload.len(),
                                sess.checksum
                            ),
                        }
                    } else if &magic == RLXSNAP_MAGIC {
                        let mut chained = io::Cursor::new(magic).chain(&mut stream);
                        let frame = read_snapshot_frame(&mut chained).expect("recv rlxsnap1");
                        imported_srv.fetch_add(1, Ordering::SeqCst);
                        SnapshotAck {
                            status: 0,
                            body: format!(
                                r#"{{"proto":"rlxsnap1","bytes":{},"csum":"{:016x}"}}"#,
                                frame.payload.len(),
                                frame.checksum
                            ),
                        }
                    } else {
                        panic!("unexpected magic: {magic:?}");
                    };
                    write_snapshot_ack(&mut stream, &ack).expect("write ack");
                }
            }
        });

        let pool = SessionTcpPool::new();
        assert_eq!(pool.sockbuf_bytes(), DEFAULT_TCP_SOCKBUF_BYTES);

        // Transfer 1: RLXSNAP2 chunked push via pool.
        let p1: Vec<u8> = (0..180_000).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let (ack1, st1) = pool
            .push_rlxsnap2(&addr, "qwen4", 101, &p1, 32_768)
            .expect("push rlxsnap2 #1");
        assert_eq!(ack1.status, 0);
        assert!(ack1.body.contains("\"proto\":\"rlxsnap2\""), "{}", ack1.body);
        assert!(ack1.body.contains("\"chunks\":6"), "{}", ack1.body);
        assert_eq!(st1.checksum, fnv1a_64(&p1));
        assert_eq!(pool.idle_count(&addr), 1);

        // Transfer 2: RLXSNAP1 push reuses the exact same pooled TCP connection.
        let p2: Vec<u8> = (0..40_960).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let (ack2, st2) = pool
            .push_rlxsnap1(&addr, "qwen4", &p2)
            .expect("push rlxsnap1 #2");
        assert_eq!(ack2.status, 0);
        assert!(ack2.body.contains("\"proto\":\"rlxsnap1\""), "{}", ack2.body);
        assert_eq!(st2.checksum, fnv1a_64(&p2));
        assert_eq!(pool.idle_count(&addr), 1);

        // Transfer 3: RLXSNAP2 again on the SAME pooled connection (still only 1 accept!).
        let p3: Vec<u8> = (0..90_000).map(|i| ((i * 23 + 9) & 0xFF) as u8).collect();
        let (ack3, st3) = pool
            .push_rlxsnap2(&addr, "qwen4", 102, &p3, 24_576)
            .expect("push rlxsnap2 #3");
        assert_eq!(ack3.status, 0);
        assert!(ack3.body.contains("\"sid\":102"), "{}", ack3.body);
        assert_eq!(st3.checksum, fnv1a_64(&p3));
        assert_eq!(accepted.load(Ordering::SeqCst), 1);
        drop(pool); // closes first pooled connection cleanly

        // Transfer 4: incremental layer-by-layer overlap on a second connection.
        let conn2 = TcpStream::connect(&addr).expect("connect #2");
        tune_tcp_stream(&conn2, DEFAULT_TCP_SOCKBUF_BYTES);
        let mut sender = ChunkedSnapshotSender::new(conn2, "qwen4", 202, 4).unwrap();
        let mut whole = Vec::new();
        for layer_grp in 0..4u8 {
            let slice = vec![layer_grp.wrapping_mul(37).wrapping_add(1); 16_384];
            whole.extend_from_slice(&slice);
            sender.send_chunk(&slice).expect("send layer group");
        }
        let (_conn2, ack4, st4) = sender.finish_and_read_ack().expect("commit layer stream");
        assert_eq!(ack4.status, 0);
        assert!(ack4.body.contains("\"sid\":202"), "{}", ack4.body);
        assert_eq!(st4.checksum, fnv1a_64(&whole));
        drop(_conn2);

        server.join().expect("server thread");
        assert_eq!(accepted.load(Ordering::SeqCst), 2);
        assert_eq!(imported.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn rlxsnap2_chunked_over_in_memory_rdma_rc_and_uc() {
        for rc_mode in [true, false] {
            let fabric = InMemoryRdmaFabric::create_mesh(2, 65_536, 4096, rc_mode);
            let t0 = Arc::new(
                RdmaTransport::from_channels(0, 2, fabric.rank_heap(0), fabric.channels_for(0))
                    .unwrap(),
            );
            let t1 = Arc::new(
                RdmaTransport::from_channels(1, 2, fabric.rank_heap(1), fabric.channels_for(1))
                    .unwrap(),
            );
            let payload: Vec<u8> = (0..131_077).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
            let expected = payload.clone();

            let recv_t = Arc::clone(&t1);
            let rx = thread::spawn(move || {
                pull_snapshot_chunked_transport(&*recv_t, 0, |model, bytes| {
                    assert_eq!(model, "qwen4");
                    assert_eq!(bytes.len(), 131_077);
                    Ok(r#"{"past_len":1364,"proto":"rlxsnap2"}"#.to_string())
                })
                .expect("pull chunked snapshot")
            });

            let (ack, tx_stats) =
                push_snapshot_chunked_transport(&*t0, 1, "qwen4", 555, &payload, 32_768)
                    .expect("push chunked snapshot");
            let (sess, rx_stats) = rx.join().unwrap();
            assert_eq!(ack.status, 0);
            assert!(ack.body.contains("rlxsnap2"));
            assert_eq!(sess.session_id, 555);
            assert_eq!(sess.total_chunks, 5);
            assert_eq!(sess.payload, expected);
            assert_eq!(tx_stats.checksum, rx_stats.checksum);
            assert_eq!(tx_stats.bytes, 131_077);
        }
    }

    #[test]
    fn rlxsnap2_no_csum_and_reusable_recv_buf_roundtrip() {
        let big: Vec<u8> = (0..524_288).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let small: Vec<u8> = (0..98_309).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
        let mut wire = Vec::new();

        // 1) Large NO_CSUM transfer.
        let s = ChunkedSnapshotSender::new(&mut wire, "qwen4", 77, 2)
            .unwrap()
            .with_no_csum(true);
        let mut s = s;
        s.send_sliced(&big, 262_144).unwrap();
        let (_, st) = s.finish().unwrap();
        assert_eq!(st.checksum, 0);

        let mut recv_buf = Vec::new();
        let (mid, sid, chunks, csum, n, _) =
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .unwrap();
        assert_eq!(mid, "qwen4");
        assert_eq!(sid, 77);
        assert_eq!(chunks, 2);
        assert_eq!(csum, 0);
        assert_eq!(n, big.len());
        assert_eq!(&recv_buf[..n], big.as_slice());
        let cap_after_big = recv_buf.capacity();

        // 2) Smaller checksummed transfer reuses high-water buffer without shrinking.
        wire.clear();
        let mut s2 = ChunkedSnapshotSender::new(&mut wire, "qwen4", 78, 1)
            .unwrap()
            .with_no_csum(false);
        s2.send_chunk(&small).unwrap();
        let (_, st2) = s2.finish().unwrap();
        let (_, sid2, chunks2, csum2, n2, _) =
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .unwrap();
        assert_eq!(sid2, 78);
        assert_eq!(chunks2, 1);
        assert_eq!(csum2, fnv1a_64(&small));
        assert_eq!(csum2, st2.checksum);
        assert_eq!(n2, small.len());
        assert_eq!(&recv_buf[..n2], small.as_slice());
        assert_eq!(recv_buf.capacity(), cap_after_big);

        // 3) Corrupt checksummed frame is still rejected.
        wire[100] ^= 0xFF;
        assert!(
            ChunkedSnapshotReceiver::receive_from_into(&mut wire.as_slice(), false, &mut recv_buf)
                .is_err()
        );
    }

    #[test]
    #[ignore]
    fn rlxsnap2_loopback_33mib_bench() {
        use std::net::TcpListener;
        let payload: Vec<u8> = (0..(33 * 1024 * 1024))
            .map(|i| ((i * 17 + 11) & 0xFF) as u8)
            .collect();
        for (label, no_csum, chunk_sz) in [
            ("baseline_fnv1a_2mib", false, 2 * 1024 * 1024),
            ("fast_no_csum_4mib", true, 4 * 1024 * 1024),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                tune_tcp_stream(&s, DEFAULT_TCP_SOCKBUF_BYTES);
                let mut rbuf = Vec::new();
                for _ in 0..4 {
                    if no_csum {
                        let (_, _, _, _, n, _) =
                            ChunkedSnapshotReceiver::receive_from_into(&mut s, false, &mut rbuf)
                                .unwrap();
                        assert_eq!(n, 33 * 1024 * 1024);
                    } else {
                        let (sess, _) = ChunkedSnapshotReceiver::receive_from(&mut s).unwrap();
                        assert_eq!(sess.payload.len(), 33 * 1024 * 1024);
                    }
                    write_snapshot_ack(
                        &mut s,
                        &SnapshotAck {
                            status: 0,
                            body: "{}".to_string(),
                        },
                    )
                    .unwrap();
                }
            });
            let mut cli = TcpStream::connect(addr).unwrap();
            tune_tcp_stream(&cli, DEFAULT_TCP_SOCKBUF_BYTES);
            let mut times_ms = Vec::new();
            for i in 0..4u64 {
                let t0 = Instant::now();
                let nchunks = payload.len().div_ceil(chunk_sz) as u32;
                let mut sender = ChunkedSnapshotSender::new(cli, "qwen4", i + 1, nchunks)
                    .unwrap()
                    .with_no_csum(no_csum);
                sender.send_sliced(&payload, chunk_sz).unwrap();
                let (s_back, ack, _) = sender.finish_and_read_ack().unwrap();
                assert_eq!(ack.status, 0);
                cli = s_back;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if i > 0 {
                    times_ms.push(ms);
                }
            }
            drop(cli);
            srv.join().unwrap();
            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times_ms[times_ms.len() / 2];
            let gbps = (payload.len() as f64 * 8.0) / (med * 1e6);
            println!("{label}: median={med:.2} ms ({gbps:.2} Gbps) samples={times_ms:.2?}");
        }
    }
}
