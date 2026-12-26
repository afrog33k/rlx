// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Disaggregated P/D session snapshot wire framing (`RLXSNAP1`) and bulk
//! peer-to-peer transfer over any [`rlx_driver::Transport`] (TCP, Thunderbolt,
//! native RDMA RC/UC, or in-memory fabrics).
//!
//! Eliminates the HTTP/Python orchestrator double-hop by carrying `RLXQ4SN1`
//! bytes directly from the prefill node to the decode node with a 64-bit
//! FNV-1a integrity checksum and keep-alive stream framing.

use rlx_driver::{CollectiveError, Transport};
use std::io::{self, Read, Write};
use std::time::Instant;

/// 8-byte binary stream magic preceding a direct snapshot push frame.
pub const RLXSNAP_MAGIC: &[u8; 8] = b"RLXSNAP1";
/// 8-byte binary stream magic preceding a direct snapshot push acknowledgement.
pub const RLXACK_MAGIC: &[u8; 8] = b"RLXACK01";
/// Default [`Transport`] tag base for disaggregated session snapshot transfers.
pub const SESSION_FABRIC_TAG_BASE: u32 = 0x5345_5353; // "SESS"

/// Maximum accepted model-id byte length in a single `RLXSNAP1` frame.
pub const MAX_MODEL_ID_BYTES: usize = 256;
/// Maximum accepted snapshot payload size (2 GiB safety guard).
pub const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Deterministic 64-bit FNV-1a checksum for fast end-to-end wire integrity checks.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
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

/// Transfer metrics returned by [`push_snapshot_transport`] / [`pull_snapshot_transport`].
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

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_driver::rdma_transport::{InMemoryRdmaFabric, RdmaTransport};
    use std::sync::Arc;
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
}
