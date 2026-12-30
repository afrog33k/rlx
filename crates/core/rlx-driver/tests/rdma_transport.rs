//! Test-first suite for the native `libibverbs` / `RdmaTransport` layer.

use rlx_driver::rdma_transport::{
    InMemoryRdmaFabric, RdmaConfig, RdmaFrameKind, RdmaQpType, RdmaTransport, RdmaWireInfo,
    SLOT_HEADER_LEN, SlotHeader, decode_slot, encode_slot, verify_snapshot_checksum,
};
use rlx_driver::{
    CollectiveError, Node, NodeTransport, ProcessGroup, Rank, ReduceKind, SymmetricBuffer,
    SymmetricTransport, Transport, ring_all_reduce,
};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

fn build_in_memory_mesh(
    world: u32,
    heap_bytes: usize,
    slot_bytes: usize,
    rc_mode: bool,
) -> (Vec<Arc<RdmaTransport>>, Arc<InMemoryRdmaFabric>) {
    let fabric = Arc::new(InMemoryRdmaFabric::create_mesh(
        world,
        heap_bytes,
        slot_bytes,
        rc_mode,
    ));
    let mut transports = Vec::with_capacity(world as usize);
    for rank in 0..world {
        let heap = fabric.rank_heap(rank);
        let channels = fabric.channels_for(rank);
        let t = RdmaTransport::from_channels(rank, world, heap, channels)
            .expect("create RdmaTransport from in-memory channels");
        transports.push(Arc::new(t));
    }
    (transports, fabric)
}

#[test]
fn slot_header_roundtrip_and_malformed_rejection() {
    let hdr = SlotHeader {
        kind: RdmaFrameKind::Send,
        flags: 0x5A,
        arg_a: 3,
        arg_b: 42,
        msg_id: 999,
        chunk_idx: 2,
        total_chunks: 5,
        payload_len: 11,
    };
    let payload = b"hello-rdma!";
    let encoded = encode_slot(&hdr, payload).expect("encode slot");
    assert_eq!(encoded.len(), SLOT_HEADER_LEN + payload.len());

    let (decoded, body) = decode_slot(&encoded).expect("decode slot");
    assert_eq!(decoded, hdr);
    assert_eq!(body, payload);

    // Corrupt magic
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xFF;
    assert!(decode_slot(&bad_magic).is_err());

    // Truncated header
    assert!(decode_slot(&encoded[..SLOT_HEADER_LEN - 1]).is_err());

    // Truncated payload
    assert!(decode_slot(&encoded[..encoded.len() - 1]).is_err());

    // Payload length mismatch on encode
    let mut bad_hdr = hdr.clone();
    bad_hdr.payload_len = 99;
    assert!(encode_slot(&bad_hdr, payload).is_err());
}

#[test]
fn wire_info_oob_roundtrip_and_bad_line_rejection() {
    let gid = [
        0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0,
    ];
    let info = RdmaWireInfo {
        rank: 2,
        qpn: 0x0012_3456,
        gid,
        heap_addr: 0x7fff_1234_5678,
        heap_rkey: 0xdead_beef,
        heap_len: 4 * 1024 * 1024,
        lid: 4,
    };
    let line = info.encode_line();
    let parsed = RdmaWireInfo::decode_line(&line).expect("decode wire info");
    assert_eq!(parsed, info);
    assert_eq!(parsed.lid, 4);

    assert!(RdmaWireInfo::decode_line("BADPREFIX 0 1 00").is_err());
    assert!(RdmaWireInfo::decode_line("RLXRDMA1 0 1 invalidgid 0 0 0").is_err());
    assert!(RdmaWireInfo::decode_line("RLXRDMA1 only_two_fields").is_err());
}

#[test]
fn two_sided_multichunk_and_tag_demux() {
    let (transports, _fabric) = build_in_memory_mesh(2, 65536, 256, true);
    let t0 = Arc::clone(&transports[0]);
    let t1 = Arc::clone(&transports[1]);

    // Exact slot boundary payload + zero-byte + 256 KiB multi-slot + interleaved tags
    let exact_payload: Vec<u8> = (0..(256 - SLOT_HEADER_LEN)).map(|i| (i & 0xFF) as u8).collect();
    let big_payload: Vec<u8> = (0..262_144)
        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
        .collect();

    let t0_exact = exact_payload.clone();
    let t0_big = big_payload.clone();
    let sender = thread::spawn(move || {
        t0.send_bytes(1, 10, &[]).expect("send empty");
        t0.send_bytes(1, 20, &t0_exact).expect("send exact");
        t0.send_bytes(1, 30, &t0_big).expect("send big");
        t0.send_bytes(1, 15, b"interleaved-tag-15")
            .expect("send interleaved");
    });

    // Receive out of order by tag to verify (src, tag) demux
    let r15 = t1.recv_bytes(0, 15).expect("recv tag 15");
    assert_eq!(r15, b"interleaved-tag-15");

    let r30 = t1.recv_bytes(0, 30).expect("recv big");
    assert_eq!(r30, big_payload);

    let r20 = t1.recv_bytes(0, 20).expect("recv exact");
    assert_eq!(r20, exact_payload);

    let r10 = t1.recv_bytes(0, 10).expect("recv empty");
    assert!(r10.is_empty());

    sender.join().unwrap();
}

#[test]
fn two_sided_timeout_and_barrier_4_ranks() {
    let (transports, _fabric) = build_in_memory_mesh(4, 65536, 512, true);

    // Timeout returns Ok(None) when nothing sent
    let missed = transports[0]
        .recv_bytes_timeout(3, 777, Duration::from_millis(25))
        .expect("timeout check");
    assert_eq!(missed, None);

    // Arrival returns Ok(Some)
    let t2 = Arc::clone(&transports[2]);
    let h = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        t2.send_bytes(0, 778, b"arrived").unwrap();
    });
    let hit = transports[0]
        .recv_bytes_timeout(2, 778, Duration::from_millis(500))
        .expect("wait arrival");
    assert_eq!(hit.as_deref(), Some(b"arrived".as_slice()));
    h.join().unwrap();

    // 4-rank barrier works repeatedly
    let handles: Vec<_> = transports
        .iter()
        .cloned()
        .map(|t| {
            thread::spawn(move || {
                Transport::barrier(&*t).unwrap();
                Transport::barrier(&*t).unwrap();
            })
        })
        .collect();
    for j in handles {
        j.join().unwrap();
    }
}

#[test]
fn process_group_collectives_over_rdma() {
    let (transports, _fabric) = build_in_memory_mesh(4, 65536, 512, true);
    let barrier = Arc::new(Barrier::new(4));

    let handles: Vec<_> = transports
        .into_iter()
        .map(|t| {
            let b = Arc::clone(&barrier);
            thread::spawn(move || {
                let pg = ProcessGroup::new(t);
                let r = pg.rank() as f32;

                // Sum: ranks hold [r+1, r+10, r+100, r+1000]
                let mut sum_v = vec![r + 1.0, r + 10.0, r + 100.0, r + 1000.0];
                pg.all_reduce(&mut sum_v, ReduceKind::Sum).unwrap();
                assert_eq!(sum_v, vec![10.0, 46.0, 406.0, 4006.0]);

                // Mean
                let mut mean_v = vec![r * 2.0, (r + 1.0) * 4.0];
                pg.all_reduce(&mut mean_v, ReduceKind::Mean).unwrap();
                assert_eq!(mean_v, vec![3.0, 10.0]);

                // Max / Min
                let mut max_v = vec![r + 1.0, 10.0 - r];
                pg.all_reduce(&mut max_v, ReduceKind::Max).unwrap();
                assert_eq!(max_v, vec![4.0, 10.0]);

                let mut min_v = vec![r + 1.0, 10.0 - r];
                pg.all_reduce(&mut min_v, ReduceKind::Min).unwrap();
                assert_eq!(min_v, vec![1.0, 7.0]);

                // AllGather
                let gathered = pg.all_gather(&[r + 1.0, r + 2.0]).unwrap();
                assert_eq!(gathered, vec![1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0]);

                // Broadcast from rank 2
                let mut bcast = if pg.rank() == 2 {
                    vec![7.5, -3.25, 9.0]
                } else {
                    vec![0.0; 3]
                };
                pg.broadcast(2, &mut bcast).unwrap();
                assert_eq!(bcast, vec![7.5, -3.25, 9.0]);

                b.wait();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn symmetric_rc_onesided_vs_uc_fallback_and_ring_all_reduce() {
    for rc_mode in [true, false] {
        let (transports, fabric) = build_in_memory_mesh(4, 65536, 512, rc_mode);

        // Direct one-sided put/get check from rank 0 -> rank 2
        let payload = vec![0xA5u8; 2048];
        let buf = SymmetricBuffer {
            rank: Rank(2),
            offset: 256,
            len: payload.len(),
        };
        transports[0].put(buf, &payload).unwrap();
        let mut got = vec![0u8; payload.len()];
        transports[1].get(buf, &mut got).unwrap();
        assert_eq!(got, payload);

        if rc_mode {
            assert!(fabric.rdma_write_count() >= 1);
            assert!(fabric.rdma_read_count() >= 1);
        } else {
            assert_eq!(fabric.rdma_write_count(), 0);
            assert_eq!(fabric.rdma_read_count(), 0);
        }

        // Error checks
        let oob = SymmetricBuffer {
            rank: Rank(0),
            offset: 65000,
            len: 1024,
        };
        assert!(matches!(
            transports[0].put(oob, &vec![0u8; 1024]),
            Err(CollectiveError::OutOfBounds { .. })
        ));
        assert!(matches!(
            transports[0].put(buf, &[1u8; 3]),
            Err(CollectiveError::LengthMismatch { .. })
        ));
        let bad_rank = SymmetricBuffer {
            rank: Rank(9),
            offset: 0,
            len: 4,
        };
        assert!(matches!(
            transports[0].get(bad_rank, &mut [0u8; 4]),
            Err(CollectiveError::UnknownRank { .. })
        ));

        // 4-rank ring_all_reduce over SymmetricTransport
        let handles: Vec<_> = transports
            .into_iter()
            .map(|t| {
                thread::spawn(move || {
                    let r = t.this_rank().0 as f32;
                    let mut v = vec![r + 1.0; 8];
                    ring_all_reduce(&*t, 4096, &mut v, ReduceKind::Sum).unwrap();
                    assert_eq!(v, vec![10.0; 8]);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}

#[test]
fn rdma_config_validation_and_node_transport_variant() {
    let mut cfg = RdmaConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.qp_type, RdmaQpType::Rc);
    assert!(cfg.num_slots >= 256);
    assert!(cfg.q_depth >= 256);

    cfg.mtu = 1500;
    assert!(cfg.validate().is_err());
    cfg.mtu = 1024;
    cfg.slot_bytes = 63;
    assert!(cfg.validate().is_err());
    cfg.slot_bytes = 4097;
    assert!(cfg.validate().is_err());
    cfg.slot_bytes = 4096;
    cfg.q_depth = 0;
    assert!(cfg.validate().is_err());

    // NodeTransport::Rdma exists and wires through Node::transport
    let _node = Node::new(0, 2).transport(NodeTransport::Rdma);
}

#[test]
fn bulk_snapshot_transfer_rc_onesided_and_uc_fallback() {
    // 2.5 MiB synthetic RLXQ4SN1 payload over a 256 KiB staging heap -> 10 pipelined chunks.
    let payload: Vec<u8> = (0usize..(2_560 * 1024))
        .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
        .collect();

    for rc_mode in [true, false] {
        let (transports, fabric) = build_in_memory_mesh(2, 256 * 1024, 4096, rc_mode);
        let t0 = Arc::clone(&transports[0]);
        let t1 = Arc::clone(&transports[1]);
        let tx_payload = payload.clone();

        let rx_handle = thread::spawn(move || t1.recv_snapshot(0).expect("recv_snapshot"));
        let tx_stats = t0.send_snapshot(1, &tx_payload).expect("send_snapshot");
        let (rx_bytes, rx_stats) = rx_handle.join().unwrap();

        assert_eq!(rx_bytes.len(), payload.len());
        assert_eq!(rx_bytes, payload);
        assert_eq!(tx_stats.checksum, rx_stats.checksum);
        assert_eq!(tx_stats.one_sided_rdma, rc_mode);
        assert_eq!(rx_stats.one_sided_rdma, rc_mode);
        assert!(tx_stats.chunks >= 10);
        if rc_mode {
            assert!(
                fabric.rdma_write_count() >= 10,
                "RC mode must use one-sided rdma_write for all chunks, got {}",
                fabric.rdma_write_count()
            );
        } else {
            assert_eq!(fabric.rdma_write_count(), 0);
        }

        // Flip a bit and confirm checksum rejects corruption.
        let mut corrupt = rx_bytes;
        corrupt[12345] ^= 0x80;
        assert!(verify_snapshot_checksum(&corrupt, tx_stats.checksum).is_err());
    }
}

#[cfg(feature = "rdma")]
#[test]
fn native_verbs_list_devices_smoke() {
    let devs = rlx_driver::rdma_transport::list_rdma_devices()
        .expect("list_rdma_devices via native librdma/libibverbs should not fail");
    eprintln!("[rdma smoke] discovered devices: {:?}", devs);
}

#[test]
fn uc_two_rank_all_reduce_f32_small_and_large() {
    use rlx_driver::ReduceMode;

    let (transports, _) = build_in_memory_mesh(2, 256 * 1024, 4096, false);
    let ops = [
        ReduceKind::Sum,
        ReduceKind::Mean,
        ReduceKind::Max,
        ReduceKind::Min,
    ];
    for len in [2048usize, 24_576usize, 200_000usize] {
        let base0: Vec<f32> = (0..len).map(|i| ((i * 7 + 3) % 97) as f32 * 0.125 - 6.0).collect();
        let base1: Vec<f32> = (0..len).map(|i| ((i * 11 + 5) % 89) as f32 * 0.25 - 9.0).collect();

        for op in ops {
            let t0 = Arc::clone(&transports[0]);
            let t1 = Arc::clone(&transports[1]);
            let b0 = base0.clone();
            let b1 = base1.clone();

            let h0 = thread::spawn(move || {
                let g = ProcessGroup::new(t0);
                let mut ring = b0.clone();
                g.all_reduce_mode(&mut ring, op, ReduceMode::Ring).unwrap();
                let mut det = b0;
                g.all_reduce_mode(&mut det, op, ReduceMode::Deterministic)
                    .unwrap();
                (ring, det)
            });
            let h1 = thread::spawn(move || {
                let g = ProcessGroup::new(t1);
                let mut ring = b1.clone();
                g.all_reduce_mode(&mut ring, op, ReduceMode::Ring).unwrap();
                let mut det = b1;
                g.all_reduce_mode(&mut det, op, ReduceMode::Deterministic)
                    .unwrap();
                (ring, det)
            });

            let (r0, d0) = h0.join().unwrap();
            let (r1, d1) = h1.join().unwrap();

            for i in 0..len {
                assert_eq!(
                    r0[i].to_bits(),
                    r1[i].to_bits(),
                    "rank0 vs rank1 not bit-exact at len={len} op={op:?} idx={i}"
                );
                assert!(
                    (r0[i] - d0[i]).abs() <= 1e-5,
                    "ring vs deterministic mismatch at len={len} op={op:?} idx={i}: {} vs {}",
                    r0[i],
                    d0[i]
                );
                assert_eq!(d0[i].to_bits(), d1[i].to_bits());
            }
        }
    }
}

#[test]
fn uc_two_rank_all_reduce_typed_f16_bf16_f32() {
    let (transports, _) = build_in_memory_mesh(2, 256 * 1024, 4096, false);
    for (dtype, elems, tol) in [
        (rlx_ir::DType::F16, 2048usize, 1e-2f32),
        (rlx_ir::DType::F16, 40_000usize, 1e-2f32),
        (rlx_ir::DType::F16, 300_000usize, 1e-2f32),
        (rlx_ir::DType::BF16, 2048usize, 5e-2f32),
        (rlx_ir::DType::F32, 2048usize, 1e-5f32),
    ] {
        for op in [ReduceKind::Sum, ReduceKind::Mean] {
            let a: Vec<f32> = (0..elems)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..elems)
                .map(|i| ((i % 31) as f32 - 15.0) * 0.125)
                .collect();
            let enc = |vals: &[f32]| -> Vec<u8> {
                match dtype {
                    rlx_ir::DType::F16 => vals
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    rlx_ir::DType::BF16 => vals
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect(),
                    rlx_ir::DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    _ => unreachable!(),
                }
            };
            let dec = |bytes: &[u8]| -> Vec<f32> {
                match dtype {
                    rlx_ir::DType::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    rlx_ir::DType::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    rlx_ir::DType::F32 => bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    _ => unreachable!(),
                }
            };

            let t0 = Arc::clone(&transports[0]);
            let t1 = Arc::clone(&transports[1]);
            let mut raw0 = enc(&a);
            let mut raw1 = enc(&b);
            let h0 = thread::spawn(move || {
                let g = ProcessGroup::new(t0);
                g.all_reduce_typed(&mut raw0, dtype, op).unwrap();
                raw0
            });
            let h1 = thread::spawn(move || {
                let g = ProcessGroup::new(t1);
                g.all_reduce_typed(&mut raw1, dtype, op).unwrap();
                raw1
            });
            let out0 = h0.join().unwrap();
            let out1 = h1.join().unwrap();
            assert_eq!(out0, out1, "typed all_reduce not bit-exact for {dtype:?} {op:?}");
            let dec0 = dec(&out0);
            for i in 0..elems {
                let want = if matches!(op, ReduceKind::Mean) {
                    (a[i] + b[i]) * 0.5
                } else {
                    a[i] + b[i]
                };
                assert!(
                    (dec0[i] - want).abs() <= tol,
                    "typed mismatch dtype={dtype:?} op={op:?} i={i}: got {} want {}",
                    dec0[i],
                    want
                );
            }
        }
    }
}
