// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Benchmark for lossless BF16 exponent-window compression (`bf16_lossless`)
//! and async NVMe expert streaming (`expert_stream`: `io_uring` vs `pread`).
//!
//! Run: `cargo run --locked --offline --release -p rlx-gguf --example bf16_stream_bench -- /path/to/model.safetensors`

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsRawFd;
use std::time::Instant;

use rlx_gguf::bf16_lossless::{ExpWindowBits, decode_bf16_matrix, encode_bf16_matrix, matvec_f32};
use rlx_gguf::expert_stream::{BatchReader, PreadReader, ReadReq, open_best_reader};

struct Bf16TensorMeta {
    name: String,
    rows: usize,
    cols: usize,
    start: u64,
    end: u64,
}

fn find_largest_bf16_2d(header: &str, data_base: u64) -> Option<Bf16TensorMeta> {
    let mut best: Option<Bf16TensorMeta> = None;
    let mut cursor = 0usize;
    while let Some(rel) = header[cursor..].find("\"BF16\"") {
        let dtype_pos = cursor + rel;
        let obj_start = header[..dtype_pos].rfind('{')?;
        let obj_end = dtype_pos + header[dtype_pos..].find('}')?;
        let obj = &header[obj_start..=obj_end];

        let name_end = header[..obj_start].rfind('"')?;
        let name_start = header[..name_end].rfind('"')? + 1;
        let name = header[name_start..name_end].to_string();

        if let Some(sh_idx) = obj.find("\"shape\"")
            && let Some(lb) = obj[sh_idx..].find('[')
            && let Some(rb) = obj[sh_idx + lb..].find(']')
        {
            let dims: Vec<usize> = obj[sh_idx + lb + 1..sh_idx + lb + rb]
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            if dims.len() == 2
                && let Some(off_idx) = obj.find("\"data_offsets\"")
                && let Some(olb) = obj[off_idx..].find('[')
                && let Some(orb) = obj[off_idx + olb..].find(']')
            {
                let offs: Vec<u64> = obj[off_idx + olb + 1..off_idx + olb + orb]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u64>().ok())
                    .collect();
                if offs.len() == 2 {
                    let span = offs[1].saturating_sub(offs[0]);
                    if best
                        .as_ref()
                        .is_none_or(|b| span > (b.end.saturating_sub(b.start)))
                    {
                        best = Some(Bf16TensorMeta {
                            name,
                            rows: dims[0],
                            cols: dims[1],
                            start: data_base + offs[0],
                            end: data_base + offs[1],
                        });
                    }
                }
            }
        }
        cursor = obj_end + 1;
    }
    best
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn evict_file_cache(fd: std::os::fd::RawFd) {
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
        assert_eq!(rc, 0, "posix_fadvise(POSIX_FADV_DONTNEED) failed: {rc}");
    }
    #[cfg(target_os = "macos")]
    {
        let rc = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) };
        assert_ne!(
            rc,
            -1,
            "fcntl(F_NOCACHE) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = fd;
    }
}

fn main() {
    let mut cold = false;
    let mut path_arg: Option<String> = None;
    for arg in std::env::args().skip(1) {
        if arg == "--cold" {
            cold = true;
        } else if !arg.starts_with('-') && path_arg.is_none() {
            path_arg = Some(arg);
        }
    }
    let path = path_arg
        .unwrap_or_else(|| "/mnt/nvme/models/qwen4-35b-a3b/dflash2/model.safetensors".to_string());
    let mut f = File::open(&path).expect("open safetensors");
    let file_len = f.metadata().expect("stat").len();

    let mut hdr_len_buf = [0u8; 8];
    f.read_exact(&mut hdr_len_buf).expect("read header len");
    let hdr_len = u64::from_le_bytes(hdr_len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes).expect("read header");
    let header = String::from_utf8(hdr_bytes).expect("utf8 header");
    let data_base = 8 + hdr_len as u64;

    let tensor = find_largest_bf16_2d(&header, data_base).expect("find BF16 2D tensor");
    let nbytes = (tensor.end - tensor.start) as usize;
    let mut raw = vec![0u8; nbytes];
    f.seek(SeekFrom::Start(tensor.start)).expect("seek");
    f.read_exact(&mut raw).expect("read tensor");
    let src_bits: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    drop(raw);

    println!("=== BF16 Lossless Codec Bench ({}) ===", tensor.name);
    println!(
        "shape={}x{} orig_mib={:.2}",
        tensor.rows,
        tensor.cols,
        (src_bits.len() * 2) as f64 / (1024.0 * 1024.0)
    );

    let x: Vec<f32> = (0..tensor.cols)
        .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.01)
        .collect();
    let mut out = vec![0.0f32; tensor.rows];
    let mut want = vec![0.0f32; tensor.rows];
    for r in 0..tensor.rows {
        let mut acc = 0.0f32;
        for c in 0..tensor.cols {
            let w = f32::from_bits((src_bits[r * tensor.cols + c] as u32) << 16);
            acc += w * x[c];
        }
        want[r] = acc;
    }

    for mode in [ExpWindowBits::Bits4, ExpWindowBits::Bits3] {
        let t_enc = Instant::now();
        let packed = encode_bf16_matrix(&src_bits, tensor.rows, tensor.cols, mode);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let dec = decode_bf16_matrix(&packed);
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(dec, src_bits, "decode bit-exact mismatch");

        let mut mv_ms = Vec::new();
        for run in 0..4 {
            let t0 = Instant::now();
            matvec_f32(&packed, &x, &mut out);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if run == 0 {
                for r in 0..tensor.rows {
                    assert_eq!(
                        out[r].to_bits(),
                        want[r].to_bits(),
                        "0-ULP mismatch row {r}"
                    );
                }
            } else {
                mv_ms.push(dt);
            }
        }
        let med = median_ms(&mut mv_ms);
        let gb_s = (packed.packed_bytes() as f64 / 1e9) / (med / 1000.0);
        println!(
            "mode={mode:?} ratio={:.4} ({:.2} MiB) escape={:.3}% enc_ms={enc_ms:.2} dec_ms={dec_ms:.2} matvec_1p3_med_ms={med:.3} bw={gb_s:.2} GB/s bit_exact=true",
            packed.compression_ratio(),
            packed.packed_bytes() as f64 / (1024.0 * 1024.0),
            packed.escape_rate() * 100.0,
        );
    }

    println!(
        "\n=== Async NVMe Expert Streaming Bench ({path}, size={:.2} MiB, cache={}) ===",
        file_len as f64 / (1024.0 * 1024.0),
        if cold { "cold" } else { "warm" },
    );
    let chunk_size = 2 * 1024 * 1024usize;
    let fd = f.as_raw_fd();
    if cold && cfg!(target_os = "macos") {
        evict_file_cache(fd);
    }
    let usable = file_len.saturating_sub(chunk_size as u64);

    let mut ring = open_best_reader(64);
    let mut pread = PreadReader;
    let ring_label = if ring.is_io_uring() {
        "io_uring"
    } else {
        "fallback"
    };

    for qd in [1usize, 4, 8, 16, 32] {
        let mut offsets = Vec::with_capacity(qd);
        let stride = (usable / qd as u64).max(4096);
        for i in 0..qd {
            offsets.push((((i as u64) * stride) % usable) & !4095u64);
        }
        let mut bufs: Vec<Vec<u8>> = (0..qd).map(|_| vec![0u8; chunk_size]).collect();
        let total_mb = (qd * chunk_size) as f64 / (1024.0 * 1024.0);

        let mut run_reader = |name: &str, reader: &mut dyn BatchReader| {
            let mut times = Vec::new();
            for run in 0..4 {
                let mut reqs: Vec<ReadReq<'_>> = offsets
                    .iter()
                    .zip(bufs.iter_mut())
                    .map(|(&off, buf)| ReadReq {
                        offset: off,
                        dst: buf.as_mut_slice(),
                    })
                    .collect();
                if cold && cfg!(target_os = "linux") {
                    evict_file_cache(fd);
                }
                let t0 = Instant::now();
                let got = reader.read_batch(fd, &mut reqs).expect("read_batch");
                assert_eq!(got, qd * chunk_size);
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if run > 0 {
                    times.push(dt);
                }
            }
            let med = median_ms(&mut times);
            let mb_s = total_mb / (med / 1000.0);
            println!(
                "qd={qd:<2} backend={name:<8} payload={total_mb:.1} MiB med_ms={med:.3} throughput={mb_s:.1} MB/s"
            );
        };

        run_reader(ring_label, ring.as_mut());
        run_reader("pread", &mut pread);
    }
}
