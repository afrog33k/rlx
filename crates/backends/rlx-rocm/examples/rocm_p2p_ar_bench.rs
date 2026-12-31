// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Wave 2A / Wave 3A ROCm TP=2 P2P-BAR & Pull Zero-CU SDMA AllReduce parity & benchmark harness.
//!
//! Runs on 2 GPUs in one process (e.g. `ROCR_VISIBLE_DEVICES=GPU-...,GPU-...`):
//!   cargo run --release -p rlx-rocm --example rocm_p2p_ar_bench --features rccl

use std::ffi::{c_int, c_void};
use std::sync::Arc;
use std::time::Instant;

use rlx_rocm::hip::{HIP_STREAM_NON_BLOCKING, HipDeviceptr, HipRuntime, HipStream};
use rlx_rocm::hipblas::{HipblasContext, HipblasOperation, HipblasRuntime};
use rlx_rocm::p2p_ar::{P2pAllReduce2Rank, SdmaArVariant};

const SIZES: &[(&str, usize)] = &[
    ("4 KiB", 4 * 1024),
    ("8 KiB", 8 * 1024),
    ("32 KiB", 32 * 1024),
    ("256 KiB", 256 * 1024),
    ("1 MiB", 1024 * 1024),
    ("4 MiB", 4 * 1024 * 1024),
    ("8 MiB", 8 * 1024 * 1024),
];

const BENCH_SLOT_BYTES: usize = 64 * 1024 * 1024;
const WARMUP_REPEATS: usize = 1;
const TIMED_REPEATS: usize = 3;
const ITERS_PER_REPEAT: usize = 200;
const OVERLAP_ITERS_PER_REPEAT: usize = 100;
const QWEN4_LAYERS: usize = 40;
const QWEN4_AR_CALLS_PER_TOKEN: usize = QWEN4_LAYERS * 2; // 80 calls
const OVERLAP_M_SHAPES: &[usize] = &[2048, 4096, 8192];
const OVERLAP_N: usize = 2048;
const OVERLAP_K: usize = 2048;

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let mut u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct DevBuf {
    rt: Arc<HipRuntime>,
    device: i32,
    ptr: HipDeviceptr,
    bytes: usize,
}

impl DevBuf {
    fn alloc(rt: &Arc<HipRuntime>, device: i32, bytes: usize) -> Self {
        rt.set_device(device).expect("hipSetDevice");
        let mut ptr: HipDeviceptr = 0;
        unsafe { (rt.hip_mem_alloc)(&mut ptr, bytes.max(4)).ok() }.expect("hipMalloc");
        Self {
            rt: rt.clone(),
            device,
            ptr,
            bytes,
        }
    }

    fn upload<T>(&self, src: &[T]) {
        self.rt.set_device(self.device).expect("hipSetDevice");
        let bytes = std::mem::size_of_val(src);
        assert!(bytes <= self.bytes);
        unsafe {
            (self.rt.hip_memcpy_htod)(self.ptr, src.as_ptr() as *const c_void, bytes)
                .ok()
                .expect("hipMemcpyHtoD");
        }
    }

    fn download<T>(&self, dst: &mut [T]) {
        self.rt.set_device(self.device).expect("hipSetDevice");
        let bytes = std::mem::size_of_val(dst);
        assert!(bytes <= self.bytes);
        unsafe {
            (self.rt.hip_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes)
                .ok()
                .expect("hipMemcpyDtoH");
        }
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.rt.set_device(self.device);
            unsafe {
                let _ = (self.rt.hip_mem_free)(self.ptr);
            }
        }
    }
}

struct StreamPair {
    rt: Arc<HipRuntime>,
    s0: HipStream,
    s1: HipStream,
}

impl StreamPair {
    fn new(rt: &Arc<HipRuntime>) -> Self {
        rt.set_device(0).expect("set_device(0)");
        let s0 = rt
            .stream_create_with_flags(HIP_STREAM_NON_BLOCKING)
            .expect("stream0");
        rt.set_device(1).expect("set_device(1)");
        let s1 = rt
            .stream_create_with_flags(HIP_STREAM_NON_BLOCKING)
            .expect("stream1");
        Self {
            rt: rt.clone(),
            s0,
            s1,
        }
    }

    fn sync(&self) {
        self.rt.set_device(0).expect("set_device(0)");
        unsafe { (self.rt.hip_stream_sync)(self.s0).ok() }.expect("sync s0");
        self.rt.set_device(1).expect("set_device(1)");
        unsafe { (self.rt.hip_stream_sync)(self.s1).ok() }.expect("sync s1");
    }
}

impl Drop for StreamPair {
    fn drop(&mut self) {
        let _ = self.rt.set_device(0);
        unsafe {
            let _ = (self.rt.hip_stream_destroy)(self.s0);
        }
        let _ = self.rt.set_device(1);
        unsafe {
            let _ = (self.rt.hip_stream_destroy)(self.s1);
        }
    }
}

type NcclComm = *mut c_void;
type FnCommInitAll = unsafe extern "C" fn(*mut NcclComm, c_int, *const c_int) -> c_int;
type FnCommDestroy = unsafe extern "C" fn(NcclComm) -> c_int;
type FnAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    *mut c_void,
) -> c_int;
type FnGroup = unsafe extern "C" fn() -> c_int;

struct RcclPair {
    _lib: libloading::Library,
    c0: NcclComm,
    c1: NcclComm,
    all_reduce: FnAllReduce,
    group_start: FnGroup,
    group_end: FnGroup,
    comm_destroy: FnCommDestroy,
}

impl RcclPair {
    fn try_new() -> Option<Self> {
        unsafe {
            let lib = ["librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so"]
                .iter()
                .find_map(|p| libloading::Library::new(p).ok())?;
            let comm_init_all: FnCommInitAll = *lib.get(b"ncclCommInitAll").ok()?;
            let comm_destroy: FnCommDestroy = *lib.get(b"ncclCommDestroy").ok()?;
            let all_reduce: FnAllReduce = *lib.get(b"ncclAllReduce").ok()?;
            let group_start: FnGroup = *lib.get(b"ncclGroupStart").ok()?;
            let group_end: FnGroup = *lib.get(b"ncclGroupEnd").ok()?;
            let mut comms = [std::ptr::null_mut(); 2];
            let devs = [0 as c_int, 1 as c_int];
            if comm_init_all(comms.as_mut_ptr(), 2, devs.as_ptr()) != 0 {
                return None;
            }
            Some(Self {
                _lib: lib,
                c0: comms[0],
                c1: comms[1],
                all_reduce,
                group_start,
                group_end,
                comm_destroy,
            })
        }
    }

    fn all_reduce(
        &self,
        dtype: c_int,
        p0: HipDeviceptr,
        o0: HipDeviceptr,
        s0: HipStream,
        p1: HipDeviceptr,
        o1: HipDeviceptr,
        s1: HipStream,
        count: usize,
    ) {
        unsafe {
            assert_eq!((self.group_start)(), 0, "ncclGroupStart failed");
            assert_eq!(
                (self.all_reduce)(
                    p0 as *const c_void,
                    o0 as *mut c_void,
                    count,
                    dtype,
                    0,
                    self.c0,
                    s0
                ),
                0,
                "ncclAllReduce rank 0 failed"
            );
            assert_eq!(
                (self.all_reduce)(
                    p1 as *const c_void,
                    o1 as *mut c_void,
                    count,
                    dtype,
                    0,
                    self.c1,
                    s1
                ),
                0,
                "ncclAllReduce rank 1 failed"
            );
            assert_eq!((self.group_end)(), 0, "ncclGroupEnd failed");
        }
    }
}

impl Drop for RcclPair {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.comm_destroy)(self.c0);
            let _ = (self.comm_destroy)(self.c1);
        }
    }
}

fn gen_f32_vec(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32 * 0.0137 + seed).sin() * 1.7 + (i as f32 * 0.071 - seed).cos() * 0.5;
            // Inject occasional realistic outlier channels to stress WHT6 scaling.
            if i % 97 == 7 { x * 6.0 } else { x }
        })
        .collect()
}

fn error_metrics(actual: &[f32], expected: &[f32]) -> (f32, f64, f64) {
    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_e = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let d = (a as f64) - (e as f64);
        sq_err += d * d;
        dot += (a as f64) * (e as f64);
        norm_a += (a as f64) * (a as f64);
        norm_e += (e as f64) * (e as f64);
    }
    let rmse = (sq_err / actual.len().max(1) as f64).sqrt();
    let cos = if norm_a > 0.0 && norm_e > 0.0 {
        dot / (norm_a.sqrt() * norm_e.sqrt())
    } else {
        1.0
    };
    (max_abs, rmse, cos)
}

fn run_parity(rt: &Arc<HipRuntime>, p2p: &P2pAllReduce2Rank, streams: &StreamPair) {
    let max_bytes = SIZES.last().unwrap().1;
    let x0_buf = DevBuf::alloc(rt, 0, max_bytes);
    let x1_buf = DevBuf::alloc(rt, 1, max_bytes);
    let o0_buf = DevBuf::alloc(rt, 0, max_bytes);
    let o1_buf = DevBuf::alloc(rt, 1, max_bytes);
    let res0_buf = DevBuf::alloc(rt, 0, max_bytes);
    let res1_buf = DevBuf::alloc(rt, 1, max_bytes);
    let ro0_buf = DevBuf::alloc(rt, 0, max_bytes);
    let ro1_buf = DevBuf::alloc(rt, 1, max_bytes);
    let g0_buf = DevBuf::alloc(rt, 0, 4096 * 4);
    let g1_buf = DevBuf::alloc(rt, 1, 4096 * 4);

    println!("=== Parity vs CPU Reference ===");
    println!(
        "{:<8} {:<20} {:>12} {:>12} {:>12}",
        "Size", "Variant", "MaxAbsErr", "RMSE", "CosineSim"
    );

    for &(label, bytes) in SIZES {
        let n_f32 = bytes / 4;
        let x0 = gen_f32_vec(n_f32, 0.31);
        let x1 = gen_f32_vec(n_f32, 1.73);
        let ref_sum: Vec<f32> = x0.iter().zip(&x1).map(|(a, b)| a + b).collect();

        // 1. exact_f32
        x0_buf.upload(&x0);
        x1_buf.upload(&x1);
        p2p.all_reduce_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
        )
        .expect("exact_f32");
        streams.sync();
        let mut out0 = vec![0.0f32; n_f32];
        let mut out1 = vec![0.0f32; n_f32];
        o0_buf.download(&mut out0);
        o1_buf.download(&mut out1);
        let (e0, r0, c0) = error_metrics(&out0, &ref_sum);
        let (e1, _, _) = error_metrics(&out1, &ref_sum);
        let emax = e0.max(e1);
        assert!(emax <= 1e-5, "exact_f32 parity failed at {label}: {emax}");
        println!(
            "{label:<8} {:<20} {emax:>12.3e} {r0:>12.3e} {c0:>12.7}",
            "exact_f32"
        );

        // 2. exact_bf16 (same byte payload -> 2x elements)
        let n_bf16 = bytes / 2;
        let bx0_f = gen_f32_vec(n_bf16, 0.19);
        let bx1_f = gen_f32_vec(n_bf16, 2.41);
        let bx0: Vec<u16> = bx0_f.iter().map(|&v| f32_to_bf16_rn(v)).collect();
        let bx1: Vec<u16> = bx1_f.iter().map(|&v| f32_to_bf16_rn(v)).collect();
        let ref_bf16: Vec<f32> = bx0
            .iter()
            .zip(&bx1)
            .map(|(&a, &b)| bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b))))
            .collect();
        x0_buf.upload(&bx0);
        x1_buf.upload(&bx1);
        p2p.all_reduce_bf16_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_bf16,
        )
        .expect("exact_bf16");
        streams.sync();
        let mut bo0 = vec![0u16; n_bf16];
        let mut bo1 = vec![0u16; n_bf16];
        o0_buf.download(&mut bo0);
        o1_buf.download(&mut bo1);
        let bf_f0: Vec<f32> = bo0.iter().map(|&b| bf16_to_f32(b)).collect();
        let bf_f1: Vec<f32> = bo1.iter().map(|&b| bf16_to_f32(b)).collect();
        let (be0, br0, bc0) = error_metrics(&bf_f0, &ref_bf16);
        let (be1, _, _) = error_metrics(&bf_f1, &ref_bf16);
        let bemax = be0.max(be1);
        assert!(
            bemax <= 1e-4,
            "exact_bf16 parity failed at {label}: {bemax}"
        );
        println!(
            "{label:<8} {:<20} {bemax:>12.3e} {br0:>12.3e} {bc0:>12.7}",
            "exact_bf16"
        );

        // 3. fused_ar_res_rmsnorm (hidden=1024 for 4 KiB, else 2048)
        let hidden = if n_f32 <= 1024 { n_f32 } else { 2048 };
        let rows = n_f32 / hidden;
        let residual = gen_f32_vec(n_f32, -0.57);
        let gamma: Vec<f32> = (0..hidden)
            .map(|i| 0.8 + 0.4 * ((i % 29) as f32 / 29.0))
            .collect();
        let eps = 1e-6f32;
        let mut ref_res = vec![0.0f32; n_f32];
        let mut ref_norm = vec![0.0f32; n_f32];
        for r in 0..rows {
            let off = r * hidden;
            let mut ss = 0.0f64;
            for c in 0..hidden {
                let v = x0[off + c] + x1[off + c] + residual[off + c];
                ref_res[off + c] = v;
                ss += (v as f64) * (v as f64);
            }
            let inv_rms = (1.0 / ((ss / hidden as f64) + eps as f64).sqrt()) as f32;
            for c in 0..hidden {
                ref_norm[off + c] = ref_res[off + c] * inv_rms * gamma[c];
            }
        }
        x0_buf.upload(&x0);
        x1_buf.upload(&x1);
        res0_buf.upload(&residual);
        res1_buf.upload(&residual);
        g0_buf.upload(&gamma);
        g1_buf.upload(&gamma);
        p2p.all_reduce_res_rmsnorm_f32_pair(
            streams.s0,
            x0_buf.ptr,
            res0_buf.ptr,
            g0_buf.ptr,
            None,
            o0_buf.ptr,
            Some(ro0_buf.ptr),
            streams.s1,
            x1_buf.ptr,
            res1_buf.ptr,
            g1_buf.ptr,
            None,
            o1_buf.ptr,
            Some(ro1_buf.ptr),
            rows,
            hidden,
            eps,
        )
        .expect("fused_ar_res_rmsnorm");
        streams.sync();
        o0_buf.download(&mut out0);
        o1_buf.download(&mut out1);
        let (fe0, fr0, fc0) = error_metrics(&out0, &ref_norm);
        let (fe1, _, _) = error_metrics(&out1, &ref_norm);
        let femax = fe0.max(fe1);
        assert!(
            femax <= 1e-4,
            "fused RMSNorm parity failed at {label}: {femax}"
        );
        ro0_buf.download(&mut out0);
        let (re0, _, _) = error_metrics(&out0, &ref_res);
        assert!(
            re0 <= 1e-5,
            "fused residual parity failed at {label}: {re0}"
        );
        println!(
            "{label:<8} {:<20} {femax:>12.3e} {fr0:>12.3e} {fc0:>12.7}",
            "fused_ar_res_rmsnorm"
        );

        // 4. wht6 (Wave 2A CU-BAR)
        x0_buf.upload(&x0);
        x1_buf.upload(&x1);
        p2p.all_reduce_wht6_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
        )
        .expect("wht6");
        streams.sync();
        o0_buf.download(&mut out0);
        o1_buf.download(&mut out1);
        let (we0, wr0, wc0) = error_metrics(&out0, &ref_sum);
        let (we1, _, wc1) = error_metrics(&out1, &ref_sum);
        let wemax = we0.max(we1);
        let wcos = wc0.min(wc1);
        assert!(
            wcos >= 0.9997,
            "wht6 cosine similarity too low at {label}: {wcos}"
        );
        println!(
            "{label:<8} {:<20} {wemax:>12.3e} {wr0:>12.3e} {wcos:>12.7}",
            "wht6"
        );

        // 5. exact_sdma_f32 (Wave 3A Pull Zero-CU SDMA)
        x0_buf.upload(&x0);
        x1_buf.upload(&x1);
        p2p.all_reduce_exact_sdma_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
        )
        .expect("exact_sdma_f32");
        streams.sync();
        o0_buf.download(&mut out0);
        o1_buf.download(&mut out1);
        let (se0, sr0, sc0) = error_metrics(&out0, &ref_sum);
        let (se1, _, _) = error_metrics(&out1, &ref_sum);
        let semax = se0.max(se1);
        assert_eq!(
            semax, 0.0,
            "exact_sdma_f32 parity failed at {label}: {semax}"
        );
        println!(
            "{label:<8} {:<20} {semax:>12.3e} {sr0:>12.3e} {sc0:>12.7}",
            "exact_sdma_f32"
        );

        // 6. exact_sdma_bf16 (Wave 3A Pull Zero-CU SDMA)
        x0_buf.upload(&bx0);
        x1_buf.upload(&bx1);
        p2p.all_reduce_exact_sdma_bf16_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_bf16,
        )
        .expect("exact_sdma_bf16");
        streams.sync();
        o0_buf.download(&mut bo0);
        o1_buf.download(&mut bo1);
        let sbf_f0: Vec<f32> = bo0.iter().map(|&b| bf16_to_f32(b)).collect();
        let sbf_f1: Vec<f32> = bo1.iter().map(|&b| bf16_to_f32(b)).collect();
        let (sbe0, sbr0, sbc0) = error_metrics(&sbf_f0, &ref_bf16);
        let (sbe1, _, _) = error_metrics(&sbf_f1, &ref_bf16);
        let sbemax = sbe0.max(sbe1);
        assert_eq!(
            sbemax, 0.0,
            "exact_sdma_bf16 parity failed at {label}: {sbemax}"
        );
        println!(
            "{label:<8} {:<20} {sbemax:>12.3e} {sbr0:>12.3e} {sbc0:>12.7}",
            "exact_sdma_bf16"
        );

        // 7. wht6_sdma (Wave 3A Pull Zero-CU SDMA)
        x0_buf.upload(&x0);
        x1_buf.upload(&x1);
        p2p.all_reduce_wht6_sdma_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
        )
        .expect("wht6_sdma");
        streams.sync();
        o0_buf.download(&mut out0);
        o1_buf.download(&mut out1);
        let (swe0, swr0, swc0) = error_metrics(&out0, &ref_sum);
        let (swe1, _, swc1) = error_metrics(&out1, &ref_sum);
        let swemax = swe0.max(swe1);
        let swcos = swc0.min(swc1);
        assert!(
            swcos >= 0.9997,
            "wht6_sdma cosine similarity too low at {label}: {swcos}"
        );
        println!(
            "{label:<8} {:<20} {swemax:>12.3e} {swr0:>12.3e} {swcos:>12.7}",
            "wht6_sdma"
        );
    }

    // Back-to-back zero-host-sync generation tests (10 calls without host sync) + in-place checks.
    let n = 2048usize;
    let x0 = gen_f32_vec(n, 0.42);
    let x1 = gen_f32_vec(n, -0.88);
    let ref_sum: Vec<f32> = x0.iter().zip(&x1).map(|(a, b)| a + b).collect();
    x0_buf.upload(&x0);
    x1_buf.upload(&x1);
    for _ in 0..10 {
        p2p.all_reduce_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n,
        )
        .expect("multi-gen");
    }
    streams.sync();
    let mut out0 = vec![0.0f32; n];
    let mut out1 = vec![0.0f32; n];
    o0_buf.download(&mut out0);
    let (e, _, _) = error_metrics(&out0, &ref_sum);
    assert!(e <= 1e-5, "10-gen pipeline error: {e}");
    println!("Back-to-back 10-gen CU-BAR check: PASS (max_err={e:.3e})");

    for _ in 0..10 {
        p2p.all_reduce_exact_sdma_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n,
        )
        .expect("multi-gen exact_sdma");
    }
    streams.sync();
    o0_buf.download(&mut out0);
    o1_buf.download(&mut out1);
    let (es0, _, _) = error_metrics(&out0, &ref_sum);
    let (es1, _, _) = error_metrics(&out1, &ref_sum);
    assert_eq!(es0.max(es1), 0.0, "10-gen exact_sdma error");
    println!("Back-to-back 10-gen exact_sdma check: PASS (max_err=0.000e0)");

    for _ in 0..10 {
        p2p.all_reduce_wht6_sdma_f32_pair(
            streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n,
        )
        .expect("multi-gen wht6_sdma");
    }
    streams.sync();
    o0_buf.download(&mut out0);
    let (_, _, cw) = error_metrics(&out0, &ref_sum);
    assert!(cw >= 0.9997, "10-gen wht6_sdma cos={cw}");
    println!("Back-to-back 10-gen wht6_sdma check: PASS (cos={cw:.7})");

    // In-place safety check for exact_sdma and wht6_sdma (x == out).
    x0_buf.upload(&x0);
    x1_buf.upload(&x1);
    p2p.all_reduce_exact_sdma_f32_pair(
        streams.s0, x0_buf.ptr, x0_buf.ptr, streams.s1, x1_buf.ptr, x1_buf.ptr, n,
    )
    .expect("in-place exact_sdma");
    streams.sync();
    x0_buf.download(&mut out0);
    x1_buf.download(&mut out1);
    let (eip0, _, _) = error_metrics(&out0, &ref_sum);
    let (eip1, _, _) = error_metrics(&out1, &ref_sum);
    assert_eq!(eip0.max(eip1), 0.0, "in-place exact_sdma error");
    println!("In-place exact_sdma check: PASS (max_err=0.000e0)");

    x0_buf.upload(&x0);
    x1_buf.upload(&x1);
    p2p.all_reduce_wht6_sdma_f32_pair(
        streams.s0, x0_buf.ptr, x0_buf.ptr, streams.s1, x1_buf.ptr, x1_buf.ptr, n,
    )
    .expect("in-place wht6_sdma");
    streams.sync();
    x0_buf.download(&mut out0);
    let (_, _, cip) = error_metrics(&out0, &ref_sum);
    assert!(cip >= 0.9997, "in-place wht6_sdma cos={cip}");
    println!("In-place wht6_sdma check: PASS (cos={cip:.7})");
}

struct BenchRow {
    label: &'static str,
    bytes: usize,
    variant: &'static str,
    floor_us: f64,
    median_us: f64,
    p99_us: f64,
    repeats_us: [f64; TIMED_REPEATS],
    bidir_gb_s: f64,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn time_op(
    streams: &StreamPair,
    bytes: usize,
    variant: &'static str,
    label: &'static str,
    mut f: impl FnMut(),
) -> BenchRow {
    for _ in 0..WARMUP_REPEATS {
        for _ in 0..ITERS_PER_REPEAT {
            f();
        }
        streams.sync();
    }
    let mut repeats_us = [0.0f64; TIMED_REPEATS];
    for rep in &mut repeats_us {
        let t0 = Instant::now();
        for _ in 0..ITERS_PER_REPEAT {
            f();
        }
        streams.sync();
        let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS_PER_REPEAT as f64;
        *rep = us;
    }
    let floor_us = repeats_us.iter().copied().fold(f64::INFINITY, f64::min);

    // Per-iteration latency pass for median & 1% low (p99).
    let per_iter_n = 100usize;
    for _ in 0..50 {
        f();
        streams.sync();
    }
    let mut samples = Vec::with_capacity(TIMED_REPEATS * per_iter_n);
    for _ in 0..TIMED_REPEATS {
        for _ in 0..per_iter_n {
            let t0 = Instant::now();
            f();
            streams.sync();
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median_us = percentile_sorted(&samples, 0.50);
    let p99_us = percentile_sorted(&samples, 0.99);

    // Bidirectional traffic: each rank sends `bytes` and receives `bytes` => 2 * bytes per call.
    let bidir_gb_s = (2.0 * bytes as f64) / (floor_us * 1e-6) / 1e9;
    BenchRow {
        label,
        bytes,
        variant,
        floor_us,
        median_us,
        p99_us,
        repeats_us,
        bidir_gb_s,
    }
}

struct OverlapRow {
    m: usize,
    variant: &'static str,
    floor_us: f64,
    median_us: f64,
    p99_us: f64,
    med_tok_s: f64,
    p01_tok_s: f64,
}

fn time_overlap_op(
    streams: &StreamPair,
    m: usize,
    variant: &'static str,
    mut f: impl FnMut(),
) -> OverlapRow {
    for _ in 0..WARMUP_REPEATS {
        for _ in 0..OVERLAP_ITERS_PER_REPEAT {
            f();
            streams.sync();
        }
    }
    let mut samples = Vec::with_capacity(TIMED_REPEATS * OVERLAP_ITERS_PER_REPEAT);
    let mut repeat_means = [0.0f64; TIMED_REPEATS];
    for rep in &mut repeat_means {
        let mut sum = 0.0f64;
        for _ in 0..OVERLAP_ITERS_PER_REPEAT {
            let t0 = Instant::now();
            f();
            streams.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6;
            samples.push(us);
            sum += us;
        }
        *rep = sum / OVERLAP_ITERS_PER_REPEAT as f64;
    }
    let floor_us = repeat_means.iter().copied().fold(f64::INFINITY, f64::min);
    samples.sort_by(|a, b| a.total_cmp(b));
    let median_us = percentile_sorted(&samples, 0.50);
    let p99_us = percentile_sorted(&samples, 0.99);
    let scale = QWEN4_AR_CALLS_PER_TOKEN as f64;
    OverlapRow {
        m,
        variant,
        floor_us,
        median_us,
        p99_us,
        med_tok_s: 1e6 / (median_us * scale),
        p01_tok_s: 1e6 / (p99_us * scale),
    }
}

/// Row-major `C[rows, n] = A[rows, k] @ W[k, n]` via column-major hipBLAS `sgemm`.
#[allow(clippy::too_many_arguments)]
fn launch_row_major_sgemm(
    rt: &HipRuntime,
    device: i32,
    blas: &HipblasContext,
    rows: usize,
    n: usize,
    k: usize,
    a_ptr: HipDeviceptr,
    w_ptr: HipDeviceptr,
    c_ptr: HipDeviceptr,
) {
    let alpha = 1.0f32;
    let beta = 0.0f32;
    rt.set_device(device).expect("hipSetDevice");
    unsafe {
        (blas.runtime.sgemm)(
            blas.handle,
            HipblasOperation::N,
            HipblasOperation::N,
            n as c_int,
            rows as c_int,
            k as c_int,
            &alpha,
            w_ptr as *const f32,
            n as c_int,
            a_ptr as *const f32,
            k as c_int,
            &beta,
            c_ptr as *mut f32,
            n as c_int,
        )
        .ok()
        .expect("hipblasSgemm");
    }
}

fn run_row_sliced_overlap_suite(
    rt: &Arc<HipRuntime>,
    p2p: &P2pAllReduce2Rank,
    streams: &StreamPair,
    rccl: Option<&RcclPair>,
) {
    let Some(blas_rt) = HipblasRuntime::load() else {
        println!("\nhipBLAS unavailable — skipping row-sliced out_proj overlap suite.");
        return;
    };
    rt.set_device(0).expect("set_device(0)");
    let blas0 = HipblasContext::new(&blas_rt, streams.s0).expect("HipblasContext(0)");
    rt.set_device(1).expect("set_device(1)");
    let blas1 = HipblasContext::new(&blas_rt, streams.s1).expect("HipblasContext(1)");

    let max_m = *OVERLAP_M_SHAPES.last().unwrap();
    let a0 = DevBuf::alloc(rt, 0, max_m * OVERLAP_K * 4);
    let a1 = DevBuf::alloc(rt, 1, max_m * OVERLAP_K * 4);
    let w0 = DevBuf::alloc(rt, 0, OVERLAP_K * OVERLAP_N * 4);
    let w1 = DevBuf::alloc(rt, 1, OVERLAP_K * OVERLAP_N * 4);
    let c0 = DevBuf::alloc(rt, 0, max_m * OVERLAP_N * 4);
    let c1 = DevBuf::alloc(rt, 1, max_m * OVERLAP_N * 4);
    let o0 = DevBuf::alloc(rt, 0, max_m * OVERLAP_N * 4);
    let o1 = DevBuf::alloc(rt, 1, max_m * OVERLAP_N * 4);

    let seed_a0 = gen_f32_vec(max_m * OVERLAP_K, 0.11);
    let seed_a1 = gen_f32_vec(max_m * OVERLAP_K, -0.23);
    let seed_w0: Vec<f32> = gen_f32_vec(OVERLAP_K * OVERLAP_N, 0.37)
        .into_iter()
        .map(|v| v * 0.02)
        .collect();
    let seed_w1: Vec<f32> = gen_f32_vec(OVERLAP_K * OVERLAP_N, -0.41)
        .into_iter()
        .map(|v| v * 0.02)
        .collect();
    a0.upload(&seed_a0);
    a1.upload(&seed_a1);
    w0.upload(&seed_w0);
    w1.upload(&seed_w1);

    // Parity verification for row-sliced out_proj + SDMA (M=2048, S=2 and S=4).
    let check_m = OVERLAP_M_SHAPES[0];
    let check_elems = check_m * OVERLAP_N;
    launch_row_major_sgemm(
        rt, 0, &blas0, check_m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
    );
    launch_row_major_sgemm(
        rt, 1, &blas1, check_m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
    );
    p2p.all_reduce_f32_pair(
        streams.s0,
        c0.ptr,
        o0.ptr,
        streams.s1,
        c1.ptr,
        o1.ptr,
        check_elems,
    )
    .expect("seq ref");
    streams.sync();
    let mut seq_ref = vec![0.0f32; check_elems];
    o0.download(&mut seq_ref);

    for slices in [2usize, 4usize] {
        p2p.run_row_sliced_sdma_pair(
            SdmaArVariant::ExactF32,
            streams.s0,
            c0.ptr,
            o0.ptr,
            streams.s1,
            c1.ptr,
            o1.ptr,
            check_m,
            OVERLAP_N,
            slices,
            |_s, row_start, row_count| {
                let a_off = (row_start * OVERLAP_K * 4) as u64;
                let c_off = (row_start * OVERLAP_N * 4) as u64;
                launch_row_major_sgemm(
                    rt,
                    0,
                    &blas0,
                    row_count,
                    OVERLAP_N,
                    OVERLAP_K,
                    a0.ptr + a_off,
                    w0.ptr,
                    c0.ptr + c_off,
                );
                launch_row_major_sgemm(
                    rt,
                    1,
                    &blas1,
                    row_count,
                    OVERLAP_N,
                    OVERLAP_K,
                    a1.ptr + a_off,
                    w1.ptr,
                    c1.ptr + c_off,
                );
                Ok(())
            },
        )
        .expect("row_sliced exact_sdma parity");
        streams.sync();
        let mut sliced_out = vec![0.0f32; check_elems];
        o0.download(&mut sliced_out);
        let (emax, _, cos) = error_metrics(&sliced_out, &seq_ref);
        assert!(
            cos >= 0.99999,
            "row-sliced exact_sdma S={slices} parity cos={cos}"
        );
        println!(
            "Row-sliced out_proj parity (M={check_m}, S={slices}, exact_sdma): cos={cos:.7} max_diff={emax:.3e}"
        );

        p2p.run_row_sliced_sdma_pair(
            SdmaArVariant::Wht6F32,
            streams.s0,
            c0.ptr,
            o0.ptr,
            streams.s1,
            c1.ptr,
            o1.ptr,
            check_m,
            OVERLAP_N,
            slices,
            |_s, row_start, row_count| {
                let a_off = (row_start * OVERLAP_K * 4) as u64;
                let c_off = (row_start * OVERLAP_N * 4) as u64;
                launch_row_major_sgemm(
                    rt,
                    0,
                    &blas0,
                    row_count,
                    OVERLAP_N,
                    OVERLAP_K,
                    a0.ptr + a_off,
                    w0.ptr,
                    c0.ptr + c_off,
                );
                launch_row_major_sgemm(
                    rt,
                    1,
                    &blas1,
                    row_count,
                    OVERLAP_N,
                    OVERLAP_K,
                    a1.ptr + a_off,
                    w1.ptr,
                    c1.ptr + c_off,
                );
                Ok(())
            },
        )
        .expect("row_sliced wht6_sdma parity");
        streams.sync();
        o0.download(&mut sliced_out);
        let (wemax, _, wcos) = error_metrics(&sliced_out, &seq_ref);
        assert!(
            wcos >= 0.9997,
            "row-sliced wht6_sdma S={slices} parity cos={wcos}"
        );
        println!(
            "Row-sliced out_proj parity (M={check_m}, S={slices}, wht6_sdma):  cos={wcos:.7} max_diff={wemax:.3e}"
        );
    }

    println!(
        "\n=== Row-Sliced out_proj/o_proj Compute + AR Overlap (N={OVERLAP_N}, K={OVERLAP_K}, 1+3 repeats x {OVERLAP_ITERS_PER_REPEAT} iters) ==="
    );
    println!(
        "{:<6} {:<24} {:>10} {:>10} {:>10} {:>11} {:>11}",
        "M", "Variant", "Floor(us)", "Med(us)", "p99(us)", "Med(tok/s)", "1%Low(tok/s)"
    );

    let mut rows = Vec::new();
    for &m in OVERLAP_M_SHAPES {
        let elems = m * OVERLAP_N;
        rows.push(time_overlap_op(streams, m, "seq_gemm+exact_f32", || {
            launch_row_major_sgemm(
                rt, 0, &blas0, m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
            );
            launch_row_major_sgemm(
                rt, 1, &blas1, m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
            );
            p2p.all_reduce_f32_pair(
                streams.s0, c0.ptr, o0.ptr, streams.s1, c1.ptr, o1.ptr, elems,
            )
            .unwrap();
        }));
        rows.push(time_overlap_op(streams, m, "seq_gemm+wht6", || {
            launch_row_major_sgemm(
                rt, 0, &blas0, m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
            );
            launch_row_major_sgemm(
                rt, 1, &blas1, m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
            );
            p2p.all_reduce_wht6_f32_pair(
                streams.s0, c0.ptr, o0.ptr, streams.s1, c1.ptr, o1.ptr, elems,
            )
            .unwrap();
        }));
        if let Some(r) = rccl {
            rows.push(time_overlap_op(streams, m, "seq_gemm+rccl_f32", || {
                launch_row_major_sgemm(
                    rt, 0, &blas0, m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
                );
                launch_row_major_sgemm(
                    rt, 1, &blas1, m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
                );
                r.all_reduce(
                    7, c0.ptr, o0.ptr, streams.s0, c1.ptr, o1.ptr, streams.s1, elems,
                );
            }));
        }
        rows.push(time_overlap_op(streams, m, "seq_gemm+exact_sdma", || {
            launch_row_major_sgemm(
                rt, 0, &blas0, m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
            );
            launch_row_major_sgemm(
                rt, 1, &blas1, m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
            );
            p2p.all_reduce_exact_sdma_f32_pair(
                streams.s0, c0.ptr, o0.ptr, streams.s1, c1.ptr, o1.ptr, elems,
            )
            .unwrap();
        }));
        rows.push(time_overlap_op(streams, m, "seq_gemm+wht6_sdma", || {
            launch_row_major_sgemm(
                rt, 0, &blas0, m, OVERLAP_N, OVERLAP_K, a0.ptr, w0.ptr, c0.ptr,
            );
            launch_row_major_sgemm(
                rt, 1, &blas1, m, OVERLAP_N, OVERLAP_K, a1.ptr, w1.ptr, c1.ptr,
            );
            p2p.all_reduce_wht6_sdma_f32_pair(
                streams.s0, c0.ptr, o0.ptr, streams.s1, c1.ptr, o1.ptr, elems,
            )
            .unwrap();
        }));

        for (slices, label_exact, label_wht6) in [
            (2usize, "sliced_s2+exact_sdma", "sliced_s2+wht6_sdma"),
            (4usize, "sliced_s4+exact_sdma", "sliced_s4+wht6_sdma"),
        ] {
            rows.push(time_overlap_op(streams, m, label_exact, || {
                p2p.run_row_sliced_sdma_pair(
                    SdmaArVariant::ExactF32,
                    streams.s0,
                    c0.ptr,
                    o0.ptr,
                    streams.s1,
                    c1.ptr,
                    o1.ptr,
                    m,
                    OVERLAP_N,
                    slices,
                    |_s, row_start, row_count| {
                        let a_off = (row_start * OVERLAP_K * 4) as u64;
                        let c_off = (row_start * OVERLAP_N * 4) as u64;
                        launch_row_major_sgemm(
                            rt,
                            0,
                            &blas0,
                            row_count,
                            OVERLAP_N,
                            OVERLAP_K,
                            a0.ptr + a_off,
                            w0.ptr,
                            c0.ptr + c_off,
                        );
                        launch_row_major_sgemm(
                            rt,
                            1,
                            &blas1,
                            row_count,
                            OVERLAP_N,
                            OVERLAP_K,
                            a1.ptr + a_off,
                            w1.ptr,
                            c1.ptr + c_off,
                        );
                        Ok(())
                    },
                )
                .unwrap();
            }));
            rows.push(time_overlap_op(streams, m, label_wht6, || {
                p2p.run_row_sliced_sdma_pair(
                    SdmaArVariant::Wht6F32,
                    streams.s0,
                    c0.ptr,
                    o0.ptr,
                    streams.s1,
                    c1.ptr,
                    o1.ptr,
                    m,
                    OVERLAP_N,
                    slices,
                    |_s, row_start, row_count| {
                        let a_off = (row_start * OVERLAP_K * 4) as u64;
                        let c_off = (row_start * OVERLAP_N * 4) as u64;
                        launch_row_major_sgemm(
                            rt,
                            0,
                            &blas0,
                            row_count,
                            OVERLAP_N,
                            OVERLAP_K,
                            a0.ptr + a_off,
                            w0.ptr,
                            c0.ptr + c_off,
                        );
                        launch_row_major_sgemm(
                            rt,
                            1,
                            &blas1,
                            row_count,
                            OVERLAP_N,
                            OVERLAP_K,
                            a1.ptr + a_off,
                            w1.ptr,
                            c1.ptr + c_off,
                        );
                        Ok(())
                    },
                )
                .unwrap();
            }));
        }
    }

    for row in &rows {
        println!(
            "{:<6} {:<24} {:>10.2} {:>10.2} {:>10.2} {:>11.2} {:>11.2}",
            row.m,
            row.variant,
            row.floor_us,
            row.median_us,
            row.p99_us,
            row.med_tok_s,
            row.p01_tok_s
        );
    }
}

fn main() {
    let Some(rt) = HipRuntime::load() else {
        println!("ROCm not available on this host — exiting.");
        return;
    };
    unsafe {
        (rt.hip_init)(0).ok().expect("hipInit");
    }
    let mut count: c_int = 0;
    unsafe { (rt.hip_get_device_count)(&mut count).ok() }.expect("hipGetDeviceCount");
    println!("HIP visible devices: {count}");
    for d in 0..count {
        let bdf = rt.device_pci_bus_id(d).unwrap_or_else(|| "unknown".into());
        let _ = rt.set_device(d);
        let arch = rt
            .device_gcn_arch_name()
            .unwrap_or_else(|| "unknown".into());
        println!("  dev {d}: bdf={bdf} arch={arch}");
    }
    if count < 2 {
        println!("Need >= 2 visible HIP devices for TP=2 P2P bench — exiting.");
        return;
    }
    let can01 = rt.can_access_peer(0, 1).unwrap_or(false);
    let can10 = rt.can_access_peer(1, 0).unwrap_or(false);
    println!("Peer access: 0->1={can01}, 1->0={can10}");
    if !can01 || !can10 {
        println!("P2P peer access unavailable — exiting.");
        return;
    }

    let p2p = P2pAllReduce2Rank::new_in_process(rt.clone(), 0, 1, BENCH_SLOT_BYTES)
        .expect("P2pAllReduce2Rank::new_in_process");
    let streams = StreamPair::new(&rt);

    run_parity(&rt, &p2p, &streams);

    let max_bytes = SIZES.last().unwrap().1;
    let x0_buf = DevBuf::alloc(&rt, 0, max_bytes);
    let x1_buf = DevBuf::alloc(&rt, 1, max_bytes);
    let o0_buf = DevBuf::alloc(&rt, 0, max_bytes);
    let o1_buf = DevBuf::alloc(&rt, 1, max_bytes);
    let res0_buf = DevBuf::alloc(&rt, 0, max_bytes);
    let res1_buf = DevBuf::alloc(&rt, 1, max_bytes);
    let g0_buf = DevBuf::alloc(&rt, 0, 4096 * 4);
    let g1_buf = DevBuf::alloc(&rt, 1, 4096 * 4);

    let seed_f32 = gen_f32_vec(max_bytes / 4, 0.5);
    x0_buf.upload(&seed_f32);
    x1_buf.upload(&seed_f32);
    res0_buf.upload(&seed_f32);
    res1_buf.upload(&seed_f32);
    let gamma = vec![1.0f32; 4096];
    g0_buf.upload(&gamma);
    g1_buf.upload(&gamma);

    let rccl = RcclPair::try_new();
    println!(
        "\nRCCL baseline: {}",
        if rccl.is_some() {
            "enabled (librccl loaded)"
        } else {
            "unavailable"
        }
    );

    println!(
        "\n=== Performance (1+3 warm floor, {ITERS_PER_REPEAT} iters/repeat + per-iter Med/p99) ==="
    );
    println!(
        "{:<8} {:<20} {:>10} {:>10} {:>10} {:>12} {:>29} {:>11}",
        "Size",
        "Variant",
        "Floor(us)",
        "Med(us)",
        "p99(us)",
        "Bidir(GB/s)",
        "Repeats(us)",
        "80x(ms/tok)"
    );

    let mut all_rows = Vec::new();
    for &(label, bytes) in SIZES {
        let n_f32 = bytes / 4;
        let n_bf16 = bytes / 2;
        let hidden = if n_f32 <= 1024 { n_f32 } else { 2048 };
        let rows = n_f32 / hidden;

        all_rows.push(time_op(&streams, bytes, "exact_f32", label, || {
            p2p.all_reduce_f32_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
            )
            .unwrap();
        }));
        all_rows.push(time_op(&streams, bytes, "exact_bf16", label, || {
            p2p.all_reduce_bf16_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_bf16,
            )
            .unwrap();
        }));
        all_rows.push(time_op(
            &streams,
            bytes,
            "fused_ar_res_rmsnorm",
            label,
            || {
                p2p.all_reduce_res_rmsnorm_f32_pair(
                    streams.s0,
                    x0_buf.ptr,
                    res0_buf.ptr,
                    g0_buf.ptr,
                    None,
                    o0_buf.ptr,
                    None,
                    streams.s1,
                    x1_buf.ptr,
                    res1_buf.ptr,
                    g1_buf.ptr,
                    None,
                    o1_buf.ptr,
                    None,
                    rows,
                    hidden,
                    1e-6,
                )
                .unwrap();
            },
        ));
        all_rows.push(time_op(&streams, bytes, "wht6", label, || {
            p2p.all_reduce_wht6_f32_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
            )
            .unwrap();
        }));
        all_rows.push(time_op(&streams, bytes, "exact_sdma_f32", label, || {
            p2p.all_reduce_exact_sdma_f32_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
            )
            .unwrap();
        }));
        all_rows.push(time_op(&streams, bytes, "exact_sdma_bf16", label, || {
            p2p.all_reduce_exact_sdma_bf16_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_bf16,
            )
            .unwrap();
        }));
        all_rows.push(time_op(&streams, bytes, "wht6_sdma", label, || {
            p2p.all_reduce_wht6_sdma_f32_pair(
                streams.s0, x0_buf.ptr, o0_buf.ptr, streams.s1, x1_buf.ptr, o1_buf.ptr, n_f32,
            )
            .unwrap();
        }));

        if let Some(ref r) = rccl {
            all_rows.push(time_op(&streams, bytes, "rccl_f32", label, || {
                r.all_reduce(
                    7, // ncclFloat32
                    x0_buf.ptr, o0_buf.ptr, streams.s0, x1_buf.ptr, o1_buf.ptr, streams.s1, n_f32,
                );
            }));
            all_rows.push(time_op(&streams, bytes, "rccl_bf16", label, || {
                r.all_reduce(
                    9, // ncclBfloat16
                    x0_buf.ptr, o0_buf.ptr, streams.s0, x1_buf.ptr, o1_buf.ptr, streams.s1, n_bf16,
                );
            }));
        }
    }

    for row in &all_rows {
        let budget_ms = row.floor_us * (QWEN4_AR_CALLS_PER_TOKEN as f64) / 1000.0;
        let _ = row.bytes;
        println!(
            "{:<8} {:<20} {:>10.2} {:>10.2} {:>10.2} {:>12.2}   [{:>7.2}, {:>7.2}, {:>7.2}] {:>11.3}",
            row.label,
            row.variant,
            row.floor_us,
            row.median_us,
            row.p99_us,
            row.bidir_gb_s,
            row.repeats_us[0],
            row.repeats_us[1],
            row.repeats_us[2],
            budget_ms
        );
    }

    println!("\n=== 80-Call 40-Layer Qwen4 Budget Summary (ms/token) ===");
    println!("Decode (4 KiB, 8 KiB) and Prefill (256 KiB, 1 MiB, 4 MiB, 8 MiB):");
    for target in ["4 KiB", "8 KiB", "256 KiB", "1 MiB", "4 MiB", "8 MiB"] {
        let parts: Vec<String> = all_rows
            .iter()
            .filter(|r| r.label == target)
            .map(|r| {
                format!(
                    "{}={:.3}ms ({:.2}us)",
                    r.variant,
                    r.floor_us * 80.0 / 1000.0,
                    r.floor_us
                )
            })
            .collect();
        println!("  {target:<8}: {}", parts.join(" | "));
    }

    run_row_sliced_overlap_suite(&rt, &p2p, &streams, rccl.as_ref());
}
