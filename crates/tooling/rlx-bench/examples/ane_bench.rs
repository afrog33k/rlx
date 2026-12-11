// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! M2 Ultra (Mac14,14) 32-Core ANE (`MLProgram` FP16) vs 60-Core Metal GPU
//! `1+3` warm-floor micro-benchmark + 800 GB/s DRAM contention test.
//!
//! Run:
//!   cargo +1.99.1 run --offline --release -p rlx-bench \
//!     --features metal,coreml --example ane_bench

#[cfg(all(feature = "metal", feature = "coreml", target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    use rlx_coreml::{ComputeUnits, CoremlExecutable, LowerOptions, ane_available, chip_info};
    use rlx_ir::{DType, Graph, Op, Shape};
    use rlx_metal::device::metal_device;
    use rlx_metal::kernels::kernels as metal_kernels;
    use rlx_metal::mtl::{MTLDispatchType, MTLResourceOptions, MTLSize};
    use rlx_runtime::{Device, Session};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    let _s1 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
    let _s2 = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");

    let ci = chip_info();
    let mdev = metal_device().expect("Metal device required");
    println!(
        "Host: brand='{}' model='{}' os='{}' ane_avail={} metal='{}'",
        ci.brand,
        ci.model,
        ci.os_version,
        ane_available(),
        mdev.device.name()
    );

    fn make_vec(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i % 251) as f32 - 125.0) * 0.002) * seed)
            .collect()
    }

    fn build_mm_chain(m: usize, dims: &[(usize, usize)]) -> (Graph, Vec<(String, Vec<f32>)>) {
        let mut g = Graph::new("mm_chain");
        let k0 = dims[0].0;
        let mut cur = g.input("x", Shape::new(&[m, k0], DType::F32));
        let mut params = Vec::with_capacity(dims.len());
        for (i, &(k, n)) in dims.iter().enumerate() {
            let pname = format!("w{i}");
            let w = g.param(&pname, Shape::new(&[k, n], DType::F32));
            cur = g.matmul(cur, w, Shape::new(&[m, n], DType::F32));
            params.push((pname, make_vec(k * n, 1.0 + (i as f32) * 0.01)));
        }
        g.set_outputs(vec![cur]);
        (g, params)
    }

    fn build_mm_chain_metal_f16(
        m: usize,
        dims: &[(usize, usize)],
    ) -> (Graph, Vec<(String, Vec<f32>)>) {
        let mut g = Graph::new("mm_chain_f16w");
        let k0 = dims[0].0;
        let mut cur = g.input("x", Shape::new(&[m, k0], DType::F32));
        let mut params = Vec::with_capacity(dims.len());
        for (i, &(k, n)) in dims.iter().enumerate() {
            let pname = format!("w{i}");
            let w = g.param(&pname, Shape::new(&[k, n], DType::F16));
            cur = g.matmul(cur, w, Shape::new(&[m, n], DType::F32));
            params.push((pname, make_vec(k * n, 1.0 + (i as f32) * 0.01)));
        }
        g.set_outputs(vec![cur]);
        (g, params)
    }

    fn build_conv1x1_chain(m: usize, dims: &[(usize, usize)]) -> (Graph, Vec<(String, Vec<f32>)>) {
        let mut g = Graph::new("conv1x1_chain");
        let k0 = dims[0].0;
        let mut cur = g.input("x", Shape::new(&[1, k0, 1, m], DType::F32));
        let mut params = Vec::with_capacity(dims.len());
        for (i, &(k, n)) in dims.iter().enumerate() {
            let pname = format!("w{i}");
            let w = g.param(&pname, Shape::new(&[n, k, 1, 1], DType::F32));
            cur = g.add_node(
                Op::Conv {
                    kernel_size: vec![1, 1],
                    stride: vec![1, 1],
                    padding: vec![0, 0],
                    dilation: vec![1, 1],
                    groups: 1,
                },
                vec![cur, w],
                Shape::new(&[1, n, 1, m], DType::F32),
            );
            params.push((pname, make_vec(n * k, 1.0 + (i as f32) * 0.01)));
        }
        g.set_outputs(vec![cur]);
        (g, params)
    }

    fn flops_of(m: usize, dims: &[(usize, usize)]) -> f64 {
        dims.iter()
            .map(|&(k, n)| 2.0 * (m as f64) * (k as f64) * (n as f64))
            .sum()
    }

    fn summarize_1p3(mut times_s: Vec<f64>, flops: f64) -> (f64, f64, f64) {
        times_s.sort_by(f64::total_cmp);
        let min_s = times_s[0];
        let med_s = times_s[1];
        let tf_med = flops / med_s / 1e12;
        (min_s * 1e3, med_s * 1e3, tf_med)
    }

    fn bench_ane(label: &str, m: usize, dims: &[(usize, usize)], conv1x1: bool) -> anyhow::Result<()> {
        let (g, params) = if conv1x1 {
            build_conv1x1_chain(m, dims)
        } else {
            build_mm_chain(m, dims)
        };
        let opts = LowerOptions {
            float_dtype: DType::F16,
            flexible_inputs: false,
            ondevice_dequant: true,
            q1_mode: None,
        };
        let mut exe = CoremlExecutable::compile_with_options(
            g,
            ComputeUnits::CpuAndNeuralEngine,
            opts,
        );
        for (name, data) in &params {
            exe.set_param(name, data);
        }
        exe.finalize()?;
        let plan = exe.compute_plan()?.unwrap_or([-1, -1, -1, -1]);
        let x = make_vec(m * dims[0].0, 0.75);
        // 1 warmup + 3 timed
        let _ = exe.run(&[("x", &x)])?;
        let mut times = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let out = exe.run(&[("x", &x)])?;
            times.push(t0.elapsed().as_secs_f64());
            std::hint::black_box(&out);
        }
        let (min_ms, med_ms, tf) = summarize_1p3(times, flops_of(m, dims));
        println!(
            "ANE   | {label:<34} | plan(cpu={},gpu={},ane={},unk={}) | min={min_ms:7.3} ms | med={med_ms:7.3} ms | {tf:6.2} TF",
            plan[0], plan[1], plan[2], plan[3]
        );
        Ok(())
    }

    fn bench_metal(label: &str, m: usize, dims: &[(usize, usize)], conv1x1: bool) {
        let (g, params) = if conv1x1 {
            build_conv1x1_chain(m, dims)
        } else {
            build_mm_chain_metal_f16(m, dims)
        };
        let mut exe = Session::new(Device::Metal).compile(g);
        for (name, data) in &params {
            exe.set_param(name, data);
        }
        let x = make_vec(m * dims[0].0, 0.75);
        let _ = exe.run(&[("x", &x)]);
        let mut times = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let out = exe.run(&[("x", &x)]);
            times.push(t0.elapsed().as_secs_f64());
            std::hint::black_box(&out);
        }
        let (min_ms, med_ms, tf) = summarize_1p3(times, flops_of(m, dims));
        println!(
            "METAL | {label:<34} | min={min_ms:7.3} ms | med={med_ms:7.3} ms | {tf:6.2} TF"
        );
    }

    println!("\n=== 1. DFlash2 Shapes (M=8) ===");
    let d_2048_1l = [(2048, 2048)];
    let d_2048_5l = [(2048, 2048); 5];
    let d_up_down_5x: Vec<(usize, usize)> = (0..5).flat_map(|_| [(2048, 6144), (6144, 2048)]).collect();
    for (name, m, dims) in [
        ("DFlash2 8x2048x2048 1L conv1x1", 8usize, &d_2048_1l[..]),
        ("DFlash2 8x2048x2048 5L conv1x1", 8, &d_2048_5l[..]),
        ("DFlash2 8x2048x6144 5x up+dn c1x1", 8, &d_up_down_5x[..]),
    ] {
        bench_ane(name, m, dims, true)?;
    }
    for (name, m, dims) in [
        ("DFlash2 8x2048x2048 1L mm", 8usize, &d_2048_1l[..]),
        ("DFlash2 8x2048x2048 5L mm", 8, &d_2048_5l[..]),
        ("DFlash2 8x2048x6144 5x up+dn mm", 8, &d_up_down_5x[..]),
    ] {
        bench_ane(name, m, dims, false)?;
    }
    for (name, m, dims, c1x1) in [
        ("DFlash2 8x2048x2048 1L conv1x1", 8usize, &d_2048_1l[..], true),
        ("DFlash2 8x2048x2048 1L mm(f16w)", 8, &d_2048_1l[..], false),
        ("DFlash2 8x2048x2048 5L mm(f16w)", 8, &d_2048_5l[..], false),
        ("DFlash2 8x2048x6144 5x ud mm(f16w)", 8, &d_up_down_5x[..], false),
    ] {
        std::thread::sleep(std::time::Duration::from_secs(3));
        bench_metal(name, m, dims, c1x1);
    }

    println!("\n=== 2. Dense Prefill Shapes (64/256/512 x 2048 x 2048/6144 + 16L) ===");
    for &m in &[64usize, 256, 512] {
        for &n in &[2048usize, 6144] {
            let dims = [(2048, n)];
            bench_ane(&format!("prefill {m}x2048x{n} conv1x1"), m, &dims, true)?;
            bench_ane(&format!("prefill {m}x2048x{n} mm"), m, &dims, false)?;
            std::thread::sleep(std::time::Duration::from_secs(3));
            bench_metal(&format!("prefill {m}x2048x{n} conv1x1"), m, &dims, true);
            std::thread::sleep(std::time::Duration::from_secs(3));
            bench_metal(&format!("prefill {m}x2048x{n} mm(f16w)"), m, &dims, false);
        }
    }
    let d_16l = vec![(2048, 2048); 16];
    bench_ane("16L conv1x1 256x2048x2048", 256, &d_16l, true)?;
    std::thread::sleep(std::time::Duration::from_secs(3));
    bench_metal("16L mm(f16w) 256x2048x2048", 256, &d_16l, false);

    println!("\n=== 3. Qwen4 ViT 256x1152x4304 ===");
    let vit = [(1152, 4304)];
    bench_ane("ViT 256x1152x4304 conv1x1", 256, &vit, true)?;
    bench_ane("ViT 256x1152x4304 mm", 256, &vit, false)?;
    std::thread::sleep(std::time::Duration::from_secs(3));
    bench_metal("ViT 256x1152x4304 conv1x1", 256, &vit, true);
    std::thread::sleep(std::time::Duration::from_secs(3));
    bench_metal("ViT 256x1152x4304 mm(f16w)", 256, &vit, false);

    println!("\n=== 4. M2 Ultra 800 GB/s DRAM Contention Test (copy_f32x4 + gemv_f16w_splitk) ===");
    let kk = metal_kernels();
    let copy_elems: usize = 32 * 1024 * 1024; // 128 MiB per buffer -> 256 MiB R+W per dispatch
    let copy_bytes_per_buf = copy_elems * 4;
    let copy_arena = mdev.device.new_buffer((copy_bytes_per_buf * 2) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        let ptr = copy_arena.contents() as *mut u32;
        for i in 0..(copy_elems) {
            *ptr.add(i) = (i as u32).wrapping_mul(2654435761) | 1;
        }
    }
    let gemv_k: u32 = 4096;
    let gemv_n: u32 = 16384;
    let gemv_a = mdev.device.new_buffer((gemv_k as u64) * 4, MTLResourceOptions::StorageModeShared);
    let gemv_b = mdev.device.new_buffer((gemv_k as u64) * (gemv_n as u64) * 2, MTLResourceOptions::StorageModeShared);
    let gemv_c = mdev.device.new_buffer((gemv_n as u64) * 4, MTLResourceOptions::StorageModeShared);
    unsafe {
        let pa = gemv_a.contents() as *mut f32;
        for i in 0..(gemv_k as usize) {
            *pa.add(i) = ((i % 97) as f32 - 48.0) * 0.01;
        }
        let pb = gemv_b.contents() as *mut u16;
        let blen = (gemv_k as usize) * (gemv_n as usize);
        for i in 0..blen {
            *pb.add(i) = 0x3800u16.wrapping_add((i & 0xFF) as u16); // valid non-zero f16s near 0.5..1.0
        }
    }
    let reps: usize = 16;
    let copy_total_bytes = (copy_bytes_per_buf * 2 * reps) as f64;
    let gemv_total_bytes = ((gemv_k as usize) * (gemv_n as usize) * 2 * reps) as f64;
    let combined_bytes = copy_total_bytes + gemv_total_bytes;

    let run_metal_bw = |mode: u8| -> (f64, f64) {
        let exec = || {
            let cb = mdev.queue.new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
            if mode == 0 || mode == 2 {
                enc.set_compute_pipeline_state(&kk.copy_f32x4);
                let dst_off: u64 = copy_bytes_per_buf as u64;
                let src_off: u64 = 0;
                let n4: u32 = (copy_elems / 4) as u32;
                let tg_w = kk.copy_f32x4.thread_execution_width().min(n4 as u64).max(1);
                for _ in 0..reps {
                    enc.set_buffer(0, Some(&copy_arena), 0);
                    enc.set_bytes(1, 8, &dst_off as *const u64 as *const _);
                    enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
                    enc.set_bytes(3, 4, &n4 as *const u32 as *const _);
                    enc.dispatch_threads(MTLSize { width: n4 as u64, height: 1, depth: 1 }, MTLSize { width: tg_w, height: 1, depth: 1 });
                }
            }
            if mode == 1 || mode == 2 {
                enc.set_compute_pipeline_state(&kk.gemv_f16w_splitk);
                for _ in 0..reps {
                    enc.set_buffer(0, Some(&gemv_a), 0);
                    enc.set_buffer(1, Some(&gemv_b), 0);
                    enc.set_buffer(2, Some(&gemv_c), 0);
                    enc.set_bytes(3, 4, &gemv_k as *const u32 as *const _);
                    enc.set_bytes(4, 4, &gemv_n as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize { width: (gemv_n as u64).div_ceil(64), height: 1, depth: 1 },
                        MTLSize { width: 32, height: 32, depth: 1 },
                    );
                }
            }
            enc.end_encoding();
            let t0 = Instant::now();
            cb.commit();
            cb.wait_until_completed();
            t0.elapsed().as_secs_f64()
        };
        let _ = exec(); // 1 warmup
        let mut ts = [0.0f64; 3];
        for t in &mut ts {
            *t = exec();
        }
        ts.sort_by(f64::total_cmp);
        let bytes = match mode {
            0 => copy_total_bytes,
            1 => gemv_total_bytes,
            _ => combined_bytes,
        };
        // Return (median_ms, median_GB_s)
        (ts[1] * 1e3, bytes / ts[1] / 1e9)
    };

    std::thread::sleep(std::time::Duration::from_secs(3));
    let (copy_ms_a, copy_gbs_a) = run_metal_bw(0);
    std::thread::sleep(std::time::Duration::from_secs(3));
    let (gemv_ms_a, gemv_gbs_a) = run_metal_bw(1);
    std::thread::sleep(std::time::Duration::from_secs(3));
    let (comb_ms_a, comb_gbs_a) = run_metal_bw(2);
    println!("ALONE     | copy_f32x4 (4.29 GB)   | med={copy_ms_a:7.3} ms | {copy_gbs_a:6.1} GB/s");
    println!("ALONE     | gemv_f16w_splitk (2.15G)| med={gemv_ms_a:7.3} ms | {gemv_gbs_a:6.1} GB/s");
    println!("ALONE     | combined (6.44 GB)     | med={comb_ms_a:7.3} ms | {comb_gbs_a:6.1} GB/s");

    // Continuous ANE 16L conv1x1 256x2048x2048 hammering DRAM while Metal runs
    let stop = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(AtomicBool::new(false));
    let ane_iters = Arc::new(AtomicU64::new(0));
    let stop_c = Arc::clone(&stop);
    let ready_c = Arc::clone(&ready);
    let iters_c = Arc::clone(&ane_iters);
    let d_16l_bg = d_16l.clone();
    let handle = std::thread::spawn(move || -> anyhow::Result<()> {
        let (g_bg, p_bg) = build_conv1x1_chain(256, &d_16l_bg);
        let mut exe_bg = CoremlExecutable::compile_with_options(
            g_bg,
            ComputeUnits::CpuAndNeuralEngine,
            LowerOptions {
                float_dtype: DType::F16,
                flexible_inputs: false,
                ondevice_dequant: true,
                q1_mode: None,
            },
        );
        for (name, data) in &p_bg {
            exe_bg.set_param(name, data);
        }
        exe_bg.finalize()?;
        let x_bg = make_vec(256 * 2048, 0.75);
        for _ in 0..3 {
            let _ = exe_bg.run(&[("x", &x_bg)])?;
        }
        ready_c.store(true, Ordering::Release);
        while !stop_c.load(Ordering::Acquire) {
            let _ = exe_bg.run(&[("x", &x_bg)])?;
            iters_c.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    });
    while !ready.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let (copy_ms_c, copy_gbs_c) = run_metal_bw(0);
    std::thread::sleep(std::time::Duration::from_secs(1));
    let (gemv_ms_c, gemv_gbs_c) = run_metal_bw(1);
    std::thread::sleep(std::time::Duration::from_secs(1));
    let (comb_ms_c, comb_gbs_c) = run_metal_bw(2);
    stop.store(true, Ordering::Release);
    handle.join().map_err(|_| anyhow::anyhow!("ANE bg thread panicked"))??;
    let total_ane_bg = ane_iters.load(Ordering::Relaxed);
    println!("CONTENDED | copy_f32x4 (4.29 GB)   | med={copy_ms_c:7.3} ms | {copy_gbs_c:6.1} GB/s ({:+.1}% vs alone)", (copy_gbs_c - copy_gbs_a) / copy_gbs_a * 100.0);
    println!("CONTENDED | gemv_f16w_splitk (2.15G)| med={gemv_ms_c:7.3} ms | {gemv_gbs_c:6.1} GB/s ({:+.1}% vs alone)", (gemv_gbs_c - gemv_gbs_a) / gemv_gbs_a * 100.0);
    println!("CONTENDED | combined (6.44 GB)     | med={comb_ms_c:7.3} ms | {comb_gbs_c:6.1} GB/s ({:+.1}% vs alone) | ANE bg iters={total_ane_bg}", (comb_gbs_c - comb_gbs_a) / comb_gbs_a * 100.0);

    Ok(())
}

#[cfg(not(all(feature = "metal", feature = "coreml", target_os = "macos")))]
fn main() {
    eprintln!("ane_bench requires --features metal,coreml on macOS");
}
