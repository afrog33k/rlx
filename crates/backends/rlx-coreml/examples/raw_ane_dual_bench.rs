// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: MIT OR Apache-2.0
// Experimental raw-ANE single-die and M2 Ultra dual-die benchmark.

#[cfg(all(
    target_vendor = "apple",
    not(target_os = "watchos"),
    feature = "experimental-raw-ane"
))]
mod imp {
    use rlx_coreml::chip_info;
    use rlx_coreml::raw_ane::{
        RawAneModel, build_dflash2_mil, build_prefill_dense_mil, build_shared_expert_mil,
    };
    use std::sync::Barrier;
    use std::time::{Duration, Instant};

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn make_input(in_c: usize, seq: usize) -> Vec<f32> {
        (0..in_c * seq)
            .map(|k| (((k * 13) % 97) as f32 - 48.0) * 0.002)
            .collect()
    }

    fn run_single(
        mode: &str,
        instance: i32,
        mil: &str,
        blob: &[u8],
        in_c: usize,
        out_c: usize,
        seq: usize,
        params: usize,
        bytes_per_param: f64,
        warmup: usize,
        iters: usize,
        duration_secs: Option<f64>,
        duty_interval_ms: f64,
    ) {
        let t0 = Instant::now();
        let mut model =
            RawAneModel::compile_single(mil, blob, in_c, out_c, seq, instance).expect("compile");
        let x = make_input(in_c, seq);
        model.write_input_f16(&x);
        model.eval().expect("first eval");
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        for _ in 0..warmup {
            model.eval().expect("warmup eval");
        }
        eprintln!("[ane-bench-ready]");

        let mut samples = Vec::with_capacity(iters);
        if let Some(secs) = duration_secs {
            let wall = Instant::now();
            while wall.elapsed().as_secs_f64() < secs {
                let ts = Instant::now();
                model.eval().expect("timed eval");
                let dt_ms = ts.elapsed().as_secs_f64() * 1e3;
                samples.push(dt_ms);
                if duty_interval_ms > dt_ms {
                    std::thread::sleep(Duration::from_secs_f64((duty_interval_ms - dt_ms) / 1e3));
                }
            }
        } else {
            for _ in 0..iters {
                let ts = Instant::now();
                model.eval().expect("timed eval");
                let dt_ms = ts.elapsed().as_secs_f64() * 1e3;
                samples.push(dt_ms);
                if duty_interval_ms > dt_ms {
                    std::thread::sleep(Duration::from_secs_f64((duty_interval_ms - dt_ms) / 1e3));
                }
            }
        }
        let sample0 = model.read_output_f16_first();
        assert!(sample0.is_finite(), "non-finite sample0={sample0}");
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&samples, 0.50);
        let p95 = percentile(&samples, 0.95);
        let min_ms = samples[0];
        let mean_ms = samples.iter().sum::<f64>() / (samples.len().max(1) as f64);
        let param_bytes = (params as f64) * bytes_per_param;
        let flops = 2.0 * (seq as f64) * (params as f64);
        let gb_s = (param_bytes / 1e9) / (p50 / 1e3);
        let tflops = (flops / 1e12) / (p50 / 1e3);
        let info = chip_info();
        println!(
            "{{\"mode\":\"{mode}\",\"dual\":false,\"instance\":{instance},\"chip\":\"{}\",\"model\":\"{}\",\"os\":\"{}\",\"seq\":{seq},\"compile_ms\":{compile_ms:.2},\"iters\":{},\"min_ms\":{min_ms:.3},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\"mean_ms\":{mean_ms:.3},\"params\":{params},\"param_mib\":{:.2},\"effective_gb_s\":{gb_s:.2},\"effective_tflops\":{tflops:.3},\"sample0\":{sample0:.6}}}",
            info.brand,
            info.model,
            info.os_version,
            samples.len(),
            param_bytes / (1024.0 * 1024.0)
        );
    }

    fn run_dual(
        mode: &str,
        mil: &str,
        blob: &[u8],
        in_c: usize,
        out_c: usize,
        seq: usize,
        die_params: usize,
        bytes_per_param: f64,
        warmup: usize,
        iters: usize,
        duration_secs: Option<f64>,
        duty_interval_ms: f64,
    ) {
        let t0 = Instant::now();
        let (mut m0, mut m1) =
            RawAneModel::compile_pair(mil, blob, in_c, out_c, seq).expect("compile_pair");
        let x = make_input(in_c, seq);
        m0.write_input_f16(&x);
        m1.write_input_f16(&x);
        m0.eval().expect("m0 init eval");
        m1.eval().expect("m1 init eval");
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        for _ in 0..warmup {
            std::thread::scope(|s| {
                let h0 = s.spawn(|| m0.eval().expect("m0 warmup"));
                let h1 = s.spawn(|| m1.eval().expect("m1 warmup"));
                h0.join().unwrap();
                h1.join().unwrap();
            });
        }
        eprintln!("[ane-bench-ready]");

        let mut wall_samples = Vec::with_capacity(iters);
        let mut die0_samples = Vec::with_capacity(iters);
        let mut die1_samples = Vec::with_capacity(iters);

        let mut i = 0usize;
        let t_wall = Instant::now();
        loop {
            if let Some(secs) = duration_secs {
                if t_wall.elapsed().as_secs_f64() >= secs {
                    break;
                }
            } else if i >= iters {
                break;
            }
            let b = Barrier::new(2);
            let (d0_ms, d1_ms, w_ms) = std::thread::scope(|s| {
                let b_ref = &b;
                let m0_ref = &m0;
                let m1_ref = &m1;
                let ts_wall = Instant::now();
                let h0 = s.spawn(move || {
                    b_ref.wait();
                    let ts = Instant::now();
                    m0_ref.eval().expect("m0 eval");
                    ts.elapsed().as_secs_f64() * 1e3
                });
                let h1 = s.spawn(move || {
                    b_ref.wait();
                    let ts = Instant::now();
                    m1_ref.eval().expect("m1 eval");
                    ts.elapsed().as_secs_f64() * 1e3
                });
                let d0 = h0.join().unwrap();
                let d1 = h1.join().unwrap();
                let w = ts_wall.elapsed().as_secs_f64() * 1e3;
                (d0, d1, w)
            });
            wall_samples.push(w_ms);
            die0_samples.push(d0_ms);
            die1_samples.push(d1_ms);
            if duty_interval_ms > w_ms {
                std::thread::sleep(Duration::from_secs_f64((duty_interval_ms - w_ms) / 1e3));
            }
            i += 1;
        }

        let s0 = m0.read_output_f16_first();
        let s1 = m1.read_output_f16_first();
        assert!(s0.is_finite() && s1.is_finite(), "non-finite sample s0={s0} s1={s1}");

        wall_samples.sort_by(|a, b| a.total_cmp(b));
        die0_samples.sort_by(|a, b| a.total_cmp(b));
        die1_samples.sort_by(|a, b| a.total_cmp(b));

        let p50 = percentile(&wall_samples, 0.50);
        let p95 = percentile(&wall_samples, 0.95);
        let min_ms = wall_samples[0];
        let mean_ms = wall_samples.iter().sum::<f64>() / (wall_samples.len().max(1) as f64);
        let d0_p50 = percentile(&die0_samples, 0.50);
        let d1_p50 = percentile(&die1_samples, 0.50);

        let total_params = die_params * 2;
        let total_bytes = (total_params as f64) * bytes_per_param;
        let total_flops = 2.0 * (seq as f64) * (total_params as f64);
        let gb_s = (total_bytes / 1e9) / (p50 / 1e3);
        let tflops = (total_flops / 1e12) / (p50 / 1e3);
        let info = chip_info();
        println!(
            "{{\"mode\":\"{mode}\",\"dual\":true,\"instances\":[1,2],\"chip\":\"{}\",\"model\":\"{}\",\"os\":\"{}\",\"seq\":{seq},\"compile_ms\":{compile_ms:.2},\"iters\":{},\"min_ms\":{min_ms:.3},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\"mean_ms\":{mean_ms:.3},\"die0_p50_ms\":{d0_p50:.3},\"die1_p50_ms\":{d1_p50:.3},\"total_params\":{total_params},\"total_param_mib\":{:.2},\"effective_gb_s\":{gb_s:.2},\"effective_tflops\":{tflops:.3},\"sample0\":{s0:.6},\"sample1\":{s1:.6}}}",
            info.brand,
            info.model,
            info.os_version,
            wall_samples.len(),
            total_bytes / (1024.0 * 1024.0)
        );
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let mut mode = "dflash-int8".to_string();
        let mut instance: i32 = 0;
        let mut iters: usize = 50;
        let mut warmup: usize = 10;
        let mut duration_secs: Option<f64> = None;
        let mut duty_interval_ms: f64 = 0.0;

        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--mode" if i + 1 < args.len() => {
                    mode = args[i + 1].clone();
                    i += 2;
                }
                "--instance" if i + 1 < args.len() => {
                    instance = args[i + 1].parse().expect("--instance");
                    i += 2;
                }
                "--iters" if i + 1 < args.len() => {
                    iters = args[i + 1].parse().expect("--iters");
                    i += 2;
                }
                "--warmup" if i + 1 < args.len() => {
                    warmup = args[i + 1].parse().expect("--warmup");
                    i += 2;
                }
                "--duration-secs" if i + 1 < args.len() => {
                    duration_secs = Some(args[i + 1].parse().expect("--duration-secs"));
                    i += 2;
                }
                "--duty-interval-ms" if i + 1 < args.len() => {
                    duty_interval_ms = args[i + 1].parse().expect("--duty-interval-ms");
                    i += 2;
                }
                other => panic!("unknown arg: {other}"),
            }
        }

        match mode.as_str() {
            "dflash-fp16" => {
                let (mil, blob, ic, oc, p) = build_dflash2_mil(8, 5, false, 1, 7);
                run_single(&mode, instance, &mil, &blob, ic, oc, 8, p, 2.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "dflash-int8" => {
                let (mil, blob, ic, oc, p) = build_dflash2_mil(8, 5, true, 1, 7);
                run_single(&mode, instance, &mil, &blob, ic, oc, 8, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "dflash-dual-parallel" => {
                let (mil, blob, ic, oc, p) = build_dflash2_mil(8, 5, true, 1, 7);
                run_dual(&mode, &mil, &blob, ic, oc, 8, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "dflash-dual-tp2" => {
                let (mil, blob, ic, oc, p) = build_dflash2_mil(8, 5, true, 2, 7);
                run_dual(&mode, &mil, &blob, ic, oc, 8, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "shared-expert-1die" => {
                let (mil, blob, ic, oc, p) = build_shared_expert_mil(8, 40, true, 1, 13);
                run_single(&mode, instance, &mil, &blob, ic, oc, 8, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "shared-expert-2die" => {
                let (mil, blob, ic, oc, p) = build_shared_expert_mil(8, 40, true, 2, 13);
                run_dual(&mode, &mil, &blob, ic, oc, 8, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "prefill-dense-1die" => {
                let (mil, blob, ic, oc, p) = build_prefill_dense_mil(512, 4, true, 1, 29);
                run_single(&mode, instance, &mil, &blob, ic, oc, 512, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            "prefill-dense-2die" => {
                let (mil, blob, ic, oc, p) = build_prefill_dense_mil(512, 4, true, 2, 29);
                run_dual(&mode, &mil, &blob, ic, oc, 512, p, 1.0, warmup, iters, duration_secs, duty_interval_ms);
            }
            other => panic!("unsupported --mode: {other}"),
        }
    }
}

#[cfg(all(
    target_vendor = "apple",
    not(target_os = "watchos"),
    feature = "experimental-raw-ane"
))]
fn main() {
    imp::run();
}

#[cfg(not(all(
    target_vendor = "apple",
    not(target_os = "watchos"),
    feature = "experimental-raw-ane"
)))]
fn main() {
    eprintln!("raw_ane_dual_bench requires macOS + --features experimental-raw-ane");
}
