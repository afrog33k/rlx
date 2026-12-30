// Real-weight DFlash2 Raw ANE benchmark & CPU parity verifier (experimental).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use rlx_coreml::dflash_ane::{
    DflashAneConfig, DflashTestInputs, SafetensorsFile, build_real_dflash2_ane_mil,
    cosine_similarity, make_deterministic_inputs, run_real_dflash2_cpu_ref,
};
use rlx_coreml::raw_ane::RawAneMultiModel;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn load_inputs(model: &mut RawAneMultiModel, cfg: &DflashAneConfig, inp: &DflashTestInputs) {
    model.write_input_f16("feat", &inp.feat).expect("write feat");
    model.write_input_f16("ctx_cos", &inp.ctx_cos).expect("write ctx_cos");
    model.write_input_f16("ctx_sin", &inp.ctx_sin).expect("write ctx_sin");
    model.write_input_f16("x", &inp.x).expect("write x");
    model.write_input_f16("q_cos", &inp.q_cos).expect("write q_cos");
    model.write_input_f16("q_sin", &inp.q_sin).expect("write q_sin");
    model.write_input_f16("mask", &inp.mask).expect("write mask");
    for li in 0..cfg.layers {
        model
            .write_input_f16(&format!("kc{li}"), &inp.kc[li])
            .expect("write kc");
        model
            .write_input_f16(&format!("vc{li}"), &inp.vc[li])
            .expect("write vc");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights_path = PathBuf::from(
        arg_val(&args, "--weights").unwrap_or_else(|| {
            "/Volumes/Terminal/local-skydive-models/qwen4-35b-a3b/dflash2/model.safetensors".into()
        }),
    );
    let mode = arg_val(&args, "--mode").unwrap_or_else(|| "single".into());
    let window: usize = arg_val(&args, "--window")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let iters: usize = arg_val(&args, "--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let warmup: usize = arg_val(&args, "--warmup")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let sleep_ms: u64 = arg_val(&args, "--sleep-ms")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let fp16 = has_flag(&args, "--fp16");
    let verify_cpu = has_flag(&args, "--verify-cpu");

    let cfg = DflashAneConfig {
        window,
        int8: !fp16,
        ..DflashAneConfig::default()
    };

    let t_open = Instant::now();
    let sf = SafetensorsFile::open(&weights_path).expect("open safetensors");
    let built = build_real_dflash2_ane_mil(&sf, &cfg).expect("build real DFlash2 MIL");
    let build_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let in_refs: Vec<(&str, &[usize])> = built
        .input_specs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let out_refs: Vec<(&str, &[usize])> = built
        .output_specs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();

    let inp = make_deterministic_inputs(&cfg);

    if mode == "dual-parallel" {
        let t_c = Instant::now();
        let (mut m0, mut m1) =
            RawAneMultiModel::compile_pair(&built.mil_text, &built.weight_blob, &in_refs, &out_refs)
                .expect("compile_pair failed");
        let compile_ms = t_c.elapsed().as_secs_f64() * 1000.0;
        load_inputs(&mut m0, &cfg, &inp);
        load_inputs(&mut m1, &cfg, &inp);

        for _ in 0..warmup {
            std::thread::scope(|s| {
                s.spawn(|| m0.eval().expect("m0 warmup"));
                s.spawn(|| m1.eval().expect("m1 warmup"));
            });
        }

        let mut pair_ms = Vec::with_capacity(iters);
        let t_wall = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                s.spawn(|| m0.eval().expect("m0 eval"));
                s.spawn(|| m1.eval().expect("m1 eval"));
            });
            pair_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            if sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
        let active_wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let eval_sum_ms: f64 = pair_ms.iter().sum();
        pair_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile_ms(&pair_ms, 0.50);
        let p95 = percentile_ms(&pair_ms, 0.95);
        let passes = iters * 2;
        let active_passes_per_sec = (passes as f64) / (eval_sum_ms / 1000.0);
        let eff_per_pass_ms = p50 / 2.0;

        println!(
            "{{\"mode\":\"dual-parallel\",\"int8\":{},\"window\":{},\"iters\":{},\"passes\":{},\"sleep_ms\":{},\"blob_mb\":{:.2},\"build_ms\":{:.2},\"compile_ms\":{:.2},\"p50_pair_ms\":{:.3},\"p95_pair_ms\":{:.3},\"eff_ms_per_pass\":{:.3},\"active_passes_per_sec\":{:.2},\"wall_ms\":{:.2}}}",
            cfg.int8,
            cfg.window,
            iters,
            passes,
            sleep_ms,
            built.weight_blob.len() as f64 / (1024.0 * 1024.0),
            build_ms,
            compile_ms,
            p50,
            p95,
            eff_per_pass_ms,
            active_passes_per_sec,
            active_wall_ms
        );
        return;
    } else {
        let t_c = Instant::now();
        let mut model = RawAneMultiModel::compile_single(
            &built.mil_text,
            &built.weight_blob,
            &in_refs,
            &out_refs,
            1,
        )
        .expect("compile_single failed");
        let compile_ms = t_c.elapsed().as_secs_f64() * 1000.0;
        load_inputs(&mut model, &cfg, &inp);

        for _ in 0..warmup {
            model.eval().expect("warmup eval");
        }

        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            model.eval().expect("eval");
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            if sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
        let eval_sum_ms: f64 = samples.iter().sum();
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile_ms(&samples, 0.50);
        let p95 = percentile_ms(&samples, 0.95);
        let min_ms = samples[0];

        let mut h_cos = 0.0f64;
        let mut h_diff = 0.0f32;
        let mut hp_cos_v = 0.0f64;
        let mut hp_diff_v = 0.0f32;
        let mut k0_cos_v = 0.0f64;
        let mut k0_diff_v = 0.0f32;
        if verify_cpu {
            let cpu = run_real_dflash2_cpu_ref(&sf, &cfg, &inp).expect("cpu ref");
            let mut ane_hidden = vec![0.0f32; cfg.hidden * cfg.block];
            let mut ane_hp = vec![0.0f32; cfg.selector_rank * cfg.block];
            let mut ane_k0 = vec![0.0f32; cfg.n_kv_heads * cfg.ctx_rows * cfg.head_dim];
            model.read_output_f16("hidden", &mut ane_hidden).expect("read hidden");
            model.read_output_f16("hp", &mut ane_hp).expect("read hp");
            model.read_output_f16("k_new0", &mut ane_k0).expect("read k_new0");

            (h_cos, h_diff) = cosine_similarity(&ane_hidden, &cpu.hidden);
            (hp_cos_v, hp_diff_v) = cosine_similarity(&ane_hp, &cpu.hp);
            (k0_cos_v, k0_diff_v) = cosine_similarity(&ane_k0, &cpu.k_new0);
        }

        let active_pps = (iters as f64) / (eval_sum_ms / 1000.0);
        println!(
            "{{\"mode\":\"single\",\"int8\":{},\"window\":{},\"iters\":{},\"sleep_ms\":{},\"blob_mb\":{:.2},\"build_ms\":{:.2},\"compile_ms\":{:.2},\"min_ms\":{:.3},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"active_passes_per_sec\":{:.2},\"verify_cpu\":{},\"hidden_cos_sim\":{:.6},\"hidden_max_diff\":{:.5},\"hp_cos_sim\":{:.6},\"hp_max_diff\":{:.5},\"k0_cos_sim\":{:.6},\"k0_max_diff\":{:.5}}}",
            cfg.int8,
            cfg.window,
            iters,
            sleep_ms,
            built.weight_blob.len() as f64 / (1024.0 * 1024.0),
            build_ms,
            compile_ms,
            min_ms,
            p50,
            p95,
            active_pps,
            verify_cpu,
            h_cos,
            h_diff,
            hp_cos_v,
            hp_diff_v,
            k0_cos_v,
            k0_diff_v
        );
        return;
    }
}
