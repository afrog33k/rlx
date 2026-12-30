// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: MIT OR Apache-2.0
// Benchmarks the DFlash2 5-layer drafter dense F16 1x1-conv graph on Apple Neural Engine (CoreML ANE).

#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
mod imp {
    use rlx_coreml::{ComputeUnits, CoremlExecutable, LowerOptions, ane_available, chip_info};
    use rlx_ir::op::*;
    use rlx_ir::*;
    use std::time::Instant;

    fn conv1x1(g: &mut Graph, x: NodeId, w: NodeId, b: usize, c_out: usize, seq: usize) -> NodeId {
        let f = DType::F16;
        g.add_node(
            Op::Conv {
                kernel_size: vec![1, 1],
                stride: vec![1, 1],
                padding: vec![0, 0],
                dilation: vec![1, 1],
                groups: 1,
            },
            vec![x, w],
            Shape::new(&[b, c_out, 1, seq], f),
        )
    }

    fn build_dflash2_ane_graph(seq: usize, n_layers: usize) -> (Graph, Vec<(String, usize)>) {
        let f = DType::F16;
        let b = 1usize;
        let h = 2048usize;
        let tap_h = 10240usize;
        let qkv_h = 3584usize; // Q(2560) + K(512) + V(512)
        let o_in = 2560usize;
        let inter = 6144usize;

        let mut g = Graph::new("dflash2_ane_b8");
        let taps = g.input("taps", Shape::new(&[b, tap_h, 1, seq], f));
        let mut params: Vec<(String, usize)> = Vec::new();

        let fc_w = g.param("tap_fc_w", Shape::new(&[h, tap_h, 1, 1], f));
        params.push(("tap_fc_w".into(), h * tap_h));
        let mut x = conv1x1(&mut g, taps, fc_w, b, h, seq);

        for li in 0..n_layers {
            let qkv_name = format!("l{li}_qkv_w");
            let qkv_w = g.param(&qkv_name, Shape::new(&[qkv_h, h, 1, 1], f));
            params.push((qkv_name, qkv_h * h));
            let qkv = conv1x1(&mut g, x, qkv_w, b, qkv_h, seq);

            // Split Q (first 2560 channels) -> output projection O [2560->2048].
            let q_only = g.add_node(
                Op::Narrow {
                    axis: 1,
                    start: 0,
                    len: o_in,
                },
                vec![qkv],
                Shape::new(&[b, o_in, 1, seq], f),
            );
            let o_name = format!("l{li}_o_w");
            let o_w = g.param(&o_name, Shape::new(&[h, o_in, 1, 1], f));
            params.push((o_name, h * o_in));
            let attn_out = conv1x1(&mut g, q_only, o_w, b, h, seq);
            let h_mid = g.binary(BinaryOp::Add, x, attn_out, Shape::new(&[b, h, 1, seq], f));

            let gate_name = format!("l{li}_gate_w");
            let up_name = format!("l{li}_up_w");
            let down_name = format!("l{li}_down_w");
            let gate_w = g.param(&gate_name, Shape::new(&[inter, h, 1, 1], f));
            let up_w = g.param(&up_name, Shape::new(&[inter, h, 1, 1], f));
            let down_w = g.param(&down_name, Shape::new(&[h, inter, 1, 1], f));
            params.push((gate_name, inter * h));
            params.push((up_name, inter * h));
            params.push((down_name, h * inter));

            let gate = conv1x1(&mut g, h_mid, gate_w, b, inter, seq);
            let up = conv1x1(&mut g, h_mid, up_w, b, inter, seq);
            let gate_act = g.activation(Activation::Silu, gate, Shape::new(&[b, inter, 1, seq], f));
            let swiglu = g.binary(
                BinaryOp::Mul,
                gate_act,
                up,
                Shape::new(&[b, inter, 1, seq], f),
            );
            let ffn_out = conv1x1(&mut g, swiglu, down_w, b, h, seq);
            x = g.binary(BinaryOp::Add, h_mid, ffn_out, Shape::new(&[b, h, 1, seq], f));
        }

        g.set_outputs(vec![x]);
        (g, params)
    }

    fn make_f32_weights(len: usize, seed: u32) -> Vec<f32> {
        let base = 0.01 * ((seed % 7 + 1) as f32);
        let alt = -0.008 * ((seed % 5 + 1) as f32);
        (0..len)
            .map(|i| if (i & 1) == 0 { base } else { alt })
            .collect()
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let mut iters: usize = 50;
        let mut warmup: usize = 10;
        let mut seq: usize = 8;
        let mut n_layers: usize = 5;
        let mut duration_secs: Option<f64> = None;

        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--iters" if i + 1 < args.len() => {
                    iters = args[i + 1].parse().expect("--iters");
                    i += 2;
                }
                "--warmup" if i + 1 < args.len() => {
                    warmup = args[i + 1].parse().expect("--warmup");
                    i += 2;
                }
                "--batch" if i + 1 < args.len() => {
                    seq = args[i + 1].parse().expect("--batch");
                    i += 2;
                }
                "--layers" if i + 1 < args.len() => {
                    n_layers = args[i + 1].parse().expect("--layers");
                    i += 2;
                }
                "--duration-secs" if i + 1 < args.len() => {
                    duration_secs = Some(args[i + 1].parse().expect("--duration-secs"));
                    i += 2;
                }
                other => panic!("unknown arg: {other}"),
            }
        }

        let (graph, params) = build_dflash2_ane_graph(seq, n_layers);
        let lower_opts = LowerOptions {
            float_dtype: DType::F16,
            ..Default::default()
        };
        let t_compile = Instant::now();
        let mut exe = CoremlExecutable::compile_with_options(
            graph,
            ComputeUnits::CpuAndNeuralEngine,
            lower_opts,
        );
        for (idx, (name, len)) in params.iter().enumerate() {
            let weights = make_f32_weights(*len, idx as u32);
            exe.set_param(name, &weights);
        }

        let x_in: Vec<f32> = (0..10240 * seq)
            .map(|k| (((k * 13) % 97) as f32 - 48.0) * 0.01)
            .collect();

        // Warmup triggers CoreML MIL -> .mlmodelc compile on first run.
        let _ = exe.run(&[("taps", &x_in)]).expect("ane compile/first run");
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        for _ in 0..warmup {
            let _ = exe.run(&[("taps", &x_in)]).expect("ane warmup");
        }
        eprintln!("[ane-bench-ready]");

        let mut samples = Vec::with_capacity(iters);
        let mut last_val = 0.0f32;
        if let Some(secs) = duration_secs {
            let t_wall = Instant::now();
            while t_wall.elapsed().as_secs_f64() < secs {
                let t0 = Instant::now();
                let out = exe.run(&[("taps", &x_in)]).expect("ane run");
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
                last_val = out[0][0];
            }
        } else {
            for _ in 0..iters {
                let t0 = Instant::now();
                let out = exe.run(&[("taps", &x_in)]).expect("ane run");
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
                last_val = out[0][0];
            }
        }

        samples.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = samples.iter().sum::<f64>() / (samples.len().max(1) as f64);
        let p50_ms = percentile(&samples, 0.50);
        let p95_ms = percentile(&samples, 0.95);
        let min_ms = samples[0];
        let info = chip_info();
        println!(
            "{{\"chip\":\"{}\",\"model\":\"{}\",\"os\":\"{}\",\"ane\":{},\"ane_available\":{},\"seq\":{},\"layers\":{},\"compile_ms\":{:.2},\"iters\":{},\"min_ms\":{:.3},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"mean_ms\":{:.3},\"sample0\":{:.6}}}",
            info.brand,
            info.model,
            info.os_version,
            info.ane,
            ane_available(),
            seq,
            n_layers,
            compile_ms,
            samples.len(),
            min_ms,
            p50_ms,
            p95_ms,
            mean_ms,
            last_val
        );
    }
}

#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
fn main() {
    imp::run();
}

#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
fn main() {
    eprintln!("dflash2_ane_bench requires Apple CoreML / ANE");
}
