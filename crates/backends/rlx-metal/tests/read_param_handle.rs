#![cfg(target_os = "macos")]

use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::backend::MetalExecutable;

#[test]
fn metal_read_gpu_handle_falls_back_to_param_ids() {
    if rlx_metal::device::metal_device().is_none() {
        return;
    }
    let mut g = Graph::new("metal_param_readback");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let state = g.param("state", Shape::new(&[4], DType::F32));
    let y = g.add_node(Op::Binary(BinaryOp::Add), vec![x, state], Shape::new(&[4], DType::F32));
    g.set_outputs(vec![y]);

    let mut exe = MetalExecutable::compile(g);
    exe.set_param("state", &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(exe.read_gpu_handle("state").as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
    assert!(exe.read_gpu_handle("missing").is_none());

    exe.set_param("state", &[5.0, 6.0, 7.0, 8.0]);
    assert_eq!(exe.read_gpu_handle("state").as_deref(), Some(&[5.0, 6.0, 7.0, 8.0][..]));
    assert_eq!(
        exe.read_gpu_handle_f32_slice("state"),
        Some(&[5.0, 6.0, 7.0, 8.0][..])
    );
    assert!(exe.read_gpu_handle_f32_slice("missing").is_none());

    let outs = exe.run(&[("x", &[0.5, 1.0, 1.5, 2.0])]);
    assert_eq!(outs[0], vec![5.5, 7.0, 8.5, 10.0]);
}

#[test]
fn metal_set_param_on_gdn_carry_state_preserves_residency_flag() {
    if rlx_metal::device::metal_device().is_none() {
        return;
    }
    // Shapes for GatedDeltaNet: q, k, v = [1, 1, 1, 2], g, beta = [1, 1, 1], state = [1, 1, 2, 2].
    let mut g = Graph::new("metal_gdn_carry_residency");
    let q = g.input("q", Shape::new(&[1, 1, 1, 2], DType::F32));
    let k = g.input("k", Shape::new(&[1, 1, 1, 2], DType::F32));
    let v = g.input("v", Shape::new(&[1, 1, 1, 2], DType::F32));
    let gate = g.input("g", Shape::new(&[1, 1, 1], DType::F32));
    let beta = g.input("beta", Shape::new(&[1, 1, 1], DType::F32));
    let state = g.param("gdn.0.scan", Shape::new(&[1, 1, 2, 2], DType::F32));
    let weight = g.param("weight", Shape::new(&[1, 1, 1, 2], DType::F32));
    let y = g.add_node(
        Op::GatedDeltaNet {
            state_size: 2,
            carry_state: true,
            gate_per_channel: false,
        },
        vec![q, k, v, gate, beta, state],
        Shape::new(&[1, 1, 1, 2], DType::F32),
    );
    let out = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![y, weight],
        Shape::new(&[1, 1, 1, 2], DType::F32),
    );
    g.set_outputs(vec![out]);

    let mut exe = MetalExecutable::compile(g);
    exe.set_param("weight", &[0.0, 0.0]);
    exe.set_param("gdn.0.scan", &[0.0; 4]);
    let inputs = [
        ("q", &[1.0, 0.0][..]),
        ("k", &[1.0, 0.0][..]),
        ("v", &[0.0, 2.0][..]),
        ("g", &[0.0][..]),
        ("beta", &[1.0][..]),
    ];
    let first = exe.run(&inputs);
    assert!(!exe.is_residency_dirty(), "run() should clear residency_dirty");
    assert_eq!(
        exe.read_gpu_handle_f32_slice("gdn.0.scan").map(|s| s.len()),
        Some(4)
    );
    assert_ne!(
        exe.read_gpu_handle_f32_slice("gdn.0.scan").unwrap(),
        &[0.0; 4],
        "GatedDeltaNet carry_state must update gdn.0.scan in place"
    );

    // Updating only the carried GDN state must NOT dirty residency / weight packs.
    exe.set_param("gdn.0.scan", &[0.0; 4]);
    assert!(
        !exe.is_residency_dirty(),
        "set_param on GatedDeltaNet carry state must not invalidate residency"
    );
    let after_reset = exe.run(&inputs);
    assert_eq!(first[0], after_reset[0]);

    // Updating a normal param still invalidates residency / weight packs.
    exe.set_param("weight", &[1.0, -1.0]);
    assert!(
        exe.is_residency_dirty(),
        "set_param on normal weight param must still invalidate residency"
    );
}
