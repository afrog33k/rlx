#![cfg(target_os = "macos")]

use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::backend::MetalExecutable;

fn build_add_graph(n0: usize, n1: usize, n2: usize) -> MetalExecutable {
    let mut g = Graph::new("bind_prefix_batch");
    let a = g.input("a", Shape::new(&[n0], DType::F32));
    let b = g.input("b", Shape::new(&[n1], DType::F32));
    let c = g.input("c", Shape::new(&[n2], DType::F32));
    let sum0 = g.add_node(Op::Binary(BinaryOp::Add), vec![a, b], Shape::new(&[n0], DType::F32));
    let sum1 = g.add_node(Op::Binary(BinaryOp::Add), vec![sum0, c], Shape::new(&[n0], DType::F32));
    g.set_outputs(vec![sum1]);
    MetalExecutable::compile(g)
}

#[test]
fn prefix_batch_and_in_place_write_and_mark_resident() {
    if rlx_metal::device::metal_device().is_none() {
        return;
    }
    const N: usize = 40_000;
    let mut exe = build_add_graph(N, N, N);

    // Zero-bind first, then prefix-bind half and ensure tail stays untouched, plus mark_resident.
    assert!(exe.bind_gpu_handle_zeroed("a"));
    assert!(exe.bind_gpu_handle_zeroed("b"));
    assert!(exe.bind_gpu_handle_zeroed("c"));

    assert!(exe.bind_gpu_handle_prefix("a", &[1.5, 2.5]));
    assert!(!exe.bind_gpu_handle_prefix("a", &[0.0; N + 1]));
    let a_vals = exe.read_gpu_handle("a").expect("read a");
    assert_eq!(&a_vals[..4], &[1.5, 2.5, 0.0, 0.0]);

    // Parallel prefix batch (> 65_536 total elements) + mark_resident_only.
    let a_src: Vec<f32> = (0..35_000).map(|i| i as f32 * 0.25).collect();
    let b_src: Vec<f32> = (0..35_000).map(|i| i as f32 * 0.5).collect();
    assert!(exe.bind_gpu_handles_prefix_batch(&[("a", &a_src), ("b", &b_src)], &["c"]));
    // Rejects overlapping duplicate handle names in the same batch.
    assert!(!exe.bind_gpu_handles_prefix_batch(&[("a", &a_src[..8]), ("a", &b_src[..8])], &[]));
    // Rejects OOB length.
    assert!(!exe.bind_gpu_handles_prefix_batch(&[("a", &vec![1.0; N + 1])], &[]));
    assert!(!exe.mark_gpu_handle_resident("missing"));

    // Direct in-place unified-memory writes + mark_resident_only.
    assert!(exe.write_gpu_handles_f32_in_place(
        &[("a", 8), ("b", 8)],
        &["c"],
        &mut |slices| {
            assert_eq!(slices.len(), 2);
            slices[0].fill(3.0);
            slices[1].fill(4.0);
        }
    ));
    // Rejects duplicate handle (overlapping byte ranges) without calling closure.
    let mut called = false;
    assert!(!exe.write_gpu_handles_f32_in_place(
        &[("a", 4), ("a", 4)],
        &[],
        &mut |_| called = true
    ));
    assert!(!called);

    // Run graph: since `a[..8] = 3.0`, `b[..8] = 4.0`, `c[..8] = 0.0`, sum[..8] == 7.0.
    let outs = exe.run(&[]);
    assert_eq!(&outs[0][..8], &[7.0; 8]);
}
