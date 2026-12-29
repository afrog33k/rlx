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

    let outs = exe.run(&[("x", &[0.5, 1.0, 1.5, 2.0])]);
    assert_eq!(outs[0], vec![5.5, 7.0, 8.5, 10.0]);
}
