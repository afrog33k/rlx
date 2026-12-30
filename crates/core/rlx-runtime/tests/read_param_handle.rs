use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{CompileOptions, Device, Session};

#[test]
fn cpu_read_gpu_handle_falls_back_to_param_ids() {
    let mut g = Graph::new("cpu_param_readback");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let state = g.param("state", Shape::new(&[4], DType::F32));
    let y = g.add_node(Op::Binary(BinaryOp::Add), vec![x, state], Shape::new(&[4], DType::F32));
    g.set_outputs(vec![y]);

    let session = Session::new(Device::Cpu);
    let mut cg = session.compile_with(g, &CompileOptions::default());
    cg.set_param("state", &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(cg.read_gpu_handle("state").as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
    assert!(cg.read_gpu_handle("missing").is_none());

    cg.set_param("state", &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(
        cg.read_gpu_handle("state").as_deref(),
        Some(&[10.0, 20.0, 30.0, 40.0][..])
    );
    assert_eq!(
        cg.read_gpu_handle_f32_slice("state"),
        Some(&[10.0, 20.0, 30.0, 40.0][..])
    );
    assert!(cg.read_gpu_handle_f32_slice("missing").is_none());

    let outs = cg.run(&[("x", &[0.5, 1.5, 2.5, 3.5])]);
    assert_eq!(outs[0], vec![10.5, 21.5, 32.5, 43.5]);
}
