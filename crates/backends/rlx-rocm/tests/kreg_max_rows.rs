//! The hipGraph capture gate against the lane's **real** provider libraries.
//!
//! Compile-only: `dlopen` of a HIP-linked provider creates no device context (nothing here
//! launches a kernel or reads a card), and the assertion is on entry-table arithmetic.
//!
//! Skipped unless `RLX_ROCM_KERNEL_LIBS` names libraries: the paths belong to a lane, not
//! to the repository. Run it with the three staged 3d-9 providers to reproduce
//! `[rocm-graph] 1056 of 22364 steps are not capture-safe` reverting to a captured verify
//! pass (3d-9, WS-1).

#[test]
fn the_matmul_providers_raise_the_capture_gate_past_a_verify_pass() {
    let libs = rlx_ir::env::var("RLX_ROCM_KERNEL_LIBS").unwrap_or_default();
    if libs.is_empty() {
        eprintln!("skip: RLX_ROCM_KERNEL_LIBS unset (lane-specific provider paths)");
        return;
    }
    let rows = rlx_rocm::kreg_hook::max_rows();
    // A DFlash2 verify pass at `block 8` is 9 rows and its grouped MoE gather is
    // `seq * topk` = 72; 3d-8's attention-only clamp of 1 sent every one of those steps
    // down the host-staged path.
    assert!(
        rows == usize::MAX || rows >= 72,
        "max_rows() = {rows} with {libs}: an attention provider's 1-row bound must not \
         clamp the matmul providers' 128"
    );
}
