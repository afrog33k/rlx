//! The `KREG_OP_QGEMM` acceptance boundary, asked of the **real** provider libraries.
//!
//! Compile-only: `dlopen` of a HIP-linked provider creates no device context, and the probe
//! symbol each provider exports (`kreg_qgemm_tiled_accepts`) runs `validate_req` +
//! `qgemm_tiled_ok` on a stack request — no launch, no card, no stream.
//!
//! What it pins (Neon-16o's two decode regressions):
//!
//! * a DFlash2 verify step — `m = 72`, `is_moe`, `n_used = 1` (72 pairs) — must NOT be claimed
//!   by the tiled arm even when the request is spelled `KREG_OP_QGEMM`; 72 pairs is inside the
//!   128-pair ceiling, so the single-kernel 2-row form keeps it (2 kernels a step there cost
//!   +96 hipGraph nodes and −5.7 % decode tok/s);
//! * a prompt — `m = 512` with `n_used = 8` (4096 pairs), or dense `m = 512` — must be;
//! * the NVFP4 split layout (`s != nullptr`) never takes it.
//!
//! Skipped unless `RLX_ROCM_KERNEL_LIBS` names libraries: the paths belong to a lane.

use std::ffi::{c_char, c_int, c_void, CString};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

const KREG_OP_QGEMV: u32 = 1;
const KREG_OP_QGEMM: u32 = 2;
const KREG_OP_FUSED_DEQUANT_GEMV: u32 = 6;

type AcceptsFn = unsafe extern "C" fn(u32, u64, u64, u64, c_int, c_int) -> c_int;
/// `(op, rows, used, experts, grouped, n)` — the Pass-2 8-wave arm's own gate.
type Accepts8Fn = unsafe extern "C" fn(u32, u64, u64, u64, c_int, u64) -> c_int;

struct Probe {
    name: String,
    f: AcceptsFn,
    f8: Option<Accepts8Fn>,
}

fn probes() -> Vec<Probe> {
    let libs = rlx_ir::env::var("RLX_ROCM_KERNEL_LIBS").unwrap_or_default();
    let mut out = Vec::new();
    for path in libs.split(':').filter(|s| !s.trim().is_empty()) {
        let c = CString::new(path).expect("path");
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if h.is_null() {
            continue;
        }
        let sym = unsafe { dlsym(h, c"kreg_qgemm_tiled_accepts".as_ptr()) };
        if sym.is_null() {
            continue;
        }
        let sym8 = unsafe { dlsym(h, c"kreg_wmma8_accepts".as_ptr()) };
        out.push(Probe {
            name: path.rsplit('/').next().unwrap_or(path).to_string(),
            f: unsafe { std::mem::transmute::<*mut c_void, AcceptsFn>(sym) },
            f8: (!sym8.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, Accepts8Fn>(sym8) }),
        });
    }
    out
}

#[test]
fn the_tiled_qgemm_claims_prompts_and_never_a_verify_step() {
    let ps = probes();
    if ps.is_empty() {
        eprintln!("skip: RLX_ROCM_KERNEL_LIBS names no provider with kreg_qgemm_tiled_accepts");
        return;
    }
    for p in &ps {
        let call = |op: u32, rows: u64, used: u64, experts: u64, grouped: i32, split: i32| unsafe {
            (p.f)(op, rows, used, experts, grouped, split)
        };
        // A DFlash2 verify step: 9 rows x topk 8 routed as 72 pairs, one expert a pair.
        assert_eq!(
            call(KREG_OP_FUSED_DEQUANT_GEMV, 72, 1, 384, 1, 0),
            0,
            "{}: a verify-shaped FUSED_DEQUANT_GEMV step must not take the tiled arm",
            p.name
        );
        assert_eq!(
            call(KREG_OP_QGEMV, 72, 1, 384, 1, 0),
            0,
            "{}: a verify-shaped QGEMV step must not take the tiled arm",
            p.name
        );
        assert_eq!(
            call(KREG_OP_QGEMM, 72, 1, 384, 1, 0),
            0,
            "{}: 72 pairs is inside the 128-pair ceiling — the 2-row kernel keeps it",
            p.name
        );
        // A prompt: 512 rows x topk 8 = 4096 pairs.
        assert_eq!(
            call(KREG_OP_QGEMM, 512, 8, 384, 1, 0),
            1,
            "{}: a 4096-pair prompt must take the tiled arm",
            p.name
        );
        // A dense prompt, and the mtile kernel's own ceiling.
        assert_eq!(
            call(KREG_OP_QGEMM, 512, 1, 0, 0, 0),
            1,
            "{}: a 512-row dense prompt must take the tiled arm",
            p.name
        );
        assert_eq!(
            call(KREG_OP_QGEMM, 16, 1, 0, 0, 0),
            0,
            "{}: 16 dense rows stay on the mtile kernel",
            p.name
        );
        // Grouped at exactly the ceiling is still the verify shape.
        assert_eq!(
            call(KREG_OP_QGEMM, 16, 8, 384, 1, 0),
            0,
            "{}: 128 pairs is the ceiling, not past it",
            p.name
        );
        // The NVFP4 split layout has no tiled form (Q8_0 has one layout, so `split` is moot
        // there and the provider ignores it — only assert the refusal where it applies).
        if p.name.contains("nvfp4") {
            assert_eq!(
                call(KREG_OP_QGEMM, 512, 1, 0, 0, 1),
                0,
                "{}: the split layout keeps the per-row kernels",
                p.name
            );
        }
        eprintln!("{}: acceptance boundary ok", p.name);
    }
}

/// The Pass-2 8-wave arm's own gate. `Neon-20` measured that a 17-row minimum put the
/// 24-row Canon prefill on WMMA and moved DFlash2 draft acceptance `90.5 % -> 86.5 %`
/// (`149.10 -> 146.36 tok/s`); the arm now starts at 33 rows. The verify pass (72 pairs)
/// and the 128-pair ceiling stay on the single-kernel 2-row form, which is what keeps the
/// decode graph at 1 826 nodes.
#[test]
fn the_8wave_arm_keeps_pp24_on_the_exact_path() {
    let ps = probes();
    let ps: Vec<&Probe> = ps.iter().filter(|p| p.f8.is_some()).collect();
    if ps.is_empty() {
        eprintln!("skip: RLX_ROCM_KERNEL_LIBS names no provider with kreg_wmma8_accepts");
        return;
    }
    for p in ps {
        let f8 = p.f8.unwrap();
        let call = |op: u32, rows: u64, used: u64, experts: u64, grouped: i32, n: u64| unsafe {
            f8(op, rows, used, experts, grouped, n)
        };
        // Canon pp24 prefill: 24 rows stays on the exact arm (the accept-rate fix).
        assert_eq!(
            call(KREG_OP_QGEMM, 24, 1, 0, 0, 2304),
            0,
            "{}: 24 rows must keep the exact arm (Canon pp24 / DFlash2 accept)",
            p.name
        );
        // 33 rows is the first prompt-shaped call the arm serves.
        assert_eq!(call(KREG_OP_QGEMM, 32, 1, 0, 0, 2304), 0, "{}: 32 rows", p.name);
        assert_eq!(call(KREG_OP_QGEMM, 33, 1, 0, 0, 2304), 1, "{}: 33 rows", p.name);
        assert_eq!(call(KREG_OP_QGEMM, 512, 1, 0, 0, 2304), 1, "{}: 512 dense rows", p.name);
        // A DFlash2 verify step (72 pairs) and the 128-pair ceiling: not this arm.
        assert_eq!(call(KREG_OP_QGEMM, 72, 1, 384, 1, 2304), 0, "{}: verify 72 pairs", p.name);
        assert_eq!(call(KREG_OP_QGEMM, 24, 8, 384, 1, 2304), 0, "{}: Canon pp24 192 pairs", p.name);
        assert_eq!(call(KREG_OP_QGEMM, 32, 8, 384, 1, 2304), 0, "{}: 256 pairs", p.name);
        // Prompt MoE: one pair past the 256-pair ceiling is the first grouped call it takes.
        assert_eq!(call(KREG_OP_QGEMM, 257, 1, 384, 1, 2304), 1, "{}: 257 pairs", p.name);
        assert_eq!(call(KREG_OP_QGEMM, 512, 8, 384, 1, 2304), 1, "{}: 4096 pairs", p.name);
        // …and no other op may claim it.
        assert_eq!(
            call(KREG_OP_FUSED_DEQUANT_GEMV, 512, 1, 0, 0, 2304),
            0,
            "{}: only QGEMM",
            p.name
        );
        eprintln!("{}: 8-wave gate ok", p.name);
    }
}
