// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use rlx_gpu_dispatch::indexing::{KernelKind as IndexingNdKind, Prologue as IndexingPrologue};

// ── Step enum ─────────────────────────────────────────────────────────
// Copy of `rlx-cuda::backend::Step` — same variants, same fields.
// Kept private to the crate; the public surface is `RocmExecutable`.

#[derive(Clone)]
pub(crate) enum Step {
    Matmul {
        m: u32,
        k: u32,
        n: u32,
        a_off_f32: u32,
        b_off_f32: u32,
        c_off_f32: u32,
        batch: u32,
        a_batch_stride: u32,
        b_batch_stride: u32,
        c_batch_stride: u32,
        has_bias: u32,
        bias_off_f32: u32,
        act_id: u32,
    },
    /// Native FP8 (FNUZ) tensor-core GEMM via hipBLASLt. TN: lhs[m,k]·rhs[n,k]ᵀ.
    /// All offsets are BYTES (codes u8; scales/out/bias f32).
    ScaledMatMul {
        m: u32,
        k: u32,
        n: u32,
        lhs_byte_off: u64,
        rhs_byte_off: u64,
        lhs_scale_byte_off: u64,
        rhs_scale_byte_off: u64,
        out_byte_off: u64,
        has_bias: u32,
        bias_byte_off: u64,
        lhs_e5m2: u32,
        rhs_e5m2: u32,
    },
    /// Per-tensor amax → f32 scale for a tensor about to be FP8-quantized.
    ScaledQuantScale {
        x_off_f32: u32,
        scale_off_f32: u32,
        n: u32,
        max_finite: f32,
    },
    /// Encode f32 → FP8 codes (per-tensor scale). `e5m2`: 0=E4M3, 1=E5M2.
    ScaledQuantizeFp8 {
        x_off_f32: u32,
        scale_off_f32: u32,
        out_byte_off: u64,
        n: u32,
        e5m2: u32,
    },
    /// Decode-and-accumulate GEMM fallback (non-tensor-core) for block / FP4 /
    /// FP6 configs hipBLASLt can't do.
    ScaledMatMulDecode {
        m: u32,
        k: u32,
        n: u32,
        lhs_byte_off: u64,
        rhs_byte_off: u64,
        lhs_scale_byte_off: u64,
        rhs_scale_byte_off: u64,
        out_off_f32: u32,
        lhs_fmt: u32,
        rhs_fmt: u32,
        scale_mode: u32,
        block: u32,
        has_bias: u32,
        bias_off_f32: u32,
    },
    /// Native low-precision *grouped* (MoE) decode-GEMM — expert-indexed
    /// `ScaledMatMulDecode`. Weight codes `[E,N,K]`, per-expert scales/bias.
    ScaledGroupedMatMulDecode {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        input_byte_off: u64,
        weight_byte_off: u64,
        input_scale_byte_off: u64,
        weight_scale_byte_off: u64,
        idx_off_f32: u32,
        out_off_f32: u32,
        bias_off_f32: u32,
        lhs_fmt: u32,
        rhs_fmt: u32,
        scale_mode: u32,
        block: u32,
        has_bias: u32,
    },
    /// General (all-format/all-layout) scale producer.
    ScaledQuantScaleGeneral {
        x_off_f32: u32,
        scale_byte_off: u64,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    /// General (all-format/all-layout) quantize producer.
    ScaledQuantizeGeneral {
        x_off_f32: u32,
        scale_byte_off: u64,
        out_byte_off: u64,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    ScaledDequantizeGeneral {
        codes_byte_off: u64,
        scale_byte_off: u64,
        out_off_f32: u32,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    Binary {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
    },
    /// `Binary` reading each operand through per-axis strides, so the
    /// `Expand` before it is never materialised (`binary_broadcast.cu`;
    /// meta = out dims, a strides, b strides).
    BinaryBroadcast {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
        rank: u32,
        meta_idx: usize,
    },
    Compare {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
    },
    Unary {
        n: u32,
        in_off: u32,
        out_off: u32,
        op: u32,
        row_elems: u32,
        row_stride: u32,
    },
    Where {
        n: u32,
        cond_off: u32,
        x_off: u32,
        y_off: u32,
        out_off: u32,
    },
    /// Element-wise fused multiply-add: `out = a * b + c` (single rounding).
    Fma {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        out_off: u32,
    },
    Reduce {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        op: u32,
    },
    Softmax {
        outer: u32,
        inner: u32,
        stride: u32,
        in_row_stride: u32,
        in_off: u32,
        out_off: u32,
    },
    ReluBackward {
        n: u32,
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
    },
    ActivationBackward {
        n: u32,
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
        op: u32,
    },
    SoftmaxCrossEntropy {
        outer: u32,
        inner: u32,
        logits_off: u32,
        targets_off: u32,
        out_off: u32,
    },
    SoftmaxCrossEntropyWithLogits {
        outer: u32,
        inner: u32,
        logits_off: u32,
        labels_off: u32,
        out_off: u32,
    },
    SoftmaxCrossEntropyBackward {
        outer: u32,
        inner: u32,
        logits_off: u32,
        labels_off: u32,
        d_loss_off: u32,
        out_off: u32,
    },
    LayerNorm {
        outer: u32,
        inner: u32,
        group_rows: u32,
        group_stride: u32,
        in_off: u32,
        out_off: u32,
        gamma_off: u32,
        beta_off: u32,
        eps_bits: u32,
        op: u32,
    },
    FusedResidualLn {
        outer: u32,
        inner: u32,
        in_off: u32,
        residual_off: u32,
        bias_off: u32,
        gamma_off: u32,
        beta_off: u32,
        out_off: u32,
        eps_bits: u32,
        has_bias: u32,
    },
    FusedResidualRmsNorm {
        outer: u32,
        inner: u32,
        in_off: u32,
        residual_off: u32,
        bias_off: u32,
        gamma_off: u32,
        beta_off: u32,
        out_off: u32,
        eps_bits: u32,
        has_bias: u32,
    },
    AdaLayerNorm {
        outer: u32,
        inner: u32,
        in_off: u32,
        scale_off: u32,
        shift_off: u32,
        out_off: u32,
        eps_bits: u32,
        layer_norm: u32,
        meta_idx: usize,
    },
    GatedResidual {
        total: u32,
        inner: u32,
        x_off: u32,
        y_off: u32,
        gate_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    AdaLayerNormBackward {
        mod_rows: u32,
        seq_per_mod: u32,
        inner: u32,
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        out_off: u32,
        eps_bits: u32,
        layer_norm: u32,
    },
    GatedResidualBackward {
        mod_rows: u32,
        seq_per_mod: u32,
        inner: u32,
        y_off: u32,
        gate_off: u32,
        dy_off: u32,
        out_off: u32,
    },
    Gather {
        n_out: u32,
        n_idx: u32,
        dim: u32,
        vocab: u32,
        in_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    GatherAxis {
        total: u32,
        outer: u32,
        axis_dim: u32,
        num_idx: u32,
        trailing: u32,
        table_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    Narrow {
        total: u32,
        outer: u32,
        inner: u32,
        axis_in_size: u32,
        axis_out_size: u32,
        start: u32,
        in_off: u32,
        out_off: u32,
    },
    /// In-place KV append (`Op::KvAppend`). Writes the new token's row into the
    /// cache at sequence index `pos`; `dst_off` ALIASES input 0 (the shared
    /// memory planner gives this op its cache input's slot). Mirrors rlx-cuda's
    /// `Step::KvAppend` and rlx-metal's `Thunk::KvAppend`.
    KvAppend {
        src_off: u32,
        dst_off: u32,
        outer: u32,
        seq_cap: u32,
        pos: u32,
        inner: u32,
    },
    Argmax {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
    },
    Transpose {
        rank: u32,
        out_total: u32,
        in_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    Expand {
        rank: u32,
        out_total: u32,
        in_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    Concat {
        total: u32,
        inner: u32,
        span: u32,
        axis_out_size: u32,
        start: u32,
        ends: [u32; 3],
        in_offs: [u32; 4],
        n_in: u32,
        out_off: u32,
        neg_mask: u32,
    },
    ConcatMulti {
        outer: u32,
        inner: u32,
        span: u32,
        axis_out_size: u32,
        start: u32,
        in_lens: Vec<u32>,
        in_offs: Vec<u32>,
        out_off: u32,
    },
    Attention {
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
        head_dim: u32,
        q_off: u32,
        k_off: u32,
        v_off: u32,
        out_off: u32,
        mask_off: u32,
        mask_kind: u32,
        scale_bits: u32,
        softcap_bits: u32,
        window: u32,
        seq_q_stride: u32,
        seq_k_stride: u32,
        mask_batch_stride: u32,
        mask_head_stride: u32,
        q_batch_stride: u32,
        q_head_stride: u32,
        q_seq_stride: u32,
        k_batch_stride: u32,
        k_head_stride: u32,
        k_seq_stride: u32,
        v_batch_stride: u32,
        v_head_stride: u32,
        v_seq_stride: u32,
        o_batch_stride: u32,
        o_head_stride: u32,
        o_seq_stride: u32,
        kv_group_size: u32,
        k_prefix_off: u32,
        v_prefix_off: u32,
        kv_prefix_len: u32,
    },
    AttentionBackward {
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
        head_dim: u32,
        q_off: u32,
        k_off: u32,
        v_off: u32,
        dy_off: u32,
        out_off: u32,
        mask_off: u32,
        mask_kind: u32,
        scale_bits: u32,
        window: u32,
        wrt: u32,
    },
    Rope {
        n_total: u32,
        seq: u32,
        head_dim: u32,
        half: u32,
        /// Half the rotated width (`n_rot/2`); `== half` for full rotation. The
        /// rope kernel takes this as a distinct arg — omitting it shifts every
        /// following arg and OOB-writes (was the gfx908 segfault).
        rot_half: u32,
        in_off: u32,
        cos_off: u32,
        sin_off: u32,
        out_off: u32,
        last_dim: u32,
        interleaved: u32,
    },
    Cumsum {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        exclusive: u32,
    },
    CumScan {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        exclusive: u32,
        is_max: u32,
    },
    TopK {
        outer: u32,
        inner: u32,
        k: u32,
        in_off: u32,
        out_off: u32,
        scratch_off: u32,
    },
    GroupedMatmul {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        in_off: u32,
        w_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    ScatterAddZero {
        out_off: u32,
        out_total: u32,
    },
    ScatterAddAcc {
        out_off: u32,
        upd_off: u32,
        idx_off: u32,
        num_updates: u32,
        trailing: u32,
        out_dim: u32,
    },
    DequantMatmul {
        m: u32,
        k: u32,
        n: u32,
        block_size: u32,
        scheme_id: u32,
        x_off: u32,
        w_off: u32,
        scale_off: u32,
        zp_off: u32,
        out_off: u32,
    },
    DequantMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        scheme_id: u32,
        dtype_in: u32,
        dtype_out: u32,
        // u64, NOT u32: a 30B-class packed GGUF arena is ~15 GB, so any offset
        // past 4.294 GB wrapped and the step read garbage — which, against a
        // zero-initialized arena, silently produced 0.0 for every logit rather
        // than failing. Small models stayed under 4 GB and worked, which is why
        // the F32 `muse_glimmer_arch` suite passed on the same GPU.
        x_byte_off: u64,
        w_byte_off: u64,
        out_byte_off: u64,
    },
    DequantMatmulGgufMulti {
        m: u32,
        k: u32,
        scheme_id: u32,
        /// 0 = multi-output (`silu(v * scale)` applied to proj 0 if `silu_scale0_bits != 0`),
        /// 1 = `swiglu(proj0, proj1) -> out[0]`.
        mode: u32,
        n_projs: u32,
        ns: [u32; 3],
        x_byte_off: u64,
        w_byte_offs: [u64; 3],
        out_byte_offs: [u64; 3],
        silu_scale0_bits: u32,
    },
    DequantMatmulGgufHcCollapse {
        m: u32,
        k: u32,
        d: u32,
        hc: u32,
        scheme_id: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        xn_off: u32,
        out_off: u32,
    },
    DequantGroupedSwiGluGguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme_id: u32,
        x_byte_off: u64,
        w_gate_byte_off: u64,
        w_up_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        x_row_div: u32,
        idx_width: u32,
        idx_row_stride: u32,
        pad_off: u32,
    },
    DequantGroupedSwiGluRideQ8Gguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        x_byte_off: u64,
        w_gate_byte_off: u64,
        w_up_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        x_row_div: u32,
        idx_width: u32,
        idx_row_stride: u32,
        pad_off: u32,
        sh_n: u32,
        sh_w_gate_byte_off: u64,
        sh_w_up_byte_off: u64,
        sh_out_byte_off: u64,
    },
    DequantGroupedMoeCombineGguf {
        k: u32,
        n: u32,
        num_experts: u32,
        top_k: u32,
        scheme_id: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        idx_width: u32,
        idx_row_stride: u32,
        probs_off: u32,
        shared_off: u32,
        sgate_off: u32,
        out_off: u32,
    },
    DequantGroupedMoeCombineRideQ8Gguf {
        n: u32,
        num_experts: u32,
        top_k: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        idx_width: u32,
        idx_row_stride: u32,
        probs_off: u32,
        sh_x_off: u32,
        sh_w_byte_off: u64,
        sgate_off: u32,
        out_off: u32,
    },
    DequantGroupedMatmulRideQ8Gguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        x_row_div: u32,
        idx_width: u32,
        idx_row_stride: u32,
        pad_off: u32,
        s_sh: u32,
        sh_n: u32,
        sh_x_byte_off: u64,
        sh_w_byte_off: u64,
        sh_out_byte_off: u64,
    },
    DequantLmHeadQ4ScreenArgmaxGguf {
        m: u32,
        k: u32,
        n: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        scores_byte_off: u64,
        out_off: u32,
    },
    DequantMatmulMlx {
        m: u32,
        k: u32,
        n: u32,
        scheme: rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        out_byte_off: u64,
    },
    /// MxFp4x2 two-level residual E2M1 DequantMatMul: decode `w_q`=[plane0|plane1]
    /// + `scale`=[s0|s1] into f32 scratch, then hipBLAS sgemm x·scratch.
    DequantMatmulMxFp4x2 {
        m: u32,
        k: u32,
        n: u32,
        group: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        out_byte_off: u64,
    },
    DequantGroupedMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme_id: u32,
        n_used: u32,
        dtype_in: u32,
        dtype_out: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        x_row_div: u32,
        idx_width: u32,
        idx_row_stride: u32,
    },
    /// MLX-affine/MXFP4 grouped MoE matmul, host-delegated (no native grouped-MLX ROCm
    /// kernel yet). 5 operands: input, w_q (codes), scales, biases/zp, expert_idx.
    DequantGroupedMatmulMlxHost {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme: rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        scale_bf16: bool,
    },
    /// Native on-device MXFP4 grouped (MoE) decode-GEMM — replaces the host-delegate
    /// for `MlxMxfp4` (register e2m1-nibble decode, no host round-trip, no f32 weight).
    /// Scales are f32 in the arena. Offsets widened to u64 at launch (kernel is shared
    /// with CUDA which allows >4 GiB arenas).
    DequantGroupedMatmulMlxNative {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        group_size: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    Sample {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        top_k: u32,
        top_p_bits: u32,
        temp_bits: u32,
        seed_lo: u32,
        seed_hi: u32,
    },
    RngNormal {
        dst_byte_off: u64,
        len: u32,
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    RngUniform {
        dst_byte_off: u64,
        len: u32,
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    SelectiveScan {
        batch: u32,
        seq: u32,
        hidden: u32,
        state_size: u32,
        x_off: u32,
        delta_off: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        out_off: u32,
    },
    /// Gated-DeltaNet — host scan between GPU segments.
    Fft {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        dtype_tag: u32,
        use_gpu: bool,
    },
    /// Fixed-point 1D FFT (`Op::FftQ`) — host fallback.
    ///
    /// This arena stores integer tensors as f32 *values*, so the adapter
    /// converts f32→i32 on the way in and i32→f32 on the way out. See
    /// [`rlx_gpu_host::run_fft1d_q_valued`] for the exactness bound.
    FftQ {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        scale_tag: u32,
    },
    LogMelHost {
        spec_byte_off: u64,
        filt_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    LogMelBackwardHost {
        spec_byte_off: u64,
        filt_byte_off: u64,
        dy_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    WelchPeaksHost {
        spec_byte_off: u64,
        dst_byte_off: u64,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
    },
    /// Native GPU WelchPeaks (in-arena, no D2H).
    WelchPeaksGpu {
        spec_off: u32,
        dst_off: u32,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
        n_bins: u32,
    },
    /// Ternary-pruned radix-2 butterfly stage (interleaved C64).
    FftButterflyStage {
        state_off: u32,
        out_off: u32,
        gate_off: u32,
        rev_off: u32,
        tw_re_off: u32,
        tw_im_off: u32,
        batch: u32,
        n_fft: u32,
        stage: u32,
    },
    Im2ColHost {
        x_byte_off: u64,
        col_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw_dil: u32,
        use_gpu: bool,
    },
    /// Host-staged batch-general reverse/flip.
    ReverseHost {
        src_byte_off: u64,
        dst_byte_off: u64,
        dims: Vec<u32>,
        rev_mask: Vec<bool>,
        elem_bytes: u32,
    },
    /// ArgMax/ArgMin over the middle of [outer, reduced, inner] on the GPU
    /// (`argreduce` / `argreduce_row`, f32-encoded indices).
    ArgReduce {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        reduced: u32,
        inner: u32,
        is_max: bool,
    },
    /// Native axial 2-D RoPE (SAM2-style).
    AxialRope2d {
        in_off: u32,
        out_off: u32,
        batch: u32,
        seq: u32,
        hidden: u32,
        end_x: u32,
        end_y: u32,
        head_dim: u32,
        num_heads: u32,
        theta: f32,
        repeat_factor: u32,
    },
    GatedDeltaNet {
        q_byte_off: u64,
        k_byte_off: u64,
        v_byte_off: u64,
        g_byte_off: u64,
        beta_byte_off: u64,
        state_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        state_size: u32,
        use_carry: bool,
        /// 1 = per-channel gate (`g` is `[b,s,h,n]`, Kimi-K3 KDA).
        gate_per_channel: bool,
        /// When true, `state` is read-only and `dst` holds `[out, checkpoints]`.
        save_checkpoints: bool,
        /// Non-zero when `v` is read strided directly from a wider parent row.
        v_row_stride: u32,
    },
    Lstm {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        h0_byte_off: u64,
        c0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Native ROCm GRU (any layers / dirs / carry, hidden ≤ 1024).
    Gru {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        b_ih_byte_off: u64,
        b_hh_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        /// h0 (carry) byte offset; 0 = no carry (h0 = 0).
        h0_byte_off: u64,
    },
    /// Host-staged GRU fallback (hidden > 1024).
    GruHost {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        b_ih_byte_off: u64,
        b_hh_byte_off: u64,
        h0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Native ROCm Elman RNN (any layers / dirs / carry, hidden ≤ 1024).
    Rnn {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        /// h0 (carry) byte offset; 0 = no carry (h0 = 0).
        h0_byte_off: u64,
        relu: bool,
    },
    /// Host-staged Elman RNN fallback (hidden > 1024).
    RnnHost {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        h0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },
    /// Native ROCm Mamba-2 SSD scan (`state_size ≤ 256`).
    Mamba2 {
        x_byte_off: u64,
        dt_byte_off: u64,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        state_size: u32,
    },
    /// Host-staged Mamba-2 fallback (`state_size > 256` or force-host).
    Mamba2Host {
        x_byte_off: u64,
        dt_byte_off: u64,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        state_size: u32,
    },
    /// General `Op::Scan` recurrence (e.g. IIR biquad) via host fallback
    /// (D2H → CPU body loop → H2D). Not graph-capture-safe.
    ScanHost {
        desc: rlx_cpu::thunk::ScanHostDesc,
    },
    HostOp {
        desc: rlx_cpu::thunk::HostOpDesc,
    },
    /// Native CPU ScatterNd / ScatterElements / GatherNd / GatherElements
    /// via full-arena D2H (correct for `I64` indices; no mini-graph rebuild).
    ///
    /// The residual fallback for shapes [`Step::IndexingNd`] declines.
    CpuIndexing {
        thunk: rlx_cpu::thunk::IndexingThunk,
    },
    /// Native on-device ONNX ND indexing (`indexing_nd.cu`, shared with CUDA).
    ///
    /// Replaces the `Step::CpuIndexing` D2H → CPU → H2D round trip for the
    /// shapes [`rlx_gpu_dispatch::indexing`] can plan. `meta_idx` indexes the
    /// compile-time u32 buffers, so there is no per-launch allocation.
    IndexingNd {
        kind: IndexingNdKind,
        /// Threads for the main kernel.
        n: u32,
        /// Arena f32 element offsets.
        data_off: u32,
        idx_off: u32,
        /// Scatter only; unused (0) for the gathers.
        upd_off: u32,
        dst_off: u32,
        dst_len: u32,
        /// Scatter prologue; `None` for the gathers, which write every slot.
        prologue: Option<IndexingPrologue>,
        meta_idx: usize,
    },
    /// Core Riemannian / SPD-manifold op (`Op::BiMap`, `ReEig`, `LogEig`,
    /// `SpdBatchNorm`, `SpdKarcherMean`, and their backwards) via host fallback
    /// (D2H → CPU F64 reference → H2D; see [`crate::spd_host`]). No ROCm
    /// eigendecomposition kernel; runs the exact `rlx-cpu` thunk kernels. Not
    /// graph-capture-safe (forces eager + a stream sync).
    SpdHost {
        op: rlx_ir::Op,
        out_off: usize,
        out_shape: rlx_ir::Shape,
        /// `(f32_offset, declared_shape)` per operand, in graph-input order.
        inputs: Vec<(usize, rlx_ir::Shape)>,
    },
    /// Native batched symmetric eigendecomposition (`Op::Eigh` / `Op::EighBatch`,
    /// `n ≤ 32`) via hipSOLVER `SsyevjBatched` — on-device, no host round-trip.
    /// `in_off` = input `A [batch·n·n]`, `out_off` = packed `[batch·(n·n+n)]`,
    /// both f32 arena offsets. See [`crate::eigh_native`]. Allocates scratch, so
    /// eager (not hipGraph-capture-safe).
    EighNative {
        in_off: usize,
        out_off: usize,
        n: usize,
        batch: usize,
    },
    /// Native dense linear solve (`Op::DenseSolve`, F32) via hipSOLVER
    /// `Sgetrf`+`Sgetrs`. See [`crate::dense_solve_native`]. Eager (scratch).
    DenseSolveNative {
        a_off: usize,
        b_off: usize,
        x_off: usize,
        n: usize,
        nrhs: usize,
    },
    /// Native batched dense solve (`Op::BatchedDenseSolve`, F32) via hipBLAS
    /// `SgetrfBatched`+`SgetrsBatched`. See [`crate::dense_solve_native`].
    BatchedDenseSolveNative {
        a_off: usize,
        b_off: usize,
        x_off: usize,
        batch: usize,
        n: usize,
        nrhs: usize,
    },
    FusedGqaDecodeAttn {
        q_byte_off: u64,
        k_ring_byte_off: u64,
        v_ring_byte_off: u64,
        rel_tab_byte_off: u64,
        rel_proj_byte_off: u64,
        sink_byte_off: u64,
        gate_byte_off: u64,
        kv_len_byte_off: u64,
        out_byte_off: u64,
        scratch_ptr: u64,
        scratch_bytes: u64,
        hq: u32,
        hkv: u32,
        hd: u32,
        rows: u32,
        k_new_byte_off: u64,
        v_new_byte_off: u64,
        ring_last_slot: i32,
        bias_stride: i32,
        rel_extent: i32,
        window: i32,
        qk_scale: f32,
        flags: u32,
    },
    Ink2FusedOp {
        kind: crate::fused_ops_hook::Ink2FusedKind,
        in_byte_offs: Vec<u64>,
        out_byte_off: u64,
    },
    Ink2MoeW13SituF16 {
        rows: u32,
        inter: u32,
        k: u32,
        num_experts: u32,
        n_used: u32,
        gate_cap: f32,
        up_cap: f32,
        round_bf16: i32,
        has_scale: bool,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        scale_byte_off: u64,
        out_byte_off: u64,
    },
    Llada2GroupLimitedGate {
        sig_off: u32,
        route_off: u32,
        out_off: u32,
        n_elems: u32,
        attrs: [u8; 20],
    },
    CausalConvResidual {
        xx_off: u32,
        w_off: u32,
        dyn_off: u32,
        out_off: u32,
        t: u32,
        c: u32,
        k: u32,
        heads: u32,
        has_dyn: u32,
        scale: f32,
    },
    L2RowClip {
        x_off: u32,
        scale_off: u32,
        out_off: u32,
        rows: u32,
        d: u32,
        heads: u32,
        has_scale: u32,
        thr: f32,
        eps: f32,
    },
    SoftcapSwiGlu {
        y_off: u32,
        out_off: u32,
        rows: u32,
        inter: u32,
        gate_cap: f32,
        up_cap: f32,
    },
    TanhGateBlend {
        cur_off: u32,
        msg_off: u32,
        forget_off: u32,
        gain_off: u32,
        out_off: u32,
        n: u32,
    },
    Qwen4HcGroupedRmsNorm {
        x_off: u32,
        gamma_off: u32,
        out_off: u32,
        outer: u32,
        hc: u32,
        d: u32,
        eps: f32,
    },
    Qwen4HcLoSilu {
        lo_off: u32,
        out_off: u32,
        n: u32,
        inv_hc: f32,
    },
    Qwen4HcMixCollapse {
        xn_off: u32,
        gate_off: u32,
        out_off: u32,
        s: u32,
        hc: u32,
        d: u32,
    },
    Qwen4HcCombine {
        res_off: u32,
        y_off: u32,
        inject_off: u32,
        out_off: u32,
        s: u32,
        hc: u32,
        d: u32,
        inv_hc: f32,
    },
    Qwen4SwiGlu2 {
        gate_off: u32,
        up_off: u32,
        out_off: u32,
        n: u32,
    },
    Qwen4MoeCombine {
        down_off: u32,
        probs_off: u32,
        shared_off: u32,
        sgate_off: u32,
        out_off: u32,
        s: u32,
        top_k: u32,
        d: u32,
        probs_stride: u32,
        sgate_stride: u32,
    },
    Qwen4HcCombineRmsNorm {
        res_off: u32,
        y_off: u32,
        inject_off: u32,
        gamma_off: u32,
        combine_out_off: u32,
        norm_out_off: u32,
        s: u32,
        hc: u32,
        d: u32,
        inv_hc: f32,
        eps: f32,
    },
    Qwen4HcCombineRmsNormMixQ8Gguf {
        res_off: u32,
        y_off: u32,
        inject_off: u32,
        gamma_off: u32,
        combine_out_off: u32,
        norm_out_off: u32,
        n0: u32,
        n1: u32,
        w0_byte_off: u64,
        w1_byte_off: u64,
        out0_off: u32,
        out1_off: u32,
        inv_hc: f32,
        eps: f32,
        silu_scale0_bits: u32,
    },
    Qwen4MoeRouter {
        logits_off: u32,
        out_off: u32,
        rows: u32,
        num_experts: u32,
        in_row_stride: u32,
        top_k: u32,
        routed_scaling: f32,
    },
    Qwen4MoeRouterProj {
        a_off: u32,
        b_off: u32,
        logits_off: u32,
        out_off: u32,
        rows: u32,
        k: u32,
        num_experts: u32,
        in_row_stride: u32,
        top_k: u32,
        routed_scaling: f32,
    },
    Qwen4SigmoidMul {
        y_off: u32,
        gate_off: u32,
        out_off: u32,
        n: u32,
        row_elems: u32,
        row_stride: u32,
    },
    Qwen4CarriedConv1d {
        x_off: u32,
        state_off: u32,
        w_off: u32,
        shift_off: u32,
        out_off: u32,
        seq: u32,
        channels: u32,
        k: u32,
        dilation: u32,
        flags: u32,
    },
    Qwen4CarriedConv1dRing {
        x_off: u32,
        conv_ring_off: u32,
        w_off: u32,
        ctrl_off: u32,
        out_off: u32,
        seq: u32,
        channels: u32,
        k: u32,
        dilation: u32,
        flags: u32,
        ring_slots: u32,
    },
    Qwen4GdnLazy {
        q_byte_off: u64,
        k_byte_off: u64,
        v_byte_off: u64,
        g_byte_off: u64,
        beta_byte_off: u64,
        state_byte_off: u64,
        ring_byte_off: u64,
        ctrl_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        state_size: u32,
        gate_per_channel: u32,
        v_row_stride: u32,
        ring_slots: u32,
    },
    Qwen4GdnPrep {
        conv_off: u32,
        alpha_off: u32,
        beta_off: u32,
        ssm_a_off: u32,
        dt_bias_off: u32,
        pad_off: u32,
        out_off: u32,
        s: u32,
        nk: u32,
        nv: u32,
        state: u32,
        conv_dim: u32,
        eps: f32,
        has_pad: u32,
    },
    Qwen4GdnGatedRmsNorm {
        scan_off: u32,
        z_off: u32,
        gamma_off: u32,
        out_off: u32,
        outer: u32,
        n: u32,
        eps: f32,
        use_sigmoid: u32,
    },
    Qwen4GdnGatedRmsNormMatmulQ8Gguf {
        m: u32,
        k: u32,
        n: u32,
        scan_off: u32,
        z_off: u32,
        gamma_off: u32,
        w_byte_off: u64,
        out_off: u32,
        head_dim: u32,
        eps: f32,
        use_sigmoid: u32,
    },
    Qwen4CarriedConv1dGdnPrep {
        x_off: u32,
        state_off: u32,
        conv_w_off: u32,
        shift_off: u32,
        conv_out_off: u32,
        alpha_off: u32,
        beta_off: u32,
        ssm_a_off: u32,
        dt_bias_off: u32,
        pad_off: u32,
        prep_out_off: u32,
        nk: u32,
        nv: u32,
        state: u32,
        conv_dim: u32,
        conv_k: u32,
        has_shift: u32,
        has_pad: u32,
        eps: f32,
    },
    Qwen4CarriedConv1dRingGdnPrep {
        x_off: u32,
        conv_ring_off: u32,
        conv_w_off: u32,
        ctrl_off: u32,
        conv_out_off: u32,
        alpha_off: u32,
        beta_off: u32,
        ssm_a_off: u32,
        dt_bias_off: u32,
        pad_off: u32,
        prep_out_off: u32,
        s: u32,
        nk: u32,
        nv: u32,
        state: u32,
        conv_dim: u32,
        conv_k: u32,
        ring_slots: u32,
        has_pad: u32,
        eps: f32,
    },
    Qwen4GdnLazyFused3 {
        x_off: u32,
        conv_ring_off: u32,
        conv_w_off: u32,
        ctrl_off: u32,
        alpha_off: u32,
        beta_off: u32,
        ssm_a_off: u32,
        dt_bias_off: u32,
        pad_off: u32,
        state_off: u32,
        ring_off: u32,
        dst_off: u32,
        s: u32,
        nk: u32,
        nv: u32,
        conv_ring_slots: u32,
        ring_slots: u32,
        has_pad: u32,
        eps: f32,
    },
    Qwen4GdnLazyFused35l {
        desc_byte_off: u64,
        counters_byte_off: u64,
        n_layers: u32,
        s: u32,
        nk: u32,
        nv: u32,
        conv_ring_slots: u32,
        ring_slots: u32,
        has_pad: u32,
        eps: f32,
    },
    Qwen4GdnFused3M1 {
        x_off: u32,
        conv_state_off: u32,
        conv_w_off: u32,
        shift_off: u32,
        conv_out_off: u32,
        alpha_off: u32,
        beta_off: u32,
        ssm_a_off: u32,
        dt_bias_off: u32,
        pad_off: u32,
        state_off: u32,
        dst_off: u32,
        nk: u32,
        nv: u32,
        has_shift: u32,
        has_pad: u32,
        eps: f32,
    },
    Qwen4PerHeadRmsRope {
        x_off: u32,
        gamma_off: u32,
        cos_off: u32,
        sin_off: u32,
        out_off: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        half: u32,
        rot_half: u32,
        in_row_stride: u32,
        eps: f32,
    },
    Qwen4QsaAppendAndSelect {
        idx_pooled_byte_off: u64,
        idx_tail_byte_off: u64,
        q_idx_byte_off: u64,
        k_raw_byte_off: u64,
        k_gain_byte_off: u64,
        cos_b_byte_off: u64,
        sin_b_byte_off: u64,
        ctrl_byte_off: u64,
        out_byte_off: u64,
        s: u32,
        r: u32,
        nh_idx: u32,
        hd_idx: u32,
        rope_half: u32,
        rot_half: u32,
        k_sel: u32,
        max_blocks_past: u32,
        b_new_max: u32,
        sel_stride: u32,
        eps: f32,
    },
    Qwen4KvQuantizeQ8 {
        k_cur_byte_off: u64,
        v_cur_byte_off: u64,
        stage_byte_off: u64,
        s: u32,
        n_kv: u32,
        head_dim: u32,
        group_size: u32,
    },
    Qwen4KvQ8Attend {
        q_byte_off: u64,
        past_k_byte_off: u64,
        past_v_byte_off: u64,
        k_aux_byte_off: u64,
        v_aux_byte_off: u64,
        stage_byte_off: u64,
        sel_byte_off: u64,
        ctrl_byte_off: u64,
        out_byte_off: u64,
        heads: u32,
        n_kv: u32,
        seq_q: u32,
        head_dim: u32,
        group_size: u32,
        sel_stride: u32,
        has_qsa: u32,
        is_int8: u32,
        max_cells: u32,
        scale_bits: u32,
    },
    DflashDynConv {
        x_off: u32,
        delta_off: u32,
        base_off: u32,
        out_off: u32,
        b: u32,
        s: u32,
        h: u32,
        k: u32,
        gsz: u32,
        side: u32,
    },
    DflashSwiGluSplit {
        gu_off: u32,
        out_off: u32,
        rows: u32,
        inter: u32,
    },
    DflashGqaAttnSplitK {
        q_off: u32,
        pk_off: u32,
        pv_off: u32,
        bk_off: u32,
        bv_off: u32,
        mask_off: u32,
        out_off: u32,
        scratch_ptr: u64,
        batch: u32,
        block: u32,
        past: u32,
        nh: u32,
        nkv: u32,
        dh: u32,
        split_k: u32,
    },
    /// Fused multi-scale deformable attention (host compute between GPU segments).
    MsDeformAttnHost {
        in_offs: Vec<(u32, u32)>, // (f32_off, f32_len) per input
        out_off: u32,
        out_len: u32,
        attrs: Vec<u8>,
    },
    /// Host-delegate `collective.*` op (all_reduce / all_gather / reduce_scatter
    /// / Megatron f/g). Staged off-GPU and run through the registered rlx-cpu
    /// collective kernel. See `crate::collective_host`. Offsets/lengths are in
    /// f32 elements (ROCm arena convention).
    CollectiveHost {
        name: String,
        in_off: u32,
        in_len: u32,
        out_off: u32,
        out_len: u32,
        attrs: Vec<u8>,
    },
    UmapKnn {
        pairwise_off: u32,
        out_off: u32,
        n: u32,
        k: u32,
    },
    /// Raw-GPU custom op (`RocmGpuKernel`): hipRTC-compiled HIP-C launched
    /// against the arena buffer, no host roundtrip. Offsets baked at compile
    /// time; the kernel is resolved by `name` (hipRTC-compiled on first launch).
    RocmGpuKernel {
        name: String,
        out_off: u32,
        out_len: u32,
        in_offs: Vec<(u32, u32)>, // (f32_off, f32_len) per input, ≤ MAX_INPUTS
    },
    GaussianSplatRender {
        positions_off: u32,
        positions_len: u32,
        scales_off: u32,
        scales_len: u32,
        rotations_off: u32,
        rotations_len: u32,
        opacities_off: u32,
        opacities_len: u32,
        colors_off: u32,
        colors_len: u32,
        sh_coeffs_off: u32,
        sh_coeffs_len: u32,
        meta_off: u32,
        dst_off: u32,
        dst_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    GaussianSplatRenderBackward {
        positions_off: u32,
        positions_len: u32,
        scales_off: u32,
        scales_len: u32,
        rotations_off: u32,
        rotations_len: u32,
        opacities_off: u32,
        opacities_len: u32,
        colors_off: u32,
        colors_len: u32,
        sh_coeffs_off: u32,
        sh_coeffs_len: u32,
        meta_off: u32,
        d_loss_off: u32,
        d_loss_len: u32,
        packed_off: u32,
        packed_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
        loss_grad_clip: f32,
        sh_band: u32,
        max_anisotropy: f32,
    },
    GaussianSplatPrepare {
        positions_off: u32,
        positions_len: u32,
        scales_off: u32,
        scales_len: u32,
        rotations_off: u32,
        rotations_len: u32,
        opacities_off: u32,
        opacities_len: u32,
        colors_off: u32,
        colors_len: u32,
        sh_coeffs_off: u32,
        sh_coeffs_len: u32,
        meta_off: u32,
        meta_len: u32,
        prep_off: u32,
        prep_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    GaussianSplatRasterize {
        prep_off: u32,
        prep_len: u32,
        meta_off: u32,
        meta_len: u32,
        dst_off: u32,
        dst_len: u32,
        count: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    RmsNormBackwardInput {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RmsNormBackwardGamma {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dgamma_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RmsNormBackwardBeta {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dbeta_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RopeBackward {
        dy_byte_off: u64,
        cos_byte_off: u64,
        sin_byte_off: u64,
        dx_byte_off: u64,
        batch: u32,
        seq: u32,
        hidden: u32,
        head_dim: u32,
        n_rot: u32,
        cos_len: u32,
        /// The cos/sin table's own last dimension — see `rlx_rope_bwd`.
        cos_row_stride: u32,
        /// GptJ pairing (adjacent lanes) rather than NeoX rotate-half. Must
        /// match the forward `Step::Rope` this is the adjoint of.
        interleaved: bool,
    },
    CumsumBackward {
        dy_byte_off: u64,
        dx_byte_off: u64,
        rows: u32,
        cols: u32,
        exclusive: bool,
    },
    GatherBackward {
        dy_byte_off: u64,
        indices_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        axis_dim: u32,
        num_idx: u32,
        trailing: u32,
    },
    MaxPool2dBackward {
        x_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
    },
    Conv2dBackwardInput {
        // u64: arena can exceed 4 GiB; u32 byte offsets wrap (same as CUDA).
        dy_byte_off: u64,
        w_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    Conv2dBackwardWeight {
        x_byte_off: u64,
        dy_byte_off: u64,
        dw_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw_dil: u32,
        groups: u32,
    },
    MaxPool3dBackward {
        x_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
    },
    Conv3dBackwardInput {
        dy_byte_off: u64,
        w_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    Conv3dBackwardWeight {
        x_byte_off: u64,
        dy_byte_off: u64,
        dw_byte_off: u64,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w: u32,
        c_out: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw_dil: u32,
        groups: u32,
    },
    Pool1d {
        n: u32,
        c: u32,
        l: u32,
        l_out: u32,
        kl: u32,
        sl: u32,
        pl: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Pool2d {
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Pool3d {
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Conv1d {
        n: u32,
        c_in: u32,
        c_out: u32,
        l: u32,
        l_out: u32,
        kl: u32,
        sl: u32,
        pl: u32,
        dl: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    Conv2d {
        n: u32,
        c_in: u32,
        c_out: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
        // Fused bias + activation epilogue (from `Op::FusedConvBiasAct`).
        // `has_bias=0` / `act_id=0xFFFF` for a plain `Op::Conv`. MIOpen has
        // no fused conv-bias-act path; when set, run `conv_bias_act_epilogue`
        // after MIOpen or the direct conv kernel (same as CUDA without cuDNN).
        has_bias: u32,
        bias_off_f32: u32,
        act_id: u32,
        // Optional residual add before the activation, from
        // `Op::FusedConvBiasAct { has_residual: true }`.
        has_residual: u32,
        residual_off_f32: u32,
    },
    Conv3d {
        n: u32,
        c_in: u32,
        c_out: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    LayerNorm2d {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        eps_bits: u32,
    },
    ConvTranspose2d {
        src_off: u32,
        w_off: u32,
        dst_off: u32,
        n: u32,
        c_in: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    /// NCDHW ConvTranspose3d (PyTorch weight layout).
    ConvTranspose3d {
        n: u32,
        c_in: u32,
        c_out: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    /// Fused SwiGLU: `up * silu(gate)` on concatenated `[..., 2*n_half]`.
    FusedSwiGLU {
        in_off: u32,
        out_off: u32,
        n_half: u32,
        total: u32,
        gate_first: u32,
    },
    GroupNorm {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
        /// Activation applied as the norm writes (0 none, 1 ReLU, 2 LeakyReLU
        /// with `alpha_bits`, 3 SiLU); `dst_off` is then the activation's
        /// output (`rlx_opt::memory::adjacent_group_norm_activations`).
        act: u32,
        alpha_bits: u32,
        /// f32 offset of the split kernels' statistics scratch, shared by
        /// every group norm — a write, so concurrent streams order them.
        stats_off: u32,
    },
    GroupNormBackwardInput {
        x_off: u32,
        gamma_off: u32,
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
    },
    GroupNormBackwardGamma {
        x_off: u32,
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
    },
    GroupNormBackwardBeta {
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    /// Channels-last BatchNormInference (frozen μ/σ²). Inputs
    /// `[x, gamma, beta, mean, var]`.
    BatchNormInference {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        mean_off: u32,
        var_off: u32,
        dst_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dx. Inputs `[x, gamma, mean, var, dy]`
    /// (x/mean unused at runtime).
    BatchNormInferenceBackwardInput {
        gamma_off: u32,
        var_off: u32,
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dγ. Inputs `[x, mean, var, dy]`.
    BatchNormInferenceBackwardGamma {
        x_off: u32,
        mean_off: u32,
        var_off: u32,
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dβ. Input `[dy]`.
    BatchNormInferenceBackwardBeta {
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
    },
    /// Last-axis LayerNorm backward w.r.t. input. Inputs `[x, gamma, dy]`.
    LayerNormBackwardInput {
        x_off: u32,
        gamma_off: u32,
        dy_off: u32,
        out_off: u32,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    /// Last-axis LayerNorm backward w.r.t. gamma. Inputs `[x, dy]`.
    LayerNormBackwardGamma {
        x_off: u32,
        dy_off: u32,
        out_off: u32,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    /// Native `Op::FakeQuantize` Fixed (scale input).
    /// Also used for `Op::FakeQuantizeLSQ` (same forward).
    FakeQuantizeFixed {
        in_off: u32,
        scale_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// `Op::DoubleSingle` (`double_single.cu`, shared with CUDA): f64 as
    /// (hi, lo) f32 pairs.
    DoubleSingle {
        args: rlx_gpu_kernels::DfArgs,
    },
    /// Native `Op::RoundToFormat` (`round_to_format.cu`); `mode` 0 none,
    /// 1 per-tensor (`amax_off`), 2 per block.
    RoundToFormat {
        in_off: u32,
        amax_off: u32,
        out_off: u32,
        n: u32,
        last_dim: u32,
        block: u32,
        mode: u32,
        man_bits: i32,
        emin: i32,
        emax: i32,
        max_bits: u32,
    },
    /// Native `Op::FakeQuantize` PerBatch (derive scale from max abs).
    FakeQuantizePerBatch {
        in_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantize` EMA (running scale state, mutated in place).
    FakeQuantizeEma {
        in_off: u32,
        scale_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
        decay_bits: u32,
    },
    /// Native INT8 `Op::Quantize`. Affine table in `meta_buffers[meta_idx]`
    /// as `[scale_bits, zp_i32, …]` per channel. `q_byte_off` is an arena
    /// byte offset (I8 slot).
    QuantizeI8 {
        in_off: u32,
        q_byte_off: u64,
        n: u32,
        chan_dim: u32,
        inner: u32,
        meta_idx: usize,
    },
    /// Native INT8 `Op::Dequantize`. Affine packing matches `QuantizeI8`.
    DequantizeI8 {
        q_byte_off: u64,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        meta_idx: usize,
    },
    /// Native real-INT8 `Op::QMatMul`. `x`/`w`/`out` are packed i8 byte
    /// offsets; `bias_off` is an f32-lane index (I32 stored as float).
    QMatMul {
        m: u32,
        k: u32,
        n: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        bias_off: u32,
        out_byte_off: u64,
        x_zp: i32,
        w_zp: i32,
        out_zp: i32,
        mult_bits: u32,
    },
    /// Native real-INT8 `Op::QConv2d` (NCHW). Packed i8 x/w/out; bias is
    /// f32-lane I32 (same convention as `QMatMul`).
    QConv2d {
        n: u32,
        c_in: u32,
        c_out: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        bias_off: u32,
        out_byte_off: u64,
        x_zp: i32,
        w_zp: i32,
        out_zp: i32,
        mult_bits: u32,
    },
    /// Native `Op::FakeQuantizeLSQBackwardX` (STE-clipped).
    FakeQuantizeLsqBwdX {
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        dx_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantizeLSQBackwardScale` (per-channel ψ reduce).
    FakeQuantizeLsqBwdScale {
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        dscale_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantizeBackward` (PerBatch scale + STE).
    /// `ste_kind`: 0 Identity, 1 ClippedIdentity, 2 Tanh, 3 HardTanh.
    FakeQuantizeBackward {
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
        ste_kind: u32,
    },
    ResizeNearest2x {
        src_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    Interpolate3d {
        src_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        d_in: u32,
        h_in: u32,
        w_in: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
    },
    /// Standalone complex `Op::Cast` on the simulated-complex f32-lane arena
    /// (`complex_cast.cu`, shared with rlx-cuda). `mode` picks one of six pure
    /// lane-move directions (real↔C64, real↔C128, C64↔C128); `n` is the
    /// complex-element count. Byte offsets are u32 (rocm arena convention); the
    /// dispatch widens `byte_off/4` to u64 before launch because the kernel
    /// declares its offset params `unsigned long long` — passing a u32 would
    /// leave the high word as stack garbage.
    ComplexCast {
        n: u32,
        in_byte_off: u64,
        out_byte_off: u64,
        mode: u32,
    },
    /// Element-wise C64 binary (`binary_c64.cu`, shared with rlx-cuda):
    /// add/sub/mul/div reading BOTH `[re, im]` lanes per element, with modulo
    /// broadcast (`n_a`/`n_b` are the operands' complex-element counts). `n` is
    /// the output complex-element count; byte offsets are u32 (widened to u64 at
    /// launch to match the kernel's `unsigned long long` params).
    BinaryC64 {
        n: u32,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        op: u32,
        n_a: u32,
        n_b: u32,
    },
    /// `|z|² = re² + im²` (`complex_wirtinger.cu` / `complex_norm_sq`).
    /// `n` is the complex-element count; output is real F32 (one lane per elem).
    ComplexNormSq {
        n: u32,
        src_byte_off: u64,
        dst_byte_off: u64,
    },
    /// Wirtinger VJP of ComplexNormSq: `dz = g · z` (`complex_norm_sq_backward`).
    /// `z` is C64, `g` is real F32, `dz` is C64.
    ComplexNormSqBackward {
        n: u32,
        z_byte_off: u64,
        g_byte_off: u64,
        dz_byte_off: u64,
    },
    /// Element-wise C64 conjugate: `(re, -im)` (`conjugate_c64`).
    ConjugateC64 {
        n: u32,
        src_byte_off: u64,
        dst_byte_off: u64,
    },
    FusedBinaryUnary {
        n: u32,
        a_off: u32,
        b_off: u32,
        out_off: u32,
        bin_op: u32,
        un_op: u32,
    },
    /// PLAN L2 — interpreted N-ary element-wise chain. The chain
    /// encoding (input_offs[8] + chain[64]) lives in `meta_buffers`
    /// and is indexed via `meta_idx`. One thread per output element;
    /// each thread walks the chain in registers and writes the final
    /// result to `arena[dst_off + i]`. Caps: 16 steps, 8 inputs.
    /// Kernel source shared with rlx-cuda (`elementwise_region.cu`).
    /// `input_offs` mirrors what's packed in `meta` and is kept in
    /// the Step so the multi-stream scheduler can resolve
    /// producer-consumer dependencies without unpacking metadata.
    ElementwiseRegion {
        len: u32,
        num_inputs: u32,
        num_steps: u32,
        dst_off: u32,
        input_offs: [u32; 16],
        /// PLAN L2 quality fast path: per-input scalar-broadcast bitfield.
        scalar_input_mask: u32,
        /// PLAN L2 quality general broadcast: per-input element count.
        /// `0` ⇒ no broadcast (kernel reads gid); `>0` ⇒ kernel reads
        /// `arena[input_offs[i] + (gid % input_modulus[i])]`.
        input_modulus: [u32; 16],
        meta_idx: usize,
        spatial_prologue: bool,
        prologue_w: u32,
        prologue_h: u32,
        prologue_nc: u32,
    },
    BatchElementwiseRegion {
        slice_len: u32,
        num_batch: u32,
        num_steps: u32,
        base_dst_off: u32,
        slice_elems: u32,
        batch_input_offs: [u32; 64],
        batch_offs_idx: usize,
        meta_idx: usize,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
    },
}

pub(crate) fn step_name(step: &Step) -> &'static str {
    match step {
        Step::Matmul { .. } => "rlx::Matmul",
        Step::ScaledMatMul { .. } => "rlx::ScaledMatMul",
        Step::ScaledQuantScale { .. } => "rlx::ScaledQuantScale",
        Step::ScaledQuantizeFp8 { .. } => "rlx::ScaledQuantizeFp8",
        Step::ScaledMatMulDecode { .. } => "rlx::ScaledMatMulDecode",
        Step::ScaledGroupedMatMulDecode { .. } => "rlx::ScaledGroupedMatMulDecode",
        Step::ScaledQuantScaleGeneral { .. } => "rlx::ScaledQuantScaleGeneral",
        Step::ScaledQuantizeGeneral { .. } => "rlx::ScaledQuantizeGeneral",
        Step::ScaledDequantizeGeneral { .. } => "rlx::ScaledDequantizeGeneral",
        Step::Binary { .. } => "rlx::Binary",
        Step::BinaryBroadcast { .. } => "rlx::BinaryBroadcast",
        Step::Compare { .. } => "rlx::Compare",
        Step::Unary { .. } => "rlx::Unary",
        Step::Where { .. } => "rlx::Where",
        Step::Fma { .. } => "rlx::Fma",
        Step::Reduce { .. } => "rlx::Reduce",
        Step::Softmax { .. } => "rlx::Softmax",
        Step::ReluBackward { .. } => "rlx::ReluBackward",
        Step::ActivationBackward { .. } => "rlx::ActivationBackward",
        Step::SoftmaxCrossEntropy { .. } => "rlx::SoftmaxCrossEntropy",
        Step::SoftmaxCrossEntropyWithLogits { .. } => "rlx::SoftmaxCrossEntropyWithLogits",
        Step::SoftmaxCrossEntropyBackward { .. } => "rlx::SoftmaxCrossEntropyBackward",
        Step::LayerNorm { .. } => "rlx::LayerNorm",
        Step::FusedResidualLn { .. } => "rlx::FusedResidualLN",
        Step::FusedResidualRmsNorm { .. } => "rlx::FusedResidualRmsNorm",
        Step::AdaLayerNorm { .. } => "rlx::AdaLayerNorm",
        Step::GatedResidual { .. } => "rlx::GatedResidual",
        Step::AdaLayerNormBackward { .. } => "rlx::AdaLayerNormBackward",
        Step::GatedResidualBackward { .. } => "rlx::GatedResidualBackward",
        Step::Gather { .. } => "rlx::Gather",
        Step::GatherAxis { .. } => "rlx::GatherAxis",
        Step::Narrow { .. } => "rlx::Narrow",
        Step::KvAppend { .. } => "rlx::KvAppend",
        Step::Concat { .. } => "rlx::Concat",
        Step::ConcatMulti { .. } => "rlx::ConcatMulti",
        Step::Transpose { .. } => "rlx::Transpose",
        Step::Expand { .. } => "rlx::Expand",
        Step::Argmax { .. } => "rlx::Argmax",
        Step::Attention { .. } => "rlx::Attention",
        Step::AttentionBackward { .. } => "rlx::AttentionBackward",
        Step::Rope { .. } => "rlx::Rope",
        Step::Cumsum { .. } => "rlx::Cumsum",
        Step::CumScan { .. } => "rlx::CumScan",
        Step::TopK { .. } => "rlx::TopK",
        Step::GroupedMatmul { .. } => "rlx::GroupedMatmul",
        Step::ScatterAddZero { .. } => "rlx::ScatterAdd::zero",
        Step::ScatterAddAcc { .. } => "rlx::ScatterAdd::acc",
        Step::DequantMatmul { .. } => "rlx::DequantMatmul",
        Step::DequantMatmulGguf { .. } => "rlx::DequantMatmulGguf",
        Step::DequantMatmulGgufMulti { .. } => "rlx::DequantMatmulGgufMulti",
        Step::DequantMatmulGgufHcCollapse { .. } => "rlx::DequantMatmulGgufHcCollapse",
        Step::DequantGroupedSwiGluGguf { .. } => "rlx::DequantGroupedSwiGluGguf",
        Step::DequantGroupedSwiGluRideQ8Gguf { .. } => "rlx::DequantGroupedSwiGluRideQ8Gguf",
        Step::DequantGroupedMoeCombineGguf { .. } => "rlx::DequantGroupedMoeCombineGguf",
        Step::DequantGroupedMoeCombineRideQ8Gguf { .. } => {
            "rlx::DequantGroupedMoeCombineRideQ8Gguf"
        }
        Step::DequantGroupedMatmulRideQ8Gguf { .. } => "rlx::DequantGroupedMatmulRideQ8Gguf",
        Step::DequantLmHeadQ4ScreenArgmaxGguf { .. } => "rlx::DequantLmHeadQ4ScreenArgmaxGguf",
        Step::DequantMatmulMlx { .. } => "rlx::DequantMatmulMlx",
        Step::DequantMatmulMxFp4x2 { .. } => "rlx::DequantMatmulMxFp4x2",
        Step::DequantGroupedMatmulGguf { .. } => "rlx::DequantGroupedMatmulGguf",
        Step::DequantGroupedMatmulMlxHost { .. } => "rlx::DequantGroupedMatmulMlxHost",
        Step::DequantGroupedMatmulMlxNative { .. } => "rlx::DequantGroupedMatmulMlxNative",
        Step::Sample { .. } => "rlx::Sample",
        Step::RngNormal { .. } => "rlx::RngNormal",
        Step::RngUniform { .. } => "rlx::RngUniform",
        Step::SelectiveScan { .. } => "rlx::SelectiveScan",
        Step::Fft { .. } => "rlx::Fft",
        Step::FftQ { .. } => "rlx::FftQ",
        Step::LogMelHost { .. } => "rlx::LogMelHost",
        Step::LogMelBackwardHost { .. } => "rlx::LogMelBackwardHost",
        Step::WelchPeaksHost { .. } => "rlx::WelchPeaksHost",
        Step::WelchPeaksGpu { .. } => "rlx::WelchPeaksGpu",
        Step::FftButterflyStage { .. } => "rlx::FftButterflyStage",
        Step::Im2ColHost { .. } => "rlx::Im2ColHost",
        Step::ReverseHost { .. } => "rlx::ReverseHost",
        Step::ArgReduce { .. } => "rlx::ArgReduce",
        Step::AxialRope2d { .. } => "rlx::AxialRope2d",
        Step::GatedDeltaNet { .. } => "rlx::GatedDeltaNet",
        Step::Lstm { .. } => "rlx::Lstm",
        Step::Gru { .. } => "rlx::Gru",
        Step::GruHost { .. } => "rlx::GruHost",
        Step::Rnn { .. } => "rlx::Rnn",
        Step::RnnHost { .. } => "rlx::RnnHost",
        Step::Mamba2 { .. } => "rlx::Mamba2",
        Step::Mamba2Host { .. } => "rlx::Mamba2Host",
        Step::ScanHost { .. } => "rlx::ScanHost",
        Step::HostOp { .. } => "rlx::HostOp",
        Step::CpuIndexing { .. } => "rlx::CpuIndexing",
        Step::IndexingNd { kind, .. } => match kind {
            IndexingNdKind::GatherNd { .. } => "rlx::GatherNd",
            IndexingNdKind::GatherElements { .. } => "rlx::GatherElements",
            IndexingNdKind::ScatterElements { .. } => "rlx::ScatterElements",
            IndexingNdKind::ScatterNd { .. } => "rlx::ScatterNd",
        },
        Step::SpdHost { .. } => "rlx::SpdHost",
        Step::EighNative { .. } => "rlx::EighNative",
        Step::DenseSolveNative { .. } => "rlx::DenseSolveNative",
        Step::BatchedDenseSolveNative { .. } => "rlx::BatchedDenseSolveNative",
        Step::FusedGqaDecodeAttn { .. } => "rlx::FusedGqaDecodeAttn",
        Step::Ink2FusedOp { .. } => "rlx::Ink2FusedOp",
        Step::Ink2MoeW13SituF16 { .. } => "rlx::Ink2MoeW13SituF16",
        Step::Llada2GroupLimitedGate { .. } => "rlx::Llada2GroupLimitedGate",
        Step::CausalConvResidual { .. } => "rlx::CausalConvResidual",
        Step::L2RowClip { .. } => "rlx::L2RowClip",
        Step::SoftcapSwiGlu { .. } => "rlx::SoftcapSwiGlu",
        Step::TanhGateBlend { .. } => "rlx::TanhGateBlend",
        Step::Qwen4HcGroupedRmsNorm { .. } => "rlx::Qwen4HcGroupedRmsNorm",
        Step::Qwen4HcLoSilu { .. } => "rlx::Qwen4HcLoSilu",
        Step::Qwen4HcMixCollapse { .. } => "rlx::Qwen4HcMixCollapse",
        Step::Qwen4HcCombine { .. } => "rlx::Qwen4HcCombine",
        Step::Qwen4SwiGlu2 { .. } => "rlx::Qwen4SwiGlu2",
        Step::Qwen4MoeCombine { .. } => "rlx::Qwen4MoeCombine",
        Step::Qwen4HcCombineRmsNorm { .. } => "rlx::Qwen4HcCombineRmsNorm",
        Step::Qwen4HcCombineRmsNormMixQ8Gguf { .. } => "rlx::Qwen4HcCombineRmsNormMixQ8Gguf",
        Step::Qwen4MoeRouter { .. } => "rlx::Qwen4MoeRouter",
        Step::Qwen4MoeRouterProj { .. } => "rlx::Qwen4MoeRouterProj",
        Step::Qwen4SigmoidMul { .. } => "rlx::Qwen4SigmoidMul",
        Step::Qwen4CarriedConv1d { .. } => "rlx::Qwen4CarriedConv1d",
        Step::Qwen4CarriedConv1dRing { .. } => "rlx::Qwen4CarriedConv1dRing",
        Step::Qwen4GdnLazy { .. } => "rlx::Qwen4GdnLazy",
        Step::Qwen4GdnPrep { .. } => "rlx::Qwen4GdnPrep",
        Step::Qwen4GdnGatedRmsNorm { .. } => "rlx::Qwen4GdnGatedRmsNorm",
        Step::Qwen4GdnGatedRmsNormMatmulQ8Gguf { .. } => "rlx::Qwen4GdnGatedRmsNormMatmulQ8Gguf",
        Step::Qwen4CarriedConv1dGdnPrep { .. } => "rlx::Qwen4CarriedConv1dGdnPrep",
        Step::Qwen4CarriedConv1dRingGdnPrep { .. } => "rlx::Qwen4CarriedConv1dRingGdnPrep",
        Step::Qwen4GdnLazyFused3 { .. } => "rlx::Qwen4GdnLazyFused3",
        Step::Qwen4GdnLazyFused35l { .. } => "rlx::Qwen4GdnLazyFused35l",
        Step::Qwen4GdnFused3M1 { .. } => "rlx::Qwen4GdnFused3M1",
        Step::Qwen4PerHeadRmsRope { .. } => "rlx::Qwen4PerHeadRmsRope",
        Step::Qwen4QsaAppendAndSelect { .. } => "rlx::Qwen4QsaAppendAndSelect",
        Step::Qwen4KvQuantizeQ8 { .. } => "rlx::Qwen4KvQuantizeQ8",
        Step::Qwen4KvQ8Attend { .. } => "rlx::Qwen4KvQ8Attend",
        Step::DflashDynConv { .. } => "rlx::DflashDynConv",
        Step::DflashSwiGluSplit { .. } => "rlx::DflashSwiGluSplit",
        Step::DflashGqaAttnSplitK { .. } => "rlx::DflashGqaAttnSplitK",
        Step::MsDeformAttnHost { .. } => "rlx::MsDeformAttnHost",
        Step::CollectiveHost { .. } => "rlx::CollectiveHost",
        Step::UmapKnn { .. } => "rlx::UmapKnn",
        Step::RocmGpuKernel { .. } => "rlx::RocmGpuKernel",
        Step::GaussianSplatRender { .. } => "rlx::GaussianSplatRender",
        Step::GaussianSplatRenderBackward { .. } => "rlx::GaussianSplatRenderBackward",
        Step::GaussianSplatPrepare { .. } => "rlx::GaussianSplatPrepare",
        Step::GaussianSplatRasterize { .. } => "rlx::GaussianSplatRasterize",
        Step::RmsNormBackwardInput { .. } => "rlx::RmsNormBackwardInput",
        Step::RmsNormBackwardGamma { .. } => "rlx::RmsNormBackwardGamma",
        Step::RmsNormBackwardBeta { .. } => "rlx::RmsNormBackwardBeta",
        Step::RopeBackward { .. } => "rlx::RopeBackward",
        Step::CumsumBackward { .. } => "rlx::CumsumBackward",
        Step::GatherBackward { .. } => "rlx::GatherBackward",
        Step::MaxPool2dBackward { .. } => "rlx::MaxPool2dBackward",
        Step::Conv2dBackwardInput { .. } => "rlx::Conv2dBackwardInput",
        Step::Conv2dBackwardWeight { .. } => "rlx::Conv2dBackwardWeight",
        Step::MaxPool3dBackward { .. } => "rlx::MaxPool3dBackward",
        Step::Conv3dBackwardInput { .. } => "rlx::Conv3dBackwardInput",
        Step::Conv3dBackwardWeight { .. } => "rlx::Conv3dBackwardWeight",
        Step::Pool1d { .. } => "rlx::Pool1d",
        Step::Pool2d { .. } => "rlx::Pool2d",
        Step::Pool3d { .. } => "rlx::Pool3d",
        Step::Conv1d { .. } => "rlx::Conv1d",
        Step::Conv2d { .. } => "rlx::Conv2d",
        Step::Conv3d { .. } => "rlx::Conv3d",
        Step::LayerNorm2d { .. } => "rlx::LayerNorm2d",
        Step::ConvTranspose2d { .. } => "rlx::ConvTranspose2d",
        Step::ConvTranspose3d { .. } => "rlx::ConvTranspose3d",
        Step::FusedSwiGLU { .. } => "rlx::FusedSwiGLU",
        Step::GroupNorm { .. } => "rlx::GroupNorm",
        Step::GroupNormBackwardInput { .. } => "rlx::GroupNormBackwardInput",
        Step::GroupNormBackwardGamma { .. } => "rlx::GroupNormBackwardGamma",
        Step::GroupNormBackwardBeta { .. } => "rlx::GroupNormBackwardBeta",
        Step::BatchNormInference { .. } => "rlx::BatchNormInference",
        Step::BatchNormInferenceBackwardInput { .. } => "rlx::BatchNormInferenceBackwardInput",
        Step::BatchNormInferenceBackwardGamma { .. } => "rlx::BatchNormInferenceBackwardGamma",
        Step::BatchNormInferenceBackwardBeta { .. } => "rlx::BatchNormInferenceBackwardBeta",
        Step::LayerNormBackwardInput { .. } => "rlx::LayerNormBackwardInput",
        Step::LayerNormBackwardGamma { .. } => "rlx::LayerNormBackwardGamma",
        Step::FakeQuantizeFixed { .. } => "rlx::FakeQuantizeFixed",
        Step::FakeQuantizePerBatch { .. } => "rlx::FakeQuantizePerBatch",
        Step::RoundToFormat { .. } => "rlx::RoundToFormat",
        Step::DoubleSingle { .. } => "rlx::DoubleSingle",
        Step::FakeQuantizeEma { .. } => "rlx::FakeQuantizeEma",
        Step::QuantizeI8 { .. } => "rlx::QuantizeI8",
        Step::DequantizeI8 { .. } => "rlx::DequantizeI8",
        Step::QMatMul { .. } => "rlx::QMatMul",
        Step::QConv2d { .. } => "rlx::QConv2d",
        Step::FakeQuantizeLsqBwdX { .. } => "rlx::FakeQuantizeLsqBwdX",
        Step::FakeQuantizeLsqBwdScale { .. } => "rlx::FakeQuantizeLsqBwdScale",
        Step::FakeQuantizeBackward { .. } => "rlx::FakeQuantizeBackward",
        Step::ResizeNearest2x { .. } => "rlx::ResizeNearest2x",
        Step::Interpolate3d { .. } => "rlx::Interpolate3d",
        Step::ComplexCast { .. } => "rlx::ComplexCast",
        Step::BinaryC64 { .. } => "rlx::BinaryC64",
        Step::ComplexNormSq { .. } => "rlx::ComplexNormSq",
        Step::ComplexNormSqBackward { .. } => "rlx::ComplexNormSqBackward",
        Step::ConjugateC64 { .. } => "rlx::ConjugateC64",
        Step::FusedBinaryUnary { .. } => "rlx::FusedBinaryUnary",
        Step::ElementwiseRegion { .. } => "rlx::ElementwiseRegion",
        Step::BatchElementwiseRegion { .. } => "rlx::BatchElementwiseRegion",
    }
}

// ── step_offsets (port from rlx-cuda) ─────────────────────────────────

/// (read offsets, write offsets) for a Step, as leading f32-**element** offsets.
///
/// These are slot identity keys for the multi-stream scheduler, not addresses,
/// so they stay `u32` even though `Step`'s byte offsets are now `u64` — same
/// convention as rlx-cuda. Narrowing here can only make two distinct slots
/// compare equal, which adds a spurious dependency and serialises; it can never
/// make two equal slots differ and drop a real one.
pub(crate) fn step_offsets(step: &Step) -> (Vec<u32>, Vec<u32>) {
    match step {
        Step::ScanHost { desc } => {
            let mut reads = vec![(desc.outer_init_off / 4) as u32];
            reads.extend(desc.bcast_outer.iter().map(|&(o, _)| (o / 4) as u32));
            reads.extend(desc.xs_outer.iter().map(|&(o, _)| (o / 4) as u32));
            (reads, vec![(desc.outer_final_off / 4) as u32])
        }
        Step::HostOp { desc } => {
            let reads = desc.inputs.iter().map(|&(o, _)| (o / 4) as u32).collect();
            (reads, vec![(desc.out_byte_off / 4) as u32])
        }
        Step::CpuIndexing { thunk } => {
            let regions = rlx_cpu::thunk::indexing_thunk_regions(thunk.inner());
            let reads: Vec<u32> = regions[..regions.len().saturating_sub(1)]
                .iter()
                .map(|&(o, _)| (o / 4) as u32)
                .collect();
            let writes = regions
                .last()
                .map(|&(o, _)| vec![(o / 4) as u32])
                .unwrap_or_default();
            (reads, writes)
        }
        // Offsets here are already f32-element indices, not bytes. `data` is
        // read even by the scatters, whose prologue seeds `dst` from it.
        Step::IndexingNd {
            kind,
            data_off,
            idx_off,
            upd_off,
            dst_off,
            ..
        } => {
            let mut reads = vec![*data_off, *idx_off];
            if matches!(
                kind,
                IndexingNdKind::ScatterElements { .. } | IndexingNdKind::ScatterNd { .. }
            ) {
                reads.push(*upd_off);
            }
            (reads, vec![*dst_off])
        }
        Step::SpdHost {
            out_off, inputs, ..
        } => {
            // Offsets already stored in f32 elements.
            let reads = inputs.iter().map(|&(o, _)| o as u32).collect();
            (reads, vec![*out_off as u32])
        }
        Step::EighNative {
            in_off, out_off, ..
        } => (vec![*in_off as u32], vec![*out_off as u32]),
        Step::DenseSolveNative {
            a_off,
            b_off,
            x_off,
            ..
        }
        | Step::BatchedDenseSolveNative {
            a_off,
            b_off,
            x_off,
            ..
        } => (vec![*a_off as u32, *b_off as u32], vec![*x_off as u32]),
        Step::Matmul {
            a_off_f32,
            b_off_f32,
            c_off_f32,
            has_bias,
            bias_off_f32,
            ..
        } => {
            let mut r = vec![*a_off_f32, *b_off_f32];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            (r, vec![*c_off_f32])
        }
        Step::ScaledMatMul {
            lhs_byte_off,
            rhs_byte_off,
            lhs_scale_byte_off,
            rhs_scale_byte_off,
            out_byte_off,
            has_bias,
            bias_byte_off,
            ..
        } => {
            let mut r = vec![
                (*lhs_byte_off / 4) as u32,
                (*rhs_byte_off / 4) as u32,
                (*lhs_scale_byte_off / 4) as u32,
                (*rhs_scale_byte_off / 4) as u32,
            ];
            if *has_bias != 0 {
                r.push((*bias_byte_off / 4) as u32);
            }
            (r, vec![(*out_byte_off / 4) as u32])
        }
        Step::ScaledQuantScale {
            x_off_f32,
            scale_off_f32,
            ..
        } => (vec![*x_off_f32], vec![*scale_off_f32]),
        Step::ScaledQuantizeFp8 {
            x_off_f32,
            scale_off_f32,
            out_byte_off,
            ..
        } => (
            vec![*x_off_f32, *scale_off_f32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::ScaledMatMulDecode {
            lhs_byte_off,
            rhs_byte_off,
            lhs_scale_byte_off,
            rhs_scale_byte_off,
            out_off_f32,
            has_bias,
            bias_off_f32,
            ..
        } => {
            let mut r = vec![
                (*lhs_byte_off / 4) as u32,
                (*rhs_byte_off / 4) as u32,
                (*lhs_scale_byte_off / 4) as u32,
                (*rhs_scale_byte_off / 4) as u32,
            ];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            (r, vec![*out_off_f32])
        }
        Step::ScaledGroupedMatMulDecode {
            input_byte_off,
            weight_byte_off,
            input_scale_byte_off,
            weight_scale_byte_off,
            idx_off_f32,
            out_off_f32,
            has_bias,
            bias_off_f32,
            ..
        } => {
            let mut r = vec![
                (*input_byte_off / 4) as u32,
                (*weight_byte_off / 4) as u32,
                (*input_scale_byte_off / 4) as u32,
                (*weight_scale_byte_off / 4) as u32,
                *idx_off_f32,
            ];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            (r, vec![*out_off_f32])
        }
        Step::ScaledQuantScaleGeneral {
            x_off_f32,
            scale_byte_off,
            ..
        } => (vec![*x_off_f32], vec![(*scale_byte_off / 4) as u32]),
        Step::ScaledQuantizeGeneral {
            x_off_f32,
            scale_byte_off,
            out_byte_off,
            ..
        } => (
            vec![*x_off_f32, (*scale_byte_off / 4) as u32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::ScaledDequantizeGeneral {
            codes_byte_off,
            scale_byte_off,
            out_off_f32,
            ..
        } => (
            vec![(*codes_byte_off / 4) as u32, (*scale_byte_off / 4) as u32],
            vec![*out_off_f32],
        ),
        Step::Binary {
            a_off,
            b_off,
            c_off,
            ..
        }
        | Step::BinaryBroadcast {
            a_off,
            b_off,
            c_off,
            ..
        }
        | Step::Compare {
            a_off,
            b_off,
            c_off,
            ..
        } => (vec![*a_off, *b_off], vec![*c_off]),
        Step::Unary {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Where {
            cond_off,
            x_off,
            y_off,
            out_off,
            ..
        } => (vec![*cond_off, *x_off, *y_off], vec![*out_off]),
        Step::Fma {
            a_off,
            b_off,
            c_off,
            out_off,
            ..
        } => (vec![*a_off, *b_off, *c_off], vec![*out_off]),
        Step::Reduce {
            in_off, out_off, ..
        }
        | Step::Softmax {
            in_off, out_off, ..
        }
        | Step::Argmax {
            in_off, out_off, ..
        }
        | Step::Cumsum {
            in_off, out_off, ..
        }
        | Step::CumScan {
            in_off, out_off, ..
        }
        | Step::Sample {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::ReluBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        }
        | Step::ActivationBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*dx_off]),
        Step::SoftmaxCrossEntropy {
            logits_off,
            targets_off,
            out_off,
            ..
        }
        | Step::SoftmaxCrossEntropyWithLogits {
            logits_off,
            labels_off: targets_off,
            out_off,
            ..
        } => (vec![*logits_off, *targets_off], vec![*out_off]),
        Step::SoftmaxCrossEntropyBackward {
            logits_off,
            labels_off,
            d_loss_off,
            out_off,
            ..
        } => (vec![*logits_off, *labels_off, *d_loss_off], vec![*out_off]),
        Step::RngNormal { dst_byte_off, .. } | Step::RngUniform { dst_byte_off, .. } => {
            (vec![], vec![(*dst_byte_off / 4) as u32])
        }
        Step::TopK {
            in_off,
            out_off,
            scratch_off,
            ..
        } => {
            let mut w = vec![*out_off];
            if *scratch_off != 0 {
                w.push(*scratch_off);
            }
            (vec![*in_off], w)
        }
        Step::LayerNorm {
            in_off,
            gamma_off,
            beta_off,
            out_off,
            ..
        } => (vec![*in_off, *gamma_off, *beta_off], vec![*out_off]),
        Step::FusedResidualLn {
            in_off,
            residual_off,
            bias_off,
            gamma_off,
            beta_off,
            out_off,
            has_bias,
            ..
        } => {
            let mut r = vec![*in_off, *residual_off, *gamma_off, *beta_off];
            if *has_bias != 0 {
                r.push(*bias_off);
            }
            (r, vec![*out_off])
        }
        Step::FusedResidualRmsNorm {
            in_off,
            residual_off,
            bias_off,
            gamma_off,
            beta_off,
            out_off,
            has_bias,
            ..
        } => {
            let mut r = vec![*in_off, *residual_off, *gamma_off, *beta_off];
            if *has_bias != 0 {
                r.push(*bias_off);
            }
            (r, vec![*out_off])
        }
        Step::AdaLayerNorm {
            in_off,
            scale_off,
            shift_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off, *shift_off], vec![*out_off]),
        Step::GatedResidual {
            x_off,
            y_off,
            gate_off,
            out_off,
            ..
        } => (vec![*x_off, *y_off, *gate_off], vec![*out_off]),
        Step::AdaLayerNormBackward {
            x_off,
            scale_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*out_off]),
        Step::GatedResidualBackward {
            y_off,
            gate_off,
            dy_off,
            out_off,
            ..
        } => (vec![*y_off, *gate_off, *dy_off], vec![*out_off]),
        Step::Gather {
            in_off,
            idx_off,
            out_off,
            ..
        } => (vec![*in_off, *idx_off], vec![*out_off]),
        Step::GatherAxis {
            table_off,
            idx_off,
            out_off,
            ..
        } => (vec![*table_off, *idx_off], vec![*out_off]),
        Step::KvAppend {
            src_off, dst_off, ..
        } => (vec![*src_off, *dst_off], vec![*dst_off]),
        Step::Narrow {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Concat {
            in_offs,
            n_in,
            out_off,
            ..
        } => (in_offs[..(*n_in as usize).min(4)].to_vec(), vec![*out_off]),
        Step::ConcatMulti {
            in_offs, out_off, ..
        } => (in_offs.clone(), vec![*out_off]),
        Step::Transpose {
            in_off, out_off, ..
        }
        | Step::Expand {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Attention {
            q_off,
            k_off,
            v_off,
            mask_off,
            mask_kind,
            k_prefix_off,
            v_prefix_off,
            kv_prefix_len,
            out_off,
            ..
        } => {
            let mut r = vec![*q_off, *k_off, *v_off];
            if *kv_prefix_len > 0 {
                r.push(*k_prefix_off);
                r.push(*v_prefix_off);
            }
            if *mask_kind == 2 || *mask_kind == 4 {
                r.push(*mask_off);
            }
            (r, vec![*out_off])
        }
        Step::AttentionBackward {
            q_off,
            k_off,
            v_off,
            dy_off,
            mask_off,
            mask_kind,
            out_off,
            ..
        } => {
            let mut r = vec![*q_off, *k_off, *v_off, *dy_off];
            if *mask_kind == 2 || *mask_kind == 4 {
                r.push(*mask_off);
            }
            (r, vec![*out_off])
        }
        Step::Rope {
            in_off,
            cos_off,
            sin_off,
            out_off,
            ..
        } => (vec![*in_off, *cos_off, *sin_off], vec![*out_off]),
        Step::GroupedMatmul {
            in_off,
            w_off,
            idx_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off, *idx_off], vec![*out_off]),
        Step::ScatterAddZero { out_off, .. } => (vec![], vec![*out_off]),
        Step::ScatterAddAcc {
            upd_off,
            idx_off,
            out_off,
            ..
        } => (vec![*upd_off, *idx_off, *out_off], vec![*out_off]),
        Step::DequantMatmul {
            x_off,
            w_off,
            scale_off,
            zp_off,
            out_off,
            scheme_id,
            ..
        } => {
            let mut r = vec![*x_off, *w_off, *scale_off];
            if *scheme_id == 1 {
                r.push(*zp_off);
            }
            (r, vec![*out_off])
        }
        Step::DequantMatmulGguf {
            x_byte_off,
            w_byte_off,
            out_byte_off,
            ..
        } => {
            // These f32-slot indices feed dependency/aliasing analysis, which is
            // still u32. SATURATE rather than truncate: if two distinct offsets
            // ever collided they would look aliased, so the scheduler
            // over-serializes (safe). Truncation could instead make a real
            // dependency invisible (unsafe). A 17 GB+ arena is the point at which
            // this analysis itself needs widening to u64.
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![slot(*x_byte_off), slot(*w_byte_off)],
                vec![slot(*out_byte_off)],
            )
        }
        Step::DequantMatmulGgufMulti {
            mode,
            n_projs,
            x_byte_off,
            w_byte_offs,
            out_byte_offs,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let np = (*n_projs as usize).min(3);
            let mut reads = Vec::with_capacity(1 + np);
            reads.push(slot(*x_byte_off));
            for &w in &w_byte_offs[..np] {
                reads.push(slot(w));
            }
            let nw = if *mode == 1 { 1 } else { np };
            let writes = out_byte_offs[..nw].iter().map(|&o| slot(o)).collect();
            (reads, writes)
        }
        Step::DequantMatmulGgufHcCollapse {
            x_byte_off,
            w_byte_off,
            xn_off,
            out_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![slot(*x_byte_off), slot(*w_byte_off), *xn_off],
                vec![*out_off],
            )
        }
        Step::DequantGroupedSwiGluGguf {
            x_byte_off,
            w_gate_byte_off,
            w_up_byte_off,
            idx_byte_off,
            out_byte_off,
            pad_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![
                slot(*x_byte_off),
                slot(*w_gate_byte_off),
                slot(*w_up_byte_off),
                slot(*idx_byte_off),
            ];
            if *pad_off != 0 {
                reads.push(*pad_off);
            }
            (reads, vec![slot(*out_byte_off)])
        }
        Step::DequantGroupedMoeCombineGguf {
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            probs_off,
            shared_off,
            sgate_off,
            out_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![
                    slot(*x_byte_off),
                    slot(*w_byte_off),
                    slot(*idx_byte_off),
                    *probs_off,
                    *shared_off,
                    *sgate_off,
                ],
                vec![*out_off],
            )
        }
        Step::DequantGroupedSwiGluRideQ8Gguf {
            x_byte_off,
            w_gate_byte_off,
            w_up_byte_off,
            idx_byte_off,
            out_byte_off,
            pad_off,
            sh_w_gate_byte_off,
            sh_w_up_byte_off,
            sh_out_byte_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![
                slot(*x_byte_off),
                slot(*w_gate_byte_off),
                slot(*w_up_byte_off),
                slot(*idx_byte_off),
                slot(*sh_w_gate_byte_off),
                slot(*sh_w_up_byte_off),
            ];
            if *pad_off != 0 {
                reads.push(*pad_off);
            }
            (reads, vec![slot(*out_byte_off), slot(*sh_out_byte_off)])
        }
        Step::DequantGroupedMoeCombineRideQ8Gguf {
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            probs_off,
            sh_x_off,
            sh_w_byte_off,
            sgate_off,
            out_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![
                    slot(*x_byte_off),
                    slot(*w_byte_off),
                    slot(*idx_byte_off),
                    *probs_off,
                    *sh_x_off,
                    slot(*sh_w_byte_off),
                    *sgate_off,
                ],
                vec![*out_off],
            )
        }
        Step::DequantGroupedMatmulRideQ8Gguf {
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            out_byte_off,
            pad_off,
            sh_x_byte_off,
            sh_w_byte_off,
            sh_out_byte_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![
                slot(*x_byte_off),
                slot(*w_byte_off),
                slot(*idx_byte_off),
                slot(*sh_x_byte_off),
                slot(*sh_w_byte_off),
            ];
            if *pad_off != 0 {
                reads.push(*pad_off);
            }
            (reads, vec![slot(*out_byte_off), slot(*sh_out_byte_off)])
        }
        Step::DequantLmHeadQ4ScreenArgmaxGguf {
            x_byte_off,
            w_byte_off,
            scores_byte_off,
            out_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![slot(*x_byte_off), slot(*w_byte_off)],
                vec![slot(*scores_byte_off), *out_off],
            )
        }
        Step::DequantMatmulMlx {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            zp_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_byte_off / 4) as u32,
                (scale_byte_off / 4) as u32,
                (zp_byte_off / 4) as u32,
            ],
            vec![(out_byte_off / 4) as u32],
        ),
        Step::DequantMatmulMxFp4x2 {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_byte_off / 4) as u32,
                (scale_byte_off / 4) as u32,
            ],
            vec![(out_byte_off / 4) as u32],
        ),
        Step::DequantGroupedMatmulGguf {
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                vec![slot(*x_byte_off), slot(*w_byte_off), slot(*idx_byte_off)],
                vec![slot(*out_byte_off)],
            )
        }
        Step::DequantGroupedMatmulMlxHost {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            zp_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_byte_off / 4) as u32,
                (scale_byte_off / 4) as u32,
                (zp_byte_off / 4) as u32,
                (idx_byte_off / 4) as u32,
            ],
            vec![(out_byte_off / 4) as u32],
        ),
        Step::DequantGroupedMatmulMlxNative {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_byte_off / 4) as u32,
                (scale_byte_off / 4) as u32,
                (idx_byte_off / 4) as u32,
            ],
            vec![(out_byte_off / 4) as u32],
        ),
        Step::SelectiveScan {
            x_off,
            delta_off,
            a_off,
            b_off,
            c_off,
            out_off,
            ..
        } => (
            vec![*x_off, *delta_off, *a_off, *b_off, *c_off],
            vec![*out_off],
        ),
        Step::Fft {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::FftQ {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::LogMelHost {
            spec_byte_off,
            filt_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*spec_byte_off / 4) as u32, (*filt_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::LogMelBackwardHost {
            spec_byte_off,
            filt_byte_off,
            dy_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (*spec_byte_off / 4) as u32,
                (*filt_byte_off / 4) as u32,
                (*dy_byte_off / 4) as u32,
            ],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::WelchPeaksHost {
            spec_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*spec_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::WelchPeaksGpu {
            spec_off, dst_off, ..
        } => (vec![*spec_off], vec![*dst_off]),
        Step::FftButterflyStage {
            state_off,
            out_off,
            gate_off,
            rev_off,
            tw_re_off,
            tw_im_off,
            ..
        } => (
            vec![*state_off, *gate_off, *rev_off, *tw_re_off, *tw_im_off],
            vec![*out_off],
        ),
        Step::Im2ColHost {
            x_byte_off,
            col_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32],
            vec![(*col_byte_off / 4) as u32],
        ),
        Step::ReverseHost {
            src_byte_off,
            dst_byte_off,
            ..
        }
        | Step::ArgReduce {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::AxialRope2d {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::GatedDeltaNet {
            q_byte_off,
            k_byte_off,
            v_byte_off,
            g_byte_off,
            beta_byte_off,
            state_byte_off,
            dst_byte_off,
            use_carry,
            save_checkpoints,
            ..
        } => {
            let mut reads = vec![
                (q_byte_off / 4) as u32,
                (k_byte_off / 4) as u32,
                (v_byte_off / 4) as u32,
                (g_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
            ];
            if *use_carry {
                reads.push((state_byte_off / 4) as u32);
            }
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *use_carry && !*save_checkpoints {
                writes.push((state_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Lstm {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            h0_byte_off,
            c0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                // h0/c0 are read and (decode) written back in place.
                reads.push((h0_byte_off / 4) as u32);
                reads.push((c0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
                writes.push((c0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Gru {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            b_ih_byte_off,
            b_hh_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (b_ih_byte_off / 4) as u32,
                (b_hh_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::GruHost {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            b_ih_byte_off,
            b_hh_byte_off,
            h0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (b_ih_byte_off / 4) as u32,
                (b_hh_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                reads.push((h0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Rnn {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::RnnHost {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            h0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                reads.push((h0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Mamba2 {
            x_byte_off,
            dt_byte_off,
            a_byte_off,
            b_byte_off,
            c_byte_off,
            dst_byte_off,
            ..
        }
        | Step::Mamba2Host {
            x_byte_off,
            dt_byte_off,
            a_byte_off,
            b_byte_off,
            c_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (dt_byte_off / 4) as u32,
                (a_byte_off / 4) as u32,
                (b_byte_off / 4) as u32,
                (c_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::GaussianSplatRender {
            positions_off,
            positions_len: _,
            scales_off,
            scales_len: _,
            rotations_off,
            rotations_len: _,
            opacities_off,
            opacities_len: _,
            colors_off,
            colors_len: _,
            sh_coeffs_off,
            sh_coeffs_len: _,
            meta_off,
            dst_off,
            ..
        } => (
            vec![
                positions_off / 4,
                scales_off / 4,
                rotations_off / 4,
                opacities_off / 4,
                colors_off / 4,
                sh_coeffs_off / 4,
                meta_off / 4,
            ],
            vec![dst_off / 4],
        ),
        Step::GaussianSplatRenderBackward {
            positions_off,
            positions_len: _,
            scales_off,
            scales_len: _,
            rotations_off,
            rotations_len: _,
            opacities_off,
            opacities_len: _,
            colors_off,
            colors_len: _,
            sh_coeffs_off,
            sh_coeffs_len: _,
            meta_off,
            d_loss_off,
            d_loss_len: _,
            packed_off,
            ..
        } => (
            vec![
                positions_off / 4,
                scales_off / 4,
                rotations_off / 4,
                opacities_off / 4,
                colors_off / 4,
                sh_coeffs_off / 4,
                meta_off / 4,
                d_loss_off / 4,
            ],
            vec![packed_off / 4],
        ),
        Step::GaussianSplatPrepare {
            positions_off,
            scales_off,
            rotations_off,
            opacities_off,
            colors_off,
            sh_coeffs_off,
            meta_off,
            prep_off,
            ..
        } => (
            vec![
                positions_off / 4,
                scales_off / 4,
                rotations_off / 4,
                opacities_off / 4,
                colors_off / 4,
                sh_coeffs_off / 4,
                meta_off / 4,
            ],
            vec![prep_off / 4],
        ),
        Step::GaussianSplatRasterize {
            prep_off,
            meta_off,
            dst_off,
            ..
        } => (vec![prep_off / 4, meta_off / 4], vec![dst_off / 4]),
        Step::RmsNormBackwardInput {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::RmsNormBackwardGamma {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dgamma_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dgamma_byte_off / 4) as u32],
        ),
        Step::RmsNormBackwardBeta {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dbeta_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dbeta_byte_off / 4) as u32],
        ),
        Step::RopeBackward {
            dy_byte_off,
            cos_byte_off,
            sin_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![
                (dy_byte_off / 4) as u32,
                (cos_byte_off / 4) as u32,
                (sin_byte_off / 4) as u32,
            ],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::CumsumBackward {
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(dy_byte_off / 4) as u32],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::GatherBackward {
            dy_byte_off,
            indices_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(dy_byte_off / 4) as u32, (indices_byte_off / 4) as u32],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::MaxPool2dBackward {
            x_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv2dBackwardInput {
            dy_byte_off,
            w_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*dy_byte_off / 4) as u32, (*w_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv2dBackwardWeight {
            x_byte_off,
            dy_byte_off,
            dw_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dw_byte_off / 4) as u32],
        ),
        Step::MaxPool3dBackward {
            x_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv3dBackwardInput {
            dy_byte_off,
            w_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*dy_byte_off / 4) as u32, (*w_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv3dBackwardWeight {
            x_byte_off,
            dy_byte_off,
            dw_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dw_byte_off / 4) as u32],
        ),
        Step::Pool1d {
            in_off, out_off, ..
        }
        | Step::Pool2d {
            in_off, out_off, ..
        }
        | Step::Pool3d {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Conv1d {
            in_off,
            w_off,
            out_off,
            ..
        }
        | Step::Conv2d {
            in_off,
            w_off,
            out_off,
            ..
        }
        | Step::Conv3d {
            in_off,
            w_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off], vec![*out_off]),
        Step::LayerNorm2d {
            src_off,
            g_off,
            b_off,
            dst_off,
            ..
        } => (vec![*src_off, *g_off, *b_off], vec![*dst_off]),
        Step::ConvTranspose2d {
            src_off,
            w_off,
            dst_off,
            ..
        } => (vec![*src_off, *w_off], vec![*dst_off]),
        Step::ConvTranspose3d {
            in_off,
            w_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off], vec![*out_off]),
        Step::FusedSwiGLU {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::GroupNorm {
            src_off,
            g_off,
            b_off,
            dst_off,
            stats_off,
            ..
        } => (vec![*src_off, *g_off, *b_off], vec![*dst_off, *stats_off]),
        Step::GroupNormBackwardInput {
            x_off,
            gamma_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off, *dy_off], vec![*out_off]),
        Step::GroupNormBackwardGamma {
            x_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*out_off]),
        Step::GroupNormBackwardBeta {
            dy_off, out_off, ..
        } => (vec![*dy_off], vec![*out_off]),
        Step::BatchNormInference {
            src_off,
            g_off,
            b_off,
            mean_off,
            var_off,
            dst_off,
            ..
        } => (
            vec![*src_off, *g_off, *b_off, *mean_off, *var_off],
            vec![*dst_off],
        ),
        Step::BatchNormInferenceBackwardInput {
            gamma_off,
            var_off,
            dy_off,
            out_off,
            ..
        } => (vec![*gamma_off, *var_off, *dy_off], vec![*out_off]),
        Step::BatchNormInferenceBackwardGamma {
            x_off,
            mean_off,
            var_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *mean_off, *var_off, *dy_off], vec![*out_off]),
        Step::BatchNormInferenceBackwardBeta {
            dy_off, out_off, ..
        } => (vec![*dy_off], vec![*out_off]),
        Step::LayerNormBackwardInput {
            x_off,
            gamma_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off, *dy_off], vec![*out_off]),
        Step::LayerNormBackwardGamma {
            x_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*out_off]),
        Step::FakeQuantizeFixed {
            in_off,
            scale_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off], vec![*out_off]),
        Step::FakeQuantizePerBatch {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::DoubleSingle { args } => (vec![args.a_off, args.b_off], vec![args.out_off]),
        Step::RoundToFormat {
            in_off,
            amax_off,
            out_off,
            mode,
            ..
        } => {
            let mut r = vec![*in_off];
            if *mode == 1 {
                r.push(*amax_off);
            }
            (r, vec![*out_off])
        }
        Step::FakeQuantizeEma {
            in_off,
            scale_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off], vec![*out_off, *scale_off]),
        Step::QuantizeI8 {
            in_off, q_byte_off, ..
        } => (vec![*in_off], vec![(*q_byte_off / 4) as u32]),
        Step::DequantizeI8 {
            q_byte_off,
            out_off,
            ..
        } => (vec![(*q_byte_off / 4) as u32], vec![*out_off]),
        Step::QMatMul {
            x_byte_off,
            w_byte_off,
            bias_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                *bias_off,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::QConv2d {
            x_byte_off,
            w_byte_off,
            bias_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                *bias_off,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::FakeQuantizeLsqBwdX {
            x_off,
            scale_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*dx_off]),
        Step::FakeQuantizeLsqBwdScale {
            x_off,
            scale_off,
            dy_off,
            dscale_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*dscale_off]),
        Step::FakeQuantizeBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*dx_off]),
        Step::ResizeNearest2x {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::Interpolate3d {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::ComplexCast {
            in_byte_off,
            out_byte_off,
            ..
        } => (
            vec![(*in_byte_off / 4) as u32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::BinaryC64 {
            a_byte_off,
            b_byte_off,
            c_byte_off,
            ..
        } => (
            vec![(*a_byte_off / 4) as u32, (*b_byte_off / 4) as u32],
            vec![(*c_byte_off / 4) as u32],
        ),
        Step::ComplexNormSq {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::ComplexNormSqBackward {
            z_byte_off,
            g_byte_off,
            dz_byte_off,
            ..
        } => (
            vec![(*z_byte_off / 4) as u32, (*g_byte_off / 4) as u32],
            vec![(*dz_byte_off / 4) as u32],
        ),
        Step::ConjugateC64 {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::FusedBinaryUnary {
            a_off,
            b_off,
            out_off,
            ..
        } => (vec![*a_off, *b_off], vec![*out_off]),
        Step::ElementwiseRegion {
            dst_off,
            input_offs,
            num_inputs,
            ..
        } => {
            let n = (*num_inputs as usize).min(input_offs.len());
            (input_offs[..n].to_vec(), vec![*dst_off])
        }
        Step::BatchElementwiseRegion {
            base_dst_off,
            batch_input_offs,
            num_batch,
            ..
        } => {
            let n = (*num_batch as usize).min(64);
            (batch_input_offs[..n].to_vec(), vec![*base_dst_off])
        }
        Step::FusedGqaDecodeAttn {
            q_byte_off,
            k_ring_byte_off,
            v_ring_byte_off,
            rel_tab_byte_off,
            rel_proj_byte_off,
            sink_byte_off,
            gate_byte_off,
            kv_len_byte_off,
            out_byte_off,
            rows,
            k_new_byte_off,
            v_new_byte_off,
            flags,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![
                slot(*q_byte_off),
                slot(*k_ring_byte_off),
                slot(*v_ring_byte_off),
                slot(*rel_tab_byte_off),
                slot(*sink_byte_off),
                slot(*gate_byte_off),
                slot(*kv_len_byte_off),
            ];
            if *rows > 1 {
                reads.push(slot(*k_new_byte_off));
                reads.push(slot(*v_new_byte_off));
            }
            if (*flags & crate::gqa_attn_hook::KREG_GQA_FLAG_ONTHEFLY_REL_PROJ) != 0 {
                reads.push(slot(*rel_proj_byte_off));
            }
            (reads, vec![slot(*out_byte_off)])
        }
        Step::Ink2FusedOp {
            in_byte_offs,
            out_byte_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            (
                in_byte_offs.iter().map(|o| slot(*o)).collect(),
                vec![slot(*out_byte_off)],
            )
        }
        Step::Ink2MoeW13SituF16 {
            has_scale,
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            scale_byte_off,
            out_byte_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![slot(*x_byte_off), slot(*w_byte_off), slot(*idx_byte_off)];
            if *has_scale {
                reads.push(slot(*scale_byte_off));
            }
            (reads, vec![slot(*out_byte_off)])
        }
        Step::Llada2GroupLimitedGate {
            sig_off,
            route_off,
            out_off,
            ..
        } => (vec![*sig_off, *route_off], vec![*out_off]),
        Step::CausalConvResidual {
            xx_off,
            w_off,
            dyn_off,
            out_off,
            has_dyn,
            ..
        } => {
            let mut ins = vec![*xx_off, *w_off];
            if *has_dyn != 0 {
                ins.push(*dyn_off);
            }
            (ins, vec![*out_off])
        }
        Step::L2RowClip {
            x_off,
            scale_off,
            out_off,
            has_scale,
            ..
        } => {
            let mut ins = vec![*x_off];
            if *has_scale != 0 {
                ins.push(*scale_off);
            }
            (ins, vec![*out_off])
        }
        Step::SoftcapSwiGlu { y_off, out_off, .. } => (vec![*y_off], vec![*out_off]),
        Step::TanhGateBlend {
            cur_off,
            msg_off,
            forget_off,
            gain_off,
            out_off,
            ..
        } => (
            vec![*cur_off, *msg_off, *forget_off, *gain_off],
            vec![*out_off],
        ),
        Step::Qwen4HcGroupedRmsNorm {
            x_off,
            gamma_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off], vec![*out_off]),
        Step::Qwen4HcLoSilu {
            lo_off, out_off, ..
        } => (vec![*lo_off], vec![*out_off]),
        Step::Qwen4HcMixCollapse {
            xn_off,
            gate_off,
            out_off,
            ..
        } => (vec![*xn_off, *gate_off], vec![*out_off]),
        Step::Qwen4HcCombine {
            res_off,
            y_off,
            inject_off,
            out_off,
            ..
        } => (vec![*res_off, *y_off, *inject_off], vec![*out_off]),
        Step::Qwen4SwiGlu2 {
            gate_off,
            up_off,
            out_off,
            ..
        } => (vec![*gate_off, *up_off], vec![*out_off]),
        Step::Qwen4MoeCombine {
            down_off,
            probs_off,
            shared_off,
            sgate_off,
            out_off,
            ..
        } => (
            vec![*down_off, *probs_off, *shared_off, *sgate_off],
            vec![*out_off],
        ),
        Step::Qwen4HcCombineRmsNorm {
            res_off,
            y_off,
            inject_off,
            gamma_off,
            combine_out_off,
            norm_out_off,
            ..
        } => (
            vec![*res_off, *y_off, *inject_off, *gamma_off],
            vec![*combine_out_off, *norm_out_off],
        ),
        Step::Qwen4HcCombineRmsNormMixQ8Gguf {
            res_off,
            y_off,
            inject_off,
            gamma_off,
            combine_out_off,
            norm_out_off,
            n1,
            w0_byte_off,
            w1_byte_off,
            out0_off,
            out1_off,
            ..
        } => {
            let slot = |b: u64| (b / 4).min(u32::MAX as u64) as u32;
            let mut reads = vec![
                *res_off,
                *y_off,
                *inject_off,
                *gamma_off,
                slot(*w0_byte_off),
            ];
            let mut writes = vec![*combine_out_off, *norm_out_off, *out0_off];
            if *n1 > 0 {
                reads.push(slot(*w1_byte_off));
                writes.push(*out1_off);
            }
            (reads, writes)
        }
        Step::Qwen4MoeRouter {
            logits_off,
            out_off,
            ..
        } => (vec![*logits_off], vec![*out_off]),
        Step::Qwen4MoeRouterProj {
            a_off,
            b_off,
            logits_off,
            out_off,
            ..
        } => (vec![*a_off, *b_off], vec![*logits_off, *out_off]),
        Step::Qwen4SigmoidMul {
            y_off,
            gate_off,
            out_off,
            ..
        } => (vec![*y_off, *gate_off], vec![*out_off]),
        Step::Qwen4CarriedConv1d {
            x_off,
            state_off,
            w_off,
            shift_off,
            out_off,
            flags,
            ..
        } => {
            let mut r = vec![*x_off, *state_off, *w_off];
            if (*flags & 2) != 0 {
                r.push(*shift_off);
            }
            (r, vec![*out_off])
        }
        Step::Qwen4CarriedConv1dRing {
            x_off,
            conv_ring_off,
            w_off,
            ctrl_off,
            out_off,
            ..
        } => (
            vec![*x_off, *conv_ring_off, *w_off, *ctrl_off],
            vec![*out_off, *conv_ring_off],
        ),
        Step::Qwen4GdnGatedRmsNormMatmulQ8Gguf {
            scan_off,
            z_off,
            gamma_off,
            w_byte_off,
            out_off,
            ..
        } => (
            vec![
                *scan_off,
                *z_off,
                *gamma_off,
                (*w_byte_off / 4).min(u32::MAX as u64) as u32,
            ],
            vec![*out_off],
        ),
        Step::Qwen4CarriedConv1dGdnPrep {
            x_off,
            state_off,
            conv_w_off,
            shift_off,
            conv_out_off,
            alpha_off,
            beta_off,
            ssm_a_off,
            dt_bias_off,
            pad_off,
            prep_out_off,
            has_shift,
            has_pad,
            ..
        } => {
            let mut r = vec![
                *x_off,
                *state_off,
                *conv_w_off,
                *alpha_off,
                *beta_off,
                *ssm_a_off,
                *dt_bias_off,
            ];
            if *has_shift != 0 {
                r.push(*shift_off);
            }
            if *has_pad != 0 {
                r.push(*pad_off);
            }
            (r, vec![*conv_out_off, *prep_out_off])
        }
        Step::Qwen4CarriedConv1dRingGdnPrep {
            x_off,
            conv_ring_off,
            conv_w_off,
            ctrl_off,
            conv_out_off,
            alpha_off,
            beta_off,
            ssm_a_off,
            dt_bias_off,
            pad_off,
            prep_out_off,
            has_pad,
            ..
        } => {
            let mut r = vec![
                *x_off,
                *conv_ring_off,
                *conv_w_off,
                *ctrl_off,
                *alpha_off,
                *beta_off,
                *ssm_a_off,
                *dt_bias_off,
            ];
            if *has_pad != 0 {
                r.push(*pad_off);
            }
            (r, vec![*conv_out_off, *conv_ring_off, *prep_out_off])
        }
        Step::Qwen4QsaAppendAndSelect {
            idx_pooled_byte_off,
            idx_tail_byte_off,
            q_idx_byte_off,
            k_raw_byte_off,
            k_gain_byte_off,
            cos_b_byte_off,
            sin_b_byte_off,
            ctrl_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*idx_pooled_byte_off / 4).min(u32::MAX as u64) as u32,
                (*idx_tail_byte_off / 4).min(u32::MAX as u64) as u32,
                (*q_idx_byte_off / 4).min(u32::MAX as u64) as u32,
                (*k_raw_byte_off / 4).min(u32::MAX as u64) as u32,
                (*k_gain_byte_off / 4).min(u32::MAX as u64) as u32,
                (*cos_b_byte_off / 4).min(u32::MAX as u64) as u32,
                (*sin_b_byte_off / 4).min(u32::MAX as u64) as u32,
                (*ctrl_byte_off / 4).min(u32::MAX as u64) as u32,
            ],
            vec![(*out_byte_off / 4).min(u32::MAX as u64) as u32],
        ),
        Step::Qwen4KvQuantizeQ8 {
            k_cur_byte_off,
            v_cur_byte_off,
            stage_byte_off,
            ..
        } => (
            vec![
                (*k_cur_byte_off / 4).min(u32::MAX as u64) as u32,
                (*v_cur_byte_off / 4).min(u32::MAX as u64) as u32,
            ],
            vec![(*stage_byte_off / 4).min(u32::MAX as u64) as u32],
        ),
        Step::Qwen4KvQ8Attend {
            q_byte_off,
            past_k_byte_off,
            past_v_byte_off,
            k_aux_byte_off,
            v_aux_byte_off,
            stage_byte_off,
            sel_byte_off,
            ctrl_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*q_byte_off / 4).min(u32::MAX as u64) as u32,
                (*past_k_byte_off / 4).min(u32::MAX as u64) as u32,
                (*past_v_byte_off / 4).min(u32::MAX as u64) as u32,
                (*k_aux_byte_off / 4).min(u32::MAX as u64) as u32,
                (*v_aux_byte_off / 4).min(u32::MAX as u64) as u32,
                (*stage_byte_off / 4).min(u32::MAX as u64) as u32,
                (*sel_byte_off / 4).min(u32::MAX as u64) as u32,
                (*ctrl_byte_off / 4).min(u32::MAX as u64) as u32,
            ],
            vec![(*out_byte_off / 4).min(u32::MAX as u64) as u32],
        ),
        Step::Qwen4GdnLazy {
            q_byte_off,
            k_byte_off,
            v_byte_off,
            g_byte_off,
            beta_byte_off,
            state_byte_off,
            ring_byte_off,
            ctrl_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (*q_byte_off / 4) as u32,
                (*k_byte_off / 4) as u32,
                (*v_byte_off / 4) as u32,
                (*g_byte_off / 4) as u32,
                (*beta_byte_off / 4) as u32,
                (*state_byte_off / 4) as u32,
                (*ring_byte_off / 4) as u32,
                (*ctrl_byte_off / 4) as u32,
            ],
            vec![
                (*dst_byte_off / 4) as u32,
                (*state_byte_off / 4) as u32,
                (*ring_byte_off / 4) as u32,
            ],
        ),
        Step::Qwen4GdnLazyFused3 {
            x_off,
            conv_ring_off,
            conv_w_off,
            ctrl_off,
            alpha_off,
            beta_off,
            ssm_a_off,
            dt_bias_off,
            pad_off,
            state_off,
            ring_off,
            dst_off,
            has_pad,
            ..
        } => {
            let mut r = vec![
                *x_off,
                *conv_ring_off,
                *conv_w_off,
                *ctrl_off,
                *alpha_off,
                *beta_off,
                *ssm_a_off,
                *dt_bias_off,
                *state_off,
                *ring_off,
            ];
            if *has_pad != 0 {
                r.push(*pad_off);
            }
            (r, vec![*dst_off, *state_off, *ring_off, *conv_ring_off])
        }
        Step::Qwen4GdnLazyFused35l { .. } => (Vec::new(), Vec::new()),
        Step::Qwen4GdnFused3M1 {
            x_off,
            conv_state_off,
            conv_w_off,
            shift_off,
            conv_out_off,
            alpha_off,
            beta_off,
            ssm_a_off,
            dt_bias_off,
            pad_off,
            state_off,
            dst_off,
            has_shift,
            has_pad,
            ..
        } => {
            let mut r = vec![
                *x_off,
                *conv_state_off,
                *conv_w_off,
                *alpha_off,
                *beta_off,
                *ssm_a_off,
                *dt_bias_off,
                *state_off,
            ];
            if *has_shift != 0 {
                r.push(*shift_off);
            }
            if *has_pad != 0 {
                r.push(*pad_off);
            }
            (r, vec![*dst_off, *state_off, *conv_out_off])
        }
        Step::Qwen4GdnPrep {
            conv_off,
            alpha_off,
            beta_off,
            ssm_a_off,
            dt_bias_off,
            pad_off,
            out_off,
            has_pad,
            ..
        } => {
            let mut r = vec![*conv_off, *alpha_off, *beta_off, *ssm_a_off, *dt_bias_off];
            if *has_pad != 0 {
                r.push(*pad_off);
            }
            (r, vec![*out_off])
        }
        Step::Qwen4GdnGatedRmsNorm {
            scan_off,
            z_off,
            gamma_off,
            out_off,
            ..
        } => (vec![*scan_off, *z_off, *gamma_off], vec![*out_off]),
        Step::Qwen4PerHeadRmsRope {
            x_off,
            gamma_off,
            cos_off,
            sin_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off, *cos_off, *sin_off], vec![*out_off]),
        Step::DflashDynConv {
            x_off,
            delta_off,
            base_off,
            out_off,
            ..
        } => (vec![*x_off, *delta_off, *base_off], vec![*out_off]),
        Step::DflashSwiGluSplit {
            gu_off, out_off, ..
        } => (vec![*gu_off], vec![*out_off]),
        Step::DflashGqaAttnSplitK {
            q_off,
            pk_off,
            pv_off,
            bk_off,
            bv_off,
            mask_off,
            out_off,
            ..
        } => (
            vec![*q_off, *pk_off, *pv_off, *bk_off, *bv_off, *mask_off],
            vec![*out_off],
        ),
        Step::MsDeformAttnHost {
            in_offs, out_off, ..
        } => (in_offs.iter().map(|(o, _)| *o).collect(), vec![*out_off]),
        Step::RocmGpuKernel {
            in_offs, out_off, ..
        } => (in_offs.iter().map(|(o, _)| *o).collect(), vec![*out_off]),
        Step::CollectiveHost {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::UmapKnn {
            pairwise_off,
            out_off,
            ..
        } => (vec![*pairwise_off], vec![*out_off]),
    }
}

// ── fuse_elementwise_chains (port from rlx-cuda) ──────────────────────

fn gguf_multi_fusion_enabled() -> bool {
    !crate::kreg_hook::enabled()
        && !rlx_ir::env::flag("RLX_ROCM_GGUF_HOST")
        && !rlx_ir::env::flag("RLX_ROCM_GGUF_FUSED_DISABLE")
        && crate::gguf_gpu::gguf_fast_gemv_enabled()
}

fn is_static_pack_step(step: &Step) -> bool {
    matches!(
        step,
        Step::Concat { .. } | Step::ConcatMulti { .. } | Step::Narrow { .. }
    )
}

fn interval_reads_writes(
    sched: &[Step],
    replaced: &[Option<Step>],
    consumed: &[bool],
    lo: usize,
    hi: usize,
) -> (
    std::collections::HashSet<u32>,
    std::collections::HashSet<u32>,
) {
    let mut reads = std::collections::HashSet::new();
    let mut writes = std::collections::HashSet::new();
    for k in lo..hi {
        if consumed[k] {
            continue;
        }
        let s = replaced[k].as_ref().unwrap_or(&sched[k]);
        let (kr, kw) = step_offsets(s);
        reads.extend(kr);
        writes.extend(kw);
    }
    (reads, writes)
}

fn step_independent_of_interval(
    step: &Step,
    inter_reads: &std::collections::HashSet<u32>,
    inter_writes: &std::collections::HashSet<u32>,
) -> bool {
    let (reads, writes) = step_offsets(step);
    reads.iter().all(|r| !inter_writes.contains(r))
        && writes
            .iter()
            .all(|w| !inter_writes.contains(w) && !inter_reads.contains(w))
}

fn has_exact_live_reads(
    sched: &[Step],
    replaced: &[Option<Step>],
    consumed: &[bool],
    prod_idx: usize,
    off: u32,
    want: usize,
) -> bool {
    let mut count = 0usize;
    for k in (prod_idx + 1)..sched.len() {
        if consumed[k] {
            continue;
        }
        let s = replaced[k].as_ref().unwrap_or(&sched[k]);
        let (kr, kw) = step_offsets(s);
        count += kr.iter().filter(|&&r| r == off).count();
        if count > want {
            return false;
        }
        if kw.contains(&off) {
            break;
        }
    }
    count == want
}

/// True if `off1` or `off2` is read after `start_idx` (skipping `skip_idx1` /
/// `skip_idx2`) **before** that arena slot is overwritten by a later step
/// reusing the slot.
fn offsets_live_after(
    sched: &[Step],
    replaced: &[Option<Step>],
    consumed: &[bool],
    start_idx: usize,
    skip_idx1: usize,
    skip_idx2: Option<usize>,
    off1: u32,
    off2: u32,
) -> bool {
    let mut dead1 = false;
    let mut dead2 = off2 == off1;
    for st_idx in start_idx..sched.len() {
        if st_idx == skip_idx1 || skip_idx2 == Some(st_idx) || consumed[st_idx] {
            continue;
        }
        let st = replaced[st_idx].as_ref().unwrap_or(&sched[st_idx]);
        let (tr, tw) = step_offsets(st);
        if (!dead1 && tr.contains(&off1)) || (!dead2 && tr.contains(&off2)) {
            return true;
        }
        if tw.contains(&off1) {
            dead1 = true;
        }
        if tw.contains(&off2) {
            dead2 = true;
        }
        if dead1 && dead2 {
            break;
        }
    }
    false
}

fn try_fuse_pair(
    sched: &[Step],
    replaced: &[Option<Step>],
    consumed: &[bool],
    prod_idx: usize,
    prod: &Step,
    cons: &Step,
    mul_op: u32,
    sigmoid_op: u32,
    gguf_fuse: bool,
) -> Option<Step> {
    match (prod, cons) {
        (
            Step::Binary {
                n,
                a_off,
                b_off,
                c_off,
                op: bin_op,
            },
            Step::Unary {
                n: n2,
                in_off,
                out_off,
                op: un_op,
                row_stride,
                ..
            },
        ) if n == n2
            && *row_stride == 0
            && c_off == in_off
            && *un_op <= 16
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *c_off, 1) =>
        {
            Some(Step::FusedBinaryUnary {
                n: *n,
                a_off: *a_off,
                b_off: *b_off,
                out_off: *out_off,
                bin_op: *bin_op,
                un_op: *un_op,
            })
        }
        (
            Step::Unary {
                n,
                in_off: gate_off,
                out_off: sig_out,
                op: un_op,
                row_elems,
                row_stride,
            },
            Step::Binary {
                n: n2,
                a_off,
                b_off,
                c_off: out_off,
                op: bin_op,
            },
        ) if *un_op == sigmoid_op
            && *bin_op == mul_op
            && n == n2
            && (*a_off == *sig_out || *b_off == *sig_out)
            && *a_off != *b_off
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *sig_out, 1) =>
        {
            let y_off = if *a_off == *sig_out { *b_off } else { *a_off };
            Some(Step::Qwen4SigmoidMul {
                y_off,
                gate_off: *gate_off,
                out_off: *out_off,
                n: *n,
                row_elems: *row_elems,
                row_stride: *row_stride,
            })
        }
        (
            Step::Qwen4HcCombine {
                res_off,
                y_off,
                inject_off,
                out_off: combine_out_off,
                s,
                hc,
                d,
                inv_hc,
            },
            Step::Qwen4HcGroupedRmsNorm {
                x_off,
                gamma_off,
                out_off: norm_out_off,
                outer,
                hc: norm_hc,
                d: norm_d,
                eps,
            },
        ) if combine_out_off == x_off
            && *outer == s * hc
            && hc == norm_hc
            && d == norm_d
            && combine_out_off != norm_out_off
            && combine_out_off != gamma_off
            && y_off != norm_out_off
            && inject_off != norm_out_off =>
        {
            Some(Step::Qwen4HcCombineRmsNorm {
                res_off: *res_off,
                y_off: *y_off,
                inject_off: *inject_off,
                gamma_off: *gamma_off,
                combine_out_off: *combine_out_off,
                norm_out_off: *norm_out_off,
                s: *s,
                hc: *hc,
                d: *d,
                inv_hc: *inv_hc,
                eps: *eps,
            })
        }
        (
            Step::Matmul {
                m,
                k,
                n,
                a_off_f32,
                b_off_f32,
                c_off_f32,
                batch: 1,
                has_bias: 0,
                act_id: 0xFFFF,
                ..
            },
            Step::Qwen4MoeRouter {
                logits_off,
                out_off,
                rows,
                num_experts,
                in_row_stride,
                top_k,
                routed_scaling,
            },
        ) if rlx_ir::env::var("RLX_ROCM_ROUTER_PROJ").as_deref() != Some("0")
            && *m >= 1
            && *m <= 16
            && *m == *rows
            && *n == *num_experts + 1
            && (*in_row_stride == *n || (*rows == 1 && *in_row_stride == *num_experts))
            && *logits_off == *c_off_f32
            && *num_experts <= 512
            && *top_k <= 64
            && *a_off_f32 != *out_off
            && *b_off_f32 != *out_off
            && *logits_off != *out_off
            && byte_ranges_disjoint(
                (*a_off_f32 as u64) * 4,
                (*m as u64) * (*k as u64) * 4,
                (*out_off as u64) * 4,
                (*rows as u64) * (*top_k as u64) * 8,
            )
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *logits_off, 1) =>
        {
            Some(Step::Qwen4MoeRouterProj {
                a_off: *a_off_f32,
                b_off: *b_off_f32,
                logits_off: *logits_off,
                out_off: *out_off,
                rows: *rows,
                k: *k,
                num_experts: *num_experts,
                in_row_stride: *n,
                top_k: *top_k,
                routed_scaling: *routed_scaling,
            })
        }
        (
            Step::Softmax {
                outer: rows,
                inner: num_experts,
                stride: 1,
                in_row_stride,
                in_off: logits_off,
                out_off: sm_out_off,
            },
            Step::Llada2GroupLimitedGate {
                sig_off,
                route_off,
                out_off: gate_out_off,
                n_elems,
                attrs,
            },
        ) if sm_out_off == sig_off
            && sm_out_off == route_off
            && *n_elems == rows * num_experts
            && *logits_off != *gate_out_off
            && crate::host_ops::llada2_gate_gpu_supported(attrs)
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *sm_out_off, 2) =>
        {
            let n_group = u32::from_le_bytes(attrs[0..4].try_into().unwrap());
            let topk_group = u32::from_le_bytes(attrs[4..8].try_into().unwrap());
            let top_k = u32::from_le_bytes(attrs[8..12].try_into().unwrap());
            let routed_scaling = f32::from_le_bytes(attrs[12..16].try_into().unwrap());
            let attr_experts = u32::from_le_bytes(attrs[16..20].try_into().unwrap());
            if n_group == 1
                && topk_group == 1
                && attr_experts == *num_experts
                && *num_experts <= 512
                && top_k <= 64
            {
                let eff_stride = if *in_row_stride == 0 {
                    *num_experts
                } else {
                    *in_row_stride
                };
                Some(Step::Qwen4MoeRouter {
                    logits_off: *logits_off,
                    out_off: *gate_out_off,
                    rows: *rows,
                    num_experts: *num_experts,
                    in_row_stride: eff_stride,
                    top_k,
                    routed_scaling,
                })
            } else {
                None
            }
        }
        (
            Step::DequantGroupedMatmulGguf {
                m,
                k,
                n,
                num_experts,
                scheme_id,
                dtype_in,
                dtype_out,
                x_byte_off,
                w_byte_off,
                idx_byte_off,
                out_byte_off,
                x_row_div: 1,
                idx_width,
                idx_row_stride,
                ..
            },
            Step::Qwen4MoeCombine {
                down_off,
                probs_off,
                shared_off,
                sgate_off,
                out_off,
                s: 1,
                top_k,
                d,
                ..
            },
        ) if gguf_fuse
            && !crate::gguf_gpu::gguf_routed_env_disabled()
            && *dtype_in == crate::kreg_hook::KREG_DT_F32
            && *dtype_out == crate::kreg_hook::KREG_DT_F32
            && *k <= 2048
            && ((*scheme_id == 0 && *k == 512)
                || (crate::gguf_gpu::rocm_sota_decode_enabled()
                    && crate::gguf_gpu::rocm_sota_decode_scheme_ok(
                        *scheme_id,
                        *k as usize,
                        *w_byte_off as usize,
                    )))
            && *n == *d
            && *n >= 16
            && *top_k > 0
            && *top_k <= 8
            && *m == *top_k
            && (*x_byte_off).is_multiple_of(4)
            && (*w_byte_off).is_multiple_of(4)
            && (*idx_byte_off).is_multiple_of(4)
            && (*out_byte_off).is_multiple_of(4)
            && *out_byte_off / 4 == *down_off as u64
            && *out_off != *down_off
            && *out_off != *shared_off
            && *out_off != *probs_off
            && *out_off != *sgate_off
            && (*x_byte_off / 4) != *out_off as u64
            && (*idx_byte_off / 4) != *out_off as u64
            && byte_ranges_disjoint(
                *x_byte_off,
                (*m as u64) * (*k as u64) * 4,
                (*out_off as u64) * 4,
                (*d as u64) * 4,
            )
            && byte_ranges_disjoint(
                (*shared_off as u64) * 4,
                (*d as u64) * 4,
                (*out_off as u64) * 4,
                (*d as u64) * 4,
            )
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *down_off, 1) =>
        {
            Some(Step::DequantGroupedMoeCombineGguf {
                k: *k,
                n: *n,
                num_experts: *num_experts,
                top_k: *top_k,
                scheme_id: *scheme_id,
                x_byte_off: *x_byte_off,
                w_byte_off: *w_byte_off,
                idx_byte_off: *idx_byte_off,
                idx_width: *idx_width,
                idx_row_stride: *idx_row_stride,
                probs_off: *probs_off,
                shared_off: *shared_off,
                sgate_off: *sgate_off,
                out_off: *out_off,
            })
        }
        (
            Step::DequantMatmulGguf {
                m,
                k,
                n,
                scheme_id,
                dtype_in,
                dtype_out,
                x_byte_off,
                w_byte_off,
                out_byte_off,
            },
            Step::Qwen4HcLoSilu {
                lo_off,
                out_off: silu_out_off,
                n: silu_n,
                inv_hc,
            },
        ) if gguf_fuse
            && *m >= 1
            && *m <= 16
            && *scheme_id == 20
            && (*k as usize).is_multiple_of(2048)
            && *n <= 512
            && *dtype_in == crate::kreg_hook::KREG_DT_F32
            && *dtype_out == crate::kreg_hook::KREG_DT_F32
            && x_byte_off.is_multiple_of(4)
            && w_byte_off.is_multiple_of(4)
            && out_byte_off.is_multiple_of(4)
            && *silu_n == *m * *n
            && *out_byte_off == (*lo_off as u64) * 4
            && byte_ranges_disjoint(
                *x_byte_off,
                (*m as u64) * (*k as u64) * 4,
                (*silu_out_off as u64) * 4,
                (*m as u64) * (*n as u64) * 4,
            )
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *lo_off, 1) =>
        {
            Some(Step::DequantMatmulGgufMulti {
                m: *m,
                k: *k,
                scheme_id: *scheme_id,
                mode: 0,
                n_projs: 1,
                ns: [*n, 0, 0],
                x_byte_off: *x_byte_off,
                w_byte_offs: [*w_byte_off, 0, 0],
                out_byte_offs: [(*silu_out_off as u64) * 4, 0, 0],
                silu_scale0_bits: inv_hc.to_bits(),
            })
        }
        (
            Step::DequantMatmulGguf {
                m,
                k,
                n,
                scheme_id,
                dtype_in,
                dtype_out,
                x_byte_off,
                w_byte_off,
                out_byte_off,
            },
            Step::Qwen4HcMixCollapse {
                xn_off,
                gate_off,
                out_off,
                s,
                hc,
                d,
            },
        ) if gguf_fuse
            && *m >= 1
            && *m <= 16
            && *k == 256
            && (*scheme_id == 2 || *scheme_id == 20)
            && *s == *m
            && *hc == 4
            && *n == *hc * *d
            && *dtype_in == crate::kreg_hook::KREG_DT_F32
            && *dtype_out == crate::kreg_hook::KREG_DT_F32
            && x_byte_off.is_multiple_of(4)
            && w_byte_off.is_multiple_of(4)
            && out_byte_off.is_multiple_of(4)
            && *out_byte_off == (*gate_off as u64) * 4
            && byte_ranges_disjoint(
                *x_byte_off,
                (*m as u64) * (*k as u64) * 4,
                (*out_off as u64) * 4,
                (*m as u64) * (*d as u64) * 4,
            )
            && byte_ranges_disjoint(
                (*xn_off as u64) * 4,
                (*m as u64) * (*hc as u64) * (*d as u64) * 4,
                (*out_off as u64) * 4,
                (*m as u64) * (*d as u64) * 4,
            )
            && has_exact_live_reads(sched, replaced, consumed, prod_idx, *gate_off, 1) =>
        {
            Some(Step::DequantMatmulGgufHcCollapse {
                m: *m,
                k: *k,
                d: *d,
                hc: *hc,
                scheme_id: *scheme_id,
                x_byte_off: *x_byte_off,
                w_byte_off: *w_byte_off,
                xn_off: *xn_off,
                out_off: *out_off,
            })
        }
        _ => None,
    }
}

fn compact_schedule(
    sched: Vec<Step>,
    mut replaced: Vec<Option<Step>>,
    consumed: Vec<bool>,
) -> Vec<Step> {
    let mut out = Vec::with_capacity(sched.len());
    for (idx, step) in sched.into_iter().enumerate() {
        if consumed[idx] {
            continue;
        }
        out.push(replaced[idx].take().unwrap_or(step));
    }
    out
}

fn fuse_pairs_pass(sched: Vec<Step>, gguf_fuse: bool) -> Vec<Step> {
    let mul_op = rlx_ir::op::BinaryOp::Mul.opcode();
    let sigmoid_op = rlx_ir::op::Activation::Sigmoid.opcode_relu_first();
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let prod = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        let can_produce = matches!(
            &prod,
            Step::Binary { .. }
                | Step::Unary { .. }
                | Step::Qwen4HcCombine { .. }
                | Step::Softmax { .. }
                | Step::Matmul {
                    batch: 1,
                    has_bias: 0,
                    act_id: 0xFFFF,
                    ..
                }
                | Step::DequantMatmulGguf { .. }
                | Step::DequantGroupedMatmulGguf { .. }
        );
        if !can_produce {
            continue;
        }
        let (_, prod_writes) = step_offsets(&prod);
        let limit = (i + 128).min(sched.len());
        let mut inter_reads = std::collections::HashSet::new();
        let mut inter_writes = std::collections::HashSet::new();
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            let cons = replaced[j].as_ref().unwrap_or(&sched[j]);
            if replaced[j].is_none()
                && let Some(fused) = try_fuse_pair(
                    &sched, &replaced, &consumed, i, &prod, cons, mul_op, sigmoid_op, gguf_fuse,
                )
            {
                let elem_pair = matches!(
                    &fused,
                    Step::FusedBinaryUnary { .. } | Step::Qwen4SigmoidMul { .. }
                );
                let move_up = !is_static_pack_step(cons)
                    && step_independent_of_interval(cons, &inter_reads, &inter_writes);
                let move_down = (!elem_pair || j == i + 1)
                    && !is_static_pack_step(&prod)
                    && step_independent_of_interval(&prod, &inter_reads, &inter_writes);
                if move_up {
                    consumed[j] = true;
                    replaced[i] = Some(fused);
                    break;
                } else if move_down {
                    consumed[i] = true;
                    replaced[j] = Some(fused);
                    break;
                }
            }
            let (k_reads, k_writes) = step_offsets(cons);
            if prod_writes.iter().any(|w| k_writes.contains(w)) {
                break;
            }
            inter_reads.extend(k_reads);
            inter_writes.extend(k_writes);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn byte_ranges_disjoint(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    a_off.saturating_add(a_len) <= b_off || b_off.saturating_add(b_len) <= a_off
}

fn fuse_swiglu3_pass(sched: Vec<Step>) -> Vec<Step> {
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for s_idx in 0..sched.len() {
        if consumed[s_idx] {
            continue;
        }
        let Step::Qwen4SwiGlu2 {
            gate_off,
            up_off,
            out_off,
            n: sw_n,
        } = &sched[s_idx]
        else {
            continue;
        };
        let gate_byte = (*gate_off as u64) * 4;
        let up_byte = (*up_off as u64) * 4;
        let out_byte = (*out_off as u64) * 4;
        let lo = s_idx.saturating_sub(64);
        let mut g_idx_opt: Option<usize> = None;
        let mut u_idx_opt: Option<usize> = None;
        for p in (lo..s_idx).rev() {
            if consumed[p] || replaced[p].is_some() {
                continue;
            }
            match &sched[p] {
                Step::DequantMatmulGguf { out_byte_off, .. }
                | Step::DequantGroupedMatmulGguf { out_byte_off, .. } => {
                    if *out_byte_off == gate_byte && g_idx_opt.is_none() {
                        g_idx_opt = Some(p);
                    } else if *out_byte_off == up_byte && u_idx_opt.is_none() {
                        u_idx_opt = Some(p);
                    }
                }
                _ => {}
            }
            if g_idx_opt.is_some() && u_idx_opt.is_some() {
                break;
            }
        }
        let (Some(g_idx), Some(u_idx)) = (g_idx_opt, u_idx_opt) else {
            continue;
        };
        if g_idx == u_idx
            || !has_exact_live_reads(&sched, &replaced, &consumed, g_idx, *gate_off, 1)
            || !has_exact_live_reads(&sched, &replaced, &consumed, u_idx, *up_off, 1)
        {
            continue;
        }
        let fused = match (&sched[g_idx], &sched[u_idx]) {
            (
                Step::DequantMatmulGguf {
                    m,
                    k,
                    n,
                    scheme_id,
                    dtype_in,
                    dtype_out,
                    x_byte_off,
                    w_byte_off: wg,
                    ..
                },
                Step::DequantMatmulGguf {
                    m: m2,
                    k: k2,
                    n: n2,
                    scheme_id: s2,
                    dtype_in: di2,
                    dtype_out: do2,
                    x_byte_off: x2,
                    w_byte_off: wu,
                    ..
                },
            ) if m == m2
                && k == k2
                && n == n2
                && scheme_id == s2
                && dtype_in == di2
                && dtype_out == do2
                && x_byte_off == x2
                && *sw_n == *m * *n
                && *dtype_in == crate::kreg_hook::KREG_DT_F32
                && *dtype_out == crate::kreg_hook::KREG_DT_F32
                && x_byte_off.is_multiple_of(4)
                && wg.is_multiple_of(4)
                && wu.is_multiple_of(4)
                && ((*m >= 1
                    && *m <= 16
                    && *scheme_id == 20
                    && (*k as usize).is_multiple_of(2048)
                    && *n <= 512)
                    || (rlx_ir::env::var("RLX_ROCM_DENSE_SWIGLU_WMMA").as_deref() != Some("0")
                        && crate::gguf_gpu::supports_gguf_dense_wmma(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                        )
                        && !crate::gguf_gpu::supports_gguf_dense_f16_blas(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                        )))
                && byte_ranges_disjoint(
                    *x_byte_off,
                    (*m as u64) * (*k as u64) * 4,
                    out_byte,
                    (*m as u64) * (*n as u64) * 4,
                ) =>
            {
                Some(Step::DequantMatmulGgufMulti {
                    m: *m,
                    k: *k,
                    scheme_id: *scheme_id,
                    mode: 1,
                    n_projs: 2,
                    ns: [*n, *n, 0],
                    x_byte_off: *x_byte_off,
                    w_byte_offs: [*wg, *wu, 0],
                    out_byte_offs: [out_byte, 0, 0],
                    silu_scale0_bits: 0,
                })
            }
            (
                Step::DequantGroupedMatmulGguf {
                    m,
                    k,
                    n,
                    num_experts,
                    scheme_id,
                    n_used,
                    dtype_in,
                    dtype_out,
                    x_byte_off,
                    w_byte_off: wg,
                    idx_byte_off,
                    x_row_div,
                    idx_width,
                    idx_row_stride,
                    ..
                },
                Step::DequantGroupedMatmulGguf {
                    m: m2,
                    k: k2,
                    n: n2,
                    num_experts: ne2,
                    scheme_id: s2,
                    n_used: nu2,
                    dtype_in: di2,
                    dtype_out: do2,
                    x_byte_off: x2,
                    w_byte_off: wu,
                    idx_byte_off: idx2,
                    x_row_div: xr2,
                    idx_width: iw2,
                    idx_row_stride: is2,
                    ..
                },
            ) if m == m2
                && k == k2
                && n == n2
                && num_experts == ne2
                && scheme_id == s2
                && n_used == nu2
                && dtype_in == di2
                && dtype_out == do2
                && x_byte_off == x2
                && idx_byte_off == idx2
                && x_row_div == xr2
                && idx_width == iw2
                && idx_row_stride == is2
                && *m >= 1
                && *n_used == 1
                && *sw_n == *m * *n
                && *dtype_in == crate::kreg_hook::KREG_DT_F32
                && *dtype_out == crate::kreg_hook::KREG_DT_F32
                && x_byte_off.is_multiple_of(4)
                && idx_byte_off.is_multiple_of(4)
                && wg.is_multiple_of(4)
                && wu.is_multiple_of(4)
                && ((rlx_ir::env::var("RLX_ROCM_GROUPED_SWIGLU_WMMA").as_deref() != Some("0")
                    && crate::gguf_gpu::supports_gguf_grouped_wmma(
                        *scheme_id,
                        *m as usize,
                        *k as usize,
                        *num_experts as usize,
                    ))
                    || (!crate::gguf_gpu::gguf_routed_env_disabled()
                    && ((*scheme_id == 7
                        && *m <= 256
                        && *k <= 2048
                        && (*k as usize).is_multiple_of(256))
                        || (*m <= 63
                            && *k <= 4096
                            && crate::gguf_gpu::rocm_sota_decode_enabled()
                            && crate::gguf_gpu::rocm_sota_decode_scheme_ok(
                                *scheme_id,
                                *k as usize,
                                *wg as usize,
                            )))))
                && {
                    let x_rows = (*m as u64).div_ceil((*x_row_div as u64).max(1));
                    let idx_rows = (*m as u64).div_ceil((*idx_width as u64).max(1));
                    let out_bytes = (*m as u64) * (*n as u64) * 4;
                    byte_ranges_disjoint(*x_byte_off, x_rows * (*k as u64) * 4, out_byte, out_bytes)
                        && byte_ranges_disjoint(
                            *idx_byte_off,
                            idx_rows * (*idx_row_stride as u64) * 4,
                            out_byte,
                            out_bytes,
                        )
                } =>
            {
                Some(Step::DequantGroupedSwiGluGguf {
                    m: *m,
                    k: *k,
                    n: *n,
                    num_experts: *num_experts,
                    scheme_id: *scheme_id,
                    x_byte_off: *x_byte_off,
                    w_gate_byte_off: *wg,
                    w_up_byte_off: *wu,
                    idx_byte_off: *idx_byte_off,
                    out_byte_off: out_byte,
                    x_row_div: *x_row_div,
                    idx_width: *idx_width,
                    idx_row_stride: *idx_row_stride,
                    pad_off: 0,
                })
            }
            _ => None,
        };
        let Some(fused_step) = fused else {
            continue;
        };
        let (ir_g, iw_g) = interval_reads_writes(&sched, &replaced, &consumed, g_idx + 1, s_idx);
        let (ir_u, iw_u) = interval_reads_writes(&sched, &replaced, &consumed, u_idx + 1, s_idx);
        if step_independent_of_interval(&sched[g_idx], &ir_g, &iw_g)
            && step_independent_of_interval(&sched[u_idx], &ir_u, &iw_u)
        {
            consumed[g_idx] = true;
            consumed[u_idx] = true;
            replaced[s_idx] = Some(fused_step);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

#[derive(Clone)]
struct GgufMultiDesc {
    m: u32,
    k: u32,
    scheme_id: u32,
    n_projs: u32,
    ns: [u32; 3],
    x_byte_off: u64,
    w_byte_offs: [u64; 3],
    out_byte_offs: [u64; 3],
    silu_scale0_bits: u32,
}

fn as_gguf_multi_desc(step: &Step) -> Option<GgufMultiDesc> {
    match step {
        Step::DequantMatmulGguf {
            m,
            k,
            n,
            scheme_id,
            dtype_in,
            dtype_out,
            x_byte_off,
            w_byte_off,
            out_byte_off,
        } if *m >= 1
            && *m <= 16
            && *dtype_in == crate::kreg_hook::KREG_DT_F32
            && *dtype_out == crate::kreg_hook::KREG_DT_F32
            && x_byte_off.is_multiple_of(4)
            && w_byte_off.is_multiple_of(4)
            && out_byte_off.is_multiple_of(4)
            && ((*scheme_id == 20 && (*k as usize).is_multiple_of(2048))
                || (*scheme_id == 1 && (*k as usize).is_multiple_of(256))
                || (*m == 1
                    && crate::gguf_gpu::rocm_sota_decode_enabled()
                    && crate::gguf_gpu::rocm_sota_decode_scheme_ok(
                        *scheme_id,
                        *k as usize,
                        *w_byte_off as usize,
                    ))) =>
        {
            Some(GgufMultiDesc {
                m: *m,
                k: *k,
                scheme_id: *scheme_id,
                n_projs: 1,
                ns: [*n, 0, 0],
                x_byte_off: *x_byte_off,
                w_byte_offs: [*w_byte_off, 0, 0],
                out_byte_offs: [*out_byte_off, 0, 0],
                silu_scale0_bits: 0,
            })
        }
        Step::DequantMatmulGgufMulti {
            m,
            k,
            scheme_id,
            mode: 0,
            n_projs,
            ns,
            x_byte_off,
            w_byte_offs,
            out_byte_offs,
            silu_scale0_bits,
        } if *n_projs < 3 => Some(GgufMultiDesc {
            m: *m,
            k: *k,
            scheme_id: *scheme_id,
            n_projs: *n_projs,
            ns: *ns,
            x_byte_off: *x_byte_off,
            w_byte_offs: *w_byte_offs,
            out_byte_offs: *out_byte_offs,
            silu_scale0_bits: *silu_scale0_bits,
        }),
        _ => None,
    }
}

fn fuse_gguf_multi_pass(sched: Vec<Step>) -> Vec<Step> {
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let step_i = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        let Some(a) = as_gguf_multi_desc(&step_i) else {
            continue;
        };
        let (_, prod_writes) = step_offsets(&step_i);
        let limit = (i + 64).min(sched.len());
        let mut inter_reads = std::collections::HashSet::new();
        let mut inter_writes = std::collections::HashSet::new();
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
            if let Some(b) = as_gguf_multi_desc(step_j)
                && a.m == b.m
                && a.k == b.k
                && a.scheme_id == b.scheme_id
                && a.x_byte_off == b.x_byte_off
                && a.n_projs + b.n_projs <= 3
                && b.silu_scale0_bits == 0
            {
                let total_n = a.ns[0] + a.ns[1] + a.ns[2] + b.ns[0] + b.ns[1] + b.ns[2];
                let scale_ok = a.silu_scale0_bits == 0 || (a.scheme_id == 20 && total_n <= 512);
                if scale_ok {
                    let mut ns = a.ns;
                    let mut ws = a.w_byte_offs;
                    let mut os = a.out_byte_offs;
                    let mut np = a.n_projs as usize;
                    for p in 0..(b.n_projs as usize) {
                        ns[np] = b.ns[p];
                        ws[np] = b.w_byte_offs[p];
                        os[np] = b.out_byte_offs[p];
                        np += 1;
                    }
                    let merged = Step::DequantMatmulGgufMulti {
                        m: a.m,
                        k: a.k,
                        scheme_id: a.scheme_id,
                        mode: 0,
                        n_projs: np as u32,
                        ns,
                        x_byte_off: a.x_byte_off,
                        w_byte_offs: ws,
                        out_byte_offs: os,
                        silu_scale0_bits: a.silu_scale0_bits,
                    };
                    if step_independent_of_interval(step_j, &inter_reads, &inter_writes) {
                        consumed[j] = true;
                        replaced[i] = Some(merged);
                        break;
                    } else if step_independent_of_interval(&step_i, &inter_reads, &inter_writes) {
                        consumed[i] = true;
                        replaced[j] = Some(merged);
                        break;
                    }
                }
            }
            let (k_reads, k_writes) = step_offsets(step_j);
            if prod_writes.iter().any(|w| k_writes.contains(w)) {
                break;
            }
            inter_reads.extend(k_reads);
            inter_writes.extend(k_writes);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

pub(crate) fn fuse_elementwise_chains(schedule: Vec<Step>) -> Vec<Step> {
    let gguf_fuse = gguf_multi_fusion_enabled();
    let mut sched = fuse_pairs_pass(schedule, gguf_fuse);
    sched = fuse_pairs_pass(sched, gguf_fuse);
    if gguf_fuse {
        sched = fuse_swiglu3_pass(sched);
        sched = fuse_gguf_multi_pass(sched);
        sched = fuse_gguf_multi_pass(sched);
        sched = fuse_hc_combine_mix_pass(sched);
        sched = fuse_qwen4_gdn_conv_prep_pass(sched);
        sched = fuse_qwen4_gdn_fused3_pass(sched);
        sched = fuse_qwen4_gdn_gated_norm_q8_pass(sched);
        sched = fuse_qwen4_moe_ride_pass(sched);
        sched = populate_moe_pad_skip_pass(sched);
        sched = fuse_lmhead_4bit_argmax_pass(sched);
    }
    sched
}

fn fuse_qwen4_gdn_fused3_pass(sched: Vec<Step>) -> Vec<Step> {
    if !crate::gguf_gpu::gdn_fused3_enabled() {
        return sched;
    }
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for g_idx in 0..sched.len() {
        if consumed[g_idx] {
            continue;
        }
        let step_g = replaced[g_idx].as_ref().unwrap_or(&sched[g_idx]).clone();
        match &step_g {
            Step::Qwen4GdnLazy {
                q_byte_off,
                k_byte_off,
                v_byte_off,
                g_byte_off,
                beta_byte_off,
                state_byte_off,
                ring_byte_off,
                ctrl_byte_off,
                dst_byte_off,
                batch: 1,
                seq,
                heads,
                state_size: 128,
                gate_per_channel: 0,
                v_row_stride,
                ring_slots,
            } => {
                let s = *seq;
                if !(1..=16).contains(&s) || *ring_slots == 0 {
                    continue;
                }
                let lo = g_idx.saturating_sub(128);
                let mut found: Option<(usize, Step)> = None;
                for p_idx in (lo..g_idx).rev() {
                    if consumed[p_idx] {
                        continue;
                    }
                    let step_p = replaced[p_idx].as_ref().unwrap_or(&sched[p_idx]);
                    if let Step::Qwen4CarriedConv1dRingGdnPrep {
                        x_off,
                        conv_ring_off,
                        conv_w_off,
                        ctrl_off,
                        conv_out_off,
                        alpha_off,
                        beta_off,
                        ssm_a_off,
                        dt_bias_off,
                        pad_off,
                        prep_out_off,
                        s: ps,
                        nk,
                        nv,
                        state: 128,
                        conv_dim,
                        conv_k: 4,
                        ring_slots: conv_ring_slots,
                        has_pad,
                        eps,
                    } = step_p
                        && *ps == s
                        && *nv == *heads
                        && *nk > 0
                        && (*nv).is_multiple_of(*nk)
                        && *conv_dim == 2 * *nk * 128 + *nv * 128
                        && *v_row_stride == *conv_dim
                        && *conv_ring_slots >= s + 4
                        && (*ctrl_byte_off / 4) == *ctrl_off as u64
                        && (*q_byte_off / 4) == *prep_out_off as u64
                        && (*k_byte_off / 4) == *prep_out_off as u64 + (s * *nv * 128) as u64
                        && (*g_byte_off / 4) == *prep_out_off as u64 + (2 * s * *nv * 128) as u64
                        && (*beta_byte_off / 4)
                            == *prep_out_off as u64
                                + (2 * s * *nv * 128 + (s * *nv).div_ceil(64) * 64) as u64
                        && (*v_byte_off / 4) == *conv_out_off as u64 + (2 * *nk * 128) as u64
                    {
                        let (ir, iw) =
                            interval_reads_writes(&sched, &replaced, &consumed, p_idx + 1, g_idx);
                        let indep = step_independent_of_interval(step_p, &ir, &iw);
                        let live_after = offsets_live_after(
                            &sched,
                            &replaced,
                            &consumed,
                            p_idx + 1,
                            g_idx,
                            None,
                            *prep_out_off,
                            *conv_out_off,
                        );
                        let dst_u = (*dst_byte_off / 4) as u32;
                        let dst_elems = (s * *nv * 128) as u64 * 4;
                        let x_bytes = (s * *conv_dim) as u64 * 4;
                        let disjoint = byte_ranges_disjoint(
                            (*x_off as u64) * 4,
                            x_bytes,
                            *dst_byte_off,
                            dst_elems,
                        ) && *conv_ring_off != dst_u
                            && *conv_w_off != dst_u
                            && *ctrl_off != dst_u
                            && *alpha_off != dst_u
                            && *beta_off != dst_u
                            && *ssm_a_off != dst_u
                            && *dt_bias_off != dst_u
                            && (*has_pad == 0 || *pad_off != dst_u);
                        if indep && !live_after && disjoint {
                            found = Some((
                                p_idx,
                                Step::Qwen4GdnLazyFused3 {
                                    x_off: *x_off,
                                    conv_ring_off: *conv_ring_off,
                                    conv_w_off: *conv_w_off,
                                    ctrl_off: *ctrl_off,
                                    alpha_off: *alpha_off,
                                    beta_off: *beta_off,
                                    ssm_a_off: *ssm_a_off,
                                    dt_bias_off: *dt_bias_off,
                                    pad_off: *pad_off,
                                    state_off: (*state_byte_off / 4) as u32,
                                    ring_off: (*ring_byte_off / 4) as u32,
                                    dst_off: dst_u,
                                    s,
                                    nk: *nk,
                                    nv: *nv,
                                    conv_ring_slots: *conv_ring_slots,
                                    ring_slots: *ring_slots,
                                    has_pad: *has_pad,
                                    eps: *eps,
                                },
                            ));
                            break;
                        }
                    }
                }
                if let Some((p_idx, fused)) = found {
                    consumed[p_idx] = true;
                    replaced[g_idx] = Some(fused);
                }
            }
            Step::GatedDeltaNet {
                q_byte_off,
                k_byte_off,
                v_byte_off,
                g_byte_off,
                beta_byte_off,
                state_byte_off,
                dst_byte_off,
                batch: 1,
                seq: 1,
                heads,
                state_size: 128,
                use_carry: true,
                gate_per_channel: false,
                save_checkpoints: false,
                v_row_stride,
            } => {
                let lo = g_idx.saturating_sub(128);
                let mut found: Option<(Option<usize>, usize, Step)> = None;
                for p_idx in (lo..g_idx).rev() {
                    if consumed[p_idx] {
                        continue;
                    }
                    let step_p = replaced[p_idx].as_ref().unwrap_or(&sched[p_idx]);
                    if let Step::Qwen4CarriedConv1dGdnPrep {
                        x_off,
                        state_off: conv_state_off,
                        conv_w_off,
                        shift_off,
                        conv_out_off,
                        alpha_off,
                        beta_off,
                        ssm_a_off,
                        dt_bias_off,
                        pad_off,
                        prep_out_off,
                        nk,
                        nv,
                        state: 128,
                        conv_dim,
                        conv_k: 4,
                        has_shift,
                        has_pad,
                        eps,
                    } = step_p
                        && *nv == *heads
                        && *nk > 0
                        && (*nv).is_multiple_of(*nk)
                        && *conv_dim == 2 * *nk * 128 + *nv * 128
                        && (*v_row_stride == 0 || *v_row_stride == *conv_dim)
                        && (*q_byte_off / 4) == *prep_out_off as u64
                        && (*k_byte_off / 4) == *prep_out_off as u64 + (*nv * 128) as u64
                        && (*g_byte_off / 4) == *prep_out_off as u64 + (2 * *nv * 128) as u64
                        && (*beta_byte_off / 4)
                            == *prep_out_off as u64
                                + (2 * *nv * 128 + (*nv).div_ceil(64) * 64) as u64
                        && (*v_byte_off / 4) == *conv_out_off as u64 + (2 * *nk * 128) as u64
                    {
                        let (ir, iw) =
                            interval_reads_writes(&sched, &replaced, &consumed, p_idx + 1, g_idx);
                        let indep = step_independent_of_interval(step_p, &ir, &iw);
                        let live_after = offsets_live_after(
                            &sched,
                            &replaced,
                            &consumed,
                            p_idx + 1,
                            g_idx,
                            None,
                            *prep_out_off,
                            *conv_out_off,
                        );
                        let dst_u = (*dst_byte_off / 4) as u32;
                        let dst_bytes = (*nv * 128) as u64 * 4;
                        let disjoint = byte_ranges_disjoint(
                            (*x_off as u64) * 4,
                            (*conv_dim as u64) * 4,
                            *dst_byte_off,
                            dst_bytes,
                        ) && *conv_state_off != dst_u
                            && *conv_w_off != dst_u
                            && *alpha_off != dst_u
                            && *beta_off != dst_u
                            && *ssm_a_off != dst_u
                            && *dt_bias_off != dst_u
                            && (*has_shift == 0 || *shift_off != dst_u)
                            && (*has_pad == 0 || *pad_off != dst_u);
                        if indep && !live_after && disjoint {
                            found = Some((
                                None,
                                p_idx,
                                Step::Qwen4GdnFused3M1 {
                                    x_off: *x_off,
                                    conv_state_off: *conv_state_off,
                                    conv_w_off: *conv_w_off,
                                    shift_off: *shift_off,
                                    conv_out_off: *conv_out_off,
                                    alpha_off: *alpha_off,
                                    beta_off: *beta_off,
                                    ssm_a_off: *ssm_a_off,
                                    dt_bias_off: *dt_bias_off,
                                    pad_off: *pad_off,
                                    state_off: (*state_byte_off / 4) as u32,
                                    dst_off: dst_u,
                                    nk: *nk,
                                    nv: *nv,
                                    has_shift: *has_shift,
                                    has_pad: *has_pad,
                                    eps: *eps,
                                },
                            ));
                            break;
                        }
                    } else if let Step::Qwen4GdnPrep {
                        conv_off,
                        alpha_off,
                        beta_off,
                        ssm_a_off,
                        dt_bias_off,
                        pad_off,
                        out_off: prep_out_off,
                        s: 1,
                        nk,
                        nv,
                        state: 128,
                        conv_dim,
                        eps,
                        has_pad,
                    } = step_p
                        && *nv == *heads
                        && *nk > 0
                        && (*nv).is_multiple_of(*nk)
                        && *conv_dim == 2 * *nk * 128 + *nv * 128
                        && (*v_row_stride == 0 || *v_row_stride == *conv_dim)
                        && (*q_byte_off / 4) == *prep_out_off as u64
                        && (*k_byte_off / 4) == *prep_out_off as u64 + (*nv * 128) as u64
                        && (*g_byte_off / 4) == *prep_out_off as u64 + (2 * *nv * 128) as u64
                        && (*beta_byte_off / 4)
                            == *prep_out_off as u64
                                + (2 * *nv * 128 + (*nv).div_ceil(64) * 64) as u64
                        && (*v_byte_off / 4) == *conv_off as u64 + (2 * *nk * 128) as u64
                    {
                        let lo_c = p_idx.saturating_sub(128);
                        for c_idx in (lo_c..p_idx).rev() {
                            if consumed[c_idx] {
                                continue;
                            }
                            let step_c = replaced[c_idx].as_ref().unwrap_or(&sched[c_idx]);
                            if let Step::Qwen4CarriedConv1d {
                                x_off,
                                state_off: conv_state_off,
                                w_off: conv_w_off,
                                shift_off,
                                out_off: conv_out_off,
                                seq: 1,
                                channels,
                                k: 4,
                                dilation: 1,
                                flags,
                            } = step_c
                                && *channels == *conv_dim
                                && (*flags == 5 || *flags == 7)
                                && *conv_out_off == *conv_off
                            {
                                let has_shift = u32::from((*flags & 2) != 0);
                                let (ir_p, iw_p) = interval_reads_writes(
                                    &sched,
                                    &replaced,
                                    &consumed,
                                    p_idx + 1,
                                    g_idx,
                                );
                                let mut ir_c = std::collections::HashSet::new();
                                let mut iw_c = std::collections::HashSet::new();
                                for mid in (c_idx + 1)..g_idx {
                                    if mid == p_idx || consumed[mid] {
                                        continue;
                                    }
                                    let st = replaced[mid].as_ref().unwrap_or(&sched[mid]);
                                    let (mr, mw) = step_offsets(st);
                                    ir_c.extend(mr);
                                    iw_c.extend(mw);
                                }
                                let indep_p = step_independent_of_interval(step_p, &ir_p, &iw_p);
                                let indep_c = step_independent_of_interval(step_c, &ir_c, &iw_c);
                                let live_after = offsets_live_after(
                                    &sched,
                                    &replaced,
                                    &consumed,
                                    c_idx + 1,
                                    g_idx,
                                    Some(p_idx),
                                    *prep_out_off,
                                    *conv_out_off,
                                );
                                let dst_u = (*dst_byte_off / 4) as u32;
                                let dst_bytes = (*nv * 128) as u64 * 4;
                                let disjoint = byte_ranges_disjoint(
                                    (*x_off as u64) * 4,
                                    (*conv_dim as u64) * 4,
                                    *dst_byte_off,
                                    dst_bytes,
                                ) && *conv_state_off != dst_u
                                    && *conv_w_off != dst_u
                                    && *alpha_off != dst_u
                                    && *beta_off != dst_u
                                    && *ssm_a_off != dst_u
                                    && *dt_bias_off != dst_u
                                    && (has_shift == 0 || *shift_off != dst_u)
                                    && (*has_pad == 0 || *pad_off != dst_u);
                                if indep_p && indep_c && !live_after && disjoint {
                                    found = Some((
                                        Some(c_idx),
                                        p_idx,
                                        Step::Qwen4GdnFused3M1 {
                                            x_off: *x_off,
                                            conv_state_off: *conv_state_off,
                                            conv_w_off: *conv_w_off,
                                            shift_off: *shift_off,
                                            conv_out_off: *conv_out_off,
                                            alpha_off: *alpha_off,
                                            beta_off: *beta_off,
                                            ssm_a_off: *ssm_a_off,
                                            dt_bias_off: *dt_bias_off,
                                            pad_off: *pad_off,
                                            state_off: (*state_byte_off / 4) as u32,
                                            dst_off: dst_u,
                                            nk: *nk,
                                            nv: *nv,
                                            has_shift,
                                            has_pad: *has_pad,
                                            eps: *eps,
                                        },
                                    ));
                                    break;
                                }
                            }
                        }
                        if found.is_some() {
                            break;
                        }
                    }
                }
                if let Some((c_opt, p_idx, fused)) = found {
                    if let Some(c_idx) = c_opt {
                        consumed[c_idx] = true;
                    }
                    consumed[p_idx] = true;
                    replaced[g_idx] = Some(fused);
                }
            }
            _ => {}
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn fuse_qwen4_moe_ride_pass(sched: Vec<Step>) -> Vec<Step> {
    if !crate::gguf_gpu::ride_mv_enabled() {
        return sched;
    }
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let step_i = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        match &step_i {
            Step::DequantGroupedSwiGluGguf {
                m,
                k,
                n,
                num_experts,
                scheme_id: 7,
                x_byte_off,
                w_gate_byte_off,
                w_up_byte_off,
                idx_byte_off,
                out_byte_off,
                x_row_div,
                idx_width,
                idx_row_stride,
                pad_off,
            } if *x_row_div > 0 && (*m).is_multiple_of(*x_row_div) => {
                let s_sh = *m / *x_row_div;
                if !(1..=16).contains(&s_sh) || (*m > 8 && *m <= 128 && *x_row_div <= 1) {
                    continue;
                }
                let lo = i.saturating_sub(64);
                let hi = (i + 64).min(sched.len());
                let mut found: Option<(usize, Step)> = None;
                for j in lo..hi {
                    if j == i || consumed[j] {
                        continue;
                    }
                    let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
                    if let Step::DequantMatmulGgufMulti {
                        m: sm,
                        k: sk,
                        scheme_id: 20,
                        mode: 1,
                        n_projs: 2,
                        ns,
                        x_byte_off: sx,
                        w_byte_offs,
                        out_byte_offs,
                        silu_scale0_bits: 0,
                    } = step_j
                        && *sm == s_sh
                        && *sk == *k
                        && ns[0] > 0
                        && ns[0] == ns[1]
                        && *sx == *x_byte_off
                        && out_byte_offs[0].is_multiple_of(4)
                        && w_byte_offs[0].is_multiple_of(4)
                        && w_byte_offs[1].is_multiple_of(4)
                    {
                        let sh_out_bytes = (*sm as u64) * (ns[0] as u64) * 4;
                        let r_out_bytes = (*m as u64) * (*n as u64) * 4;
                        let x_bytes = (*sm as u64) * (*k as u64) * 4;
                        let idx_rows = (*m as u64).div_ceil((*idx_width as u64).max(1));
                        let idx_bytes = idx_rows * (*idx_row_stride as u64) * 4;
                        let disjoint = byte_ranges_disjoint(
                            out_byte_offs[0],
                            sh_out_bytes,
                            *out_byte_off,
                            r_out_bytes,
                        ) && byte_ranges_disjoint(
                            out_byte_offs[0],
                            sh_out_bytes,
                            *x_byte_off,
                            x_bytes,
                        ) && byte_ranges_disjoint(
                            out_byte_offs[0],
                            sh_out_bytes,
                            *idx_byte_off,
                            idx_bytes,
                        ) && byte_ranges_disjoint(
                            *out_byte_off,
                            r_out_bytes,
                            *x_byte_off,
                            x_bytes,
                        );
                        if !disjoint {
                            continue;
                        }
                        let (lo_iv, hi_iv) = if j < i { (j + 1, i) } else { (i + 1, j) };
                        let (ir, iw) =
                            interval_reads_writes(&sched, &replaced, &consumed, lo_iv, hi_iv);
                        if step_independent_of_interval(step_j, &ir, &iw) {
                            found = Some((
                                j,
                                Step::DequantGroupedSwiGluRideQ8Gguf {
                                    m: *m,
                                    k: *k,
                                    n: *n,
                                    num_experts: *num_experts,
                                    x_byte_off: *x_byte_off,
                                    w_gate_byte_off: *w_gate_byte_off,
                                    w_up_byte_off: *w_up_byte_off,
                                    idx_byte_off: *idx_byte_off,
                                    out_byte_off: *out_byte_off,
                                    x_row_div: *x_row_div,
                                    idx_width: *idx_width,
                                    idx_row_stride: *idx_row_stride,
                                    pad_off: *pad_off,
                                    sh_n: ns[0],
                                    sh_w_gate_byte_off: w_byte_offs[0],
                                    sh_w_up_byte_off: w_byte_offs[1],
                                    sh_out_byte_off: out_byte_offs[0],
                                },
                            ));
                            break;
                        }
                    }
                }
                if let Some((j, fused)) = found {
                    consumed[j] = true;
                    replaced[i] = Some(fused);
                }
            }
            Step::DequantGroupedMoeCombineGguf {
                k: 512,
                n,
                num_experts,
                top_k,
                scheme_id: 0,
                x_byte_off,
                w_byte_off,
                idx_byte_off,
                idx_width,
                idx_row_stride,
                probs_off,
                shared_off,
                sgate_off,
                out_off,
            } => {
                let lo = i.saturating_sub(64);
                let mut found: Option<(usize, Step)> = None;
                for j in (lo..i).rev() {
                    if consumed[j] {
                        continue;
                    }
                    let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
                    if let Step::DequantMatmulGguf {
                        m: 1,
                        k: 512,
                        n: sn,
                        scheme_id: 20,
                        dtype_in,
                        dtype_out,
                        x_byte_off: sh_x_byte,
                        w_byte_off: sh_w_byte,
                        out_byte_off: sh_out_byte,
                    } = step_j
                        && *sn == *n
                        && *dtype_in == crate::kreg_hook::KREG_DT_F32
                        && *dtype_out == crate::kreg_hook::KREG_DT_F32
                        && sh_x_byte.is_multiple_of(4)
                        && sh_w_byte.is_multiple_of(4)
                        && *sh_out_byte == (*shared_off as u64) * 4
                        && has_exact_live_reads(&sched, &replaced, &consumed, j, *shared_off, 1)
                        && byte_ranges_disjoint(
                            *sh_x_byte,
                            512 * 4,
                            (*out_off as u64) * 4,
                            (*n as u64) * 4,
                        )
                    {
                        let (ir, iw) =
                            interval_reads_writes(&sched, &replaced, &consumed, j + 1, i);
                        if step_independent_of_interval(step_j, &ir, &iw) {
                            found = Some((
                                j,
                                Step::DequantGroupedMoeCombineRideQ8Gguf {
                                    n: *n,
                                    num_experts: *num_experts,
                                    top_k: *top_k,
                                    x_byte_off: *x_byte_off,
                                    w_byte_off: *w_byte_off,
                                    idx_byte_off: *idx_byte_off,
                                    idx_width: *idx_width,
                                    idx_row_stride: *idx_row_stride,
                                    probs_off: *probs_off,
                                    sh_x_off: (*sh_x_byte / 4) as u32,
                                    sh_w_byte_off: *sh_w_byte,
                                    sgate_off: *sgate_off,
                                    out_off: *out_off,
                                },
                            ));
                            break;
                        }
                    }
                }
                if let Some((j, fused)) = found {
                    consumed[j] = true;
                    replaced[i] = Some(fused);
                }
            }
            Step::DequantGroupedMatmulGguf {
                m,
                k: 512,
                n,
                num_experts,
                scheme_id: 0,
                n_used: 1,
                dtype_in,
                dtype_out,
                x_byte_off,
                w_byte_off,
                idx_byte_off,
                out_byte_off,
                x_row_div,
                idx_width,
                idx_row_stride,
            } if *dtype_in == crate::kreg_hook::KREG_DT_F32
                && *dtype_out == crate::kreg_hook::KREG_DT_F32
                && *n >= 16
                && (9..=128).contains(m)
                && *x_row_div > 0
                && (*m).is_multiple_of(*x_row_div)
                && crate::gguf_gpu::gguf_fast_gemv_enabled()
                && !crate::gguf_gpu::gguf_routed_env_disabled()
                && w_byte_off.is_multiple_of(4)
                && x_byte_off.is_multiple_of(4)
                && idx_byte_off.is_multiple_of(4)
                && out_byte_off.is_multiple_of(4) =>
            {
                let expected_s_sh = if *x_row_div > 1 {
                    let s = *m / *x_row_div;
                    if !(1..=16).contains(&s) {
                        continue;
                    }
                    Some(s)
                } else {
                    None
                };
                let lo = i.saturating_sub(64);
                let hi = (i + 64).min(sched.len());
                let mut found: Option<(usize, Step)> = None;
                for j in lo..hi {
                    if j == i || consumed[j] {
                        continue;
                    }
                    let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
                    if let Step::DequantMatmulGguf {
                        m: sm,
                        k: 512,
                        n: sn,
                        scheme_id: 20,
                        dtype_in: sdi,
                        dtype_out: sdo,
                        x_byte_off: sh_x_byte,
                        w_byte_off: sh_w_byte,
                        out_byte_off: sh_out_byte,
                    } = step_j
                        && (1..=16).contains(sm)
                        && (*m).is_multiple_of(*sm)
                        && (*m / *sm) >= 2
                        && expected_s_sh.is_none_or(|s| *sm == s)
                        && *sn >= 16
                        && *sdi == crate::kreg_hook::KREG_DT_F32
                        && *sdo == crate::kreg_hook::KREG_DT_F32
                        && sh_x_byte.is_multiple_of(4)
                        && sh_w_byte.is_multiple_of(4)
                        && sh_out_byte.is_multiple_of(4)
                    {
                        let sh_x_bytes = (*sm as u64) * 512 * 4;
                        let sh_out_bytes = (*sm as u64) * (*sn as u64) * 4;
                        let r_out_bytes = (*m as u64) * (*n as u64) * 4;
                        let r_x_rows = (*m as u64).div_ceil((*x_row_div as u64).max(1));
                        let r_x_bytes = r_x_rows * 512 * 4;
                        let idx_rows = (*m as u64).div_ceil((*idx_width as u64).max(1));
                        let idx_bytes = idx_rows * (*idx_row_stride as u64) * 4;
                        let disjoint = byte_ranges_disjoint(
                            *sh_x_byte,
                            sh_x_bytes,
                            *out_byte_off,
                            r_out_bytes,
                        ) && byte_ranges_disjoint(
                            *sh_out_byte,
                            sh_out_bytes,
                            *out_byte_off,
                            r_out_bytes,
                        ) && byte_ranges_disjoint(
                            *sh_out_byte,
                            sh_out_bytes,
                            *x_byte_off,
                            r_x_bytes,
                        ) && byte_ranges_disjoint(
                            *sh_out_byte,
                            sh_out_bytes,
                            *idx_byte_off,
                            idx_bytes,
                        );
                        if !disjoint {
                            continue;
                        }
                        let (lo_iv, hi_iv) = if j < i { (j + 1, i) } else { (i + 1, j) };
                        let (ir, iw) =
                            interval_reads_writes(&sched, &replaced, &consumed, lo_iv, hi_iv);
                        if step_independent_of_interval(step_j, &ir, &iw) {
                            found = Some((
                                j,
                                Step::DequantGroupedMatmulRideQ8Gguf {
                                    m: *m,
                                    k: 512,
                                    n: *n,
                                    num_experts: *num_experts,
                                    x_byte_off: *x_byte_off,
                                    w_byte_off: *w_byte_off,
                                    idx_byte_off: *idx_byte_off,
                                    out_byte_off: *out_byte_off,
                                    x_row_div: *x_row_div,
                                    idx_width: *idx_width,
                                    idx_row_stride: *idx_row_stride,
                                    pad_off: 0,
                                    s_sh: *sm,
                                    sh_n: *sn,
                                    sh_x_byte_off: *sh_x_byte,
                                    sh_w_byte_off: *sh_w_byte,
                                    sh_out_byte_off: *sh_out_byte,
                                },
                            ));
                            break;
                        }
                    }
                }
                if let Some((j, fused)) = found {
                    consumed[j] = true;
                    replaced[i] = Some(fused);
                }
            }
            _ => {}
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn populate_moe_pad_skip_pass(mut sched: Vec<Step>) -> Vec<Step> {
    let mut found_pad: Option<u32> = None;
    for step in &sched {
        let cand = match step {
            Step::Qwen4GdnLazyFused3 {
                has_pad: 1,
                pad_off,
                s,
                ..
            } if *pad_off != 0 && (2..=16).contains(s) => Some(*pad_off),
            Step::Qwen4CarriedConv1dRingGdnPrep {
                has_pad: 1,
                pad_off,
                s,
                ..
            } if *pad_off != 0 && (2..=16).contains(s) => Some(*pad_off),
            Step::Qwen4GdnPrep {
                has_pad: 1,
                pad_off,
                s,
                ..
            } if *pad_off != 0 && (2..=16).contains(s) => Some(*pad_off),
            _ => None,
        };
        if let Some(p) = cand {
            if let Some(prev) = found_pad {
                if prev != p {
                    return sched;
                }
            } else {
                found_pad = Some(p);
            }
        }
    }
    let Some(mask_off) = found_pad else {
        return sched;
    };
    for step in &mut sched {
        match step {
            Step::DequantGroupedSwiGluGguf {
                m,
                x_row_div,
                pad_off,
                ..
            }
            | Step::DequantGroupedSwiGluRideQ8Gguf {
                m,
                x_row_div,
                pad_off,
                ..
            } if *x_row_div > 1 && (*m).is_multiple_of(*x_row_div) => {
                let s_tok = *m / *x_row_div;
                if (2..=16).contains(&s_tok) {
                    *pad_off = mask_off;
                }
            }
            Step::DequantGroupedMatmulRideQ8Gguf {
                m, s_sh, pad_off, ..
            } if *s_sh > 0 && (*m).is_multiple_of(*s_sh) && (2..=16).contains(s_sh) => {
                *pad_off = mask_off;
            }
            _ => {}
        }
    }
    sched
}

fn fuse_lmhead_4bit_argmax_pass(sched: Vec<Step>) -> Vec<Step> {
    if !crate::gguf_gpu::lmhead_4bit_enabled() {
        return sched;
    }
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let step_i = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        let Step::DequantMatmulGguf {
            m,
            k,
            n,
            scheme_id: 2,
            dtype_in,
            dtype_out,
            x_byte_off,
            w_byte_off,
            out_byte_off,
        } = step_i
        else {
            continue;
        };
        if !(1..=16).contains(&m)
            || n <= 65536
            || !(k as usize).is_multiple_of(256)
            || dtype_in != crate::kreg_hook::KREG_DT_F32
            || dtype_out != crate::kreg_hook::KREG_DT_F32
            || !x_byte_off.is_multiple_of(4)
            || !w_byte_off.is_multiple_of(4)
            || !out_byte_off.is_multiple_of(4)
        {
            continue;
        }
        let scores_slot = (out_byte_off / 4) as u32;
        if !has_exact_live_reads(&sched, &replaced, &consumed, i, scores_slot, 1) {
            continue;
        }
        let limit = (i + 16).min(sched.len());
        let mut inter_reads = std::collections::HashSet::new();
        let mut inter_writes = std::collections::HashSet::new();
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
            if let Step::Argmax {
                outer,
                inner,
                in_off,
                out_off,
            } = step_j
                && *outer == m
                && *inner == n
                && *in_off == scores_slot
                && step_independent_of_interval(step_j, &inter_reads, &inter_writes)
            {
                consumed[j] = true;
                replaced[i] = Some(Step::DequantLmHeadQ4ScreenArgmaxGguf {
                    m,
                    k,
                    n,
                    x_byte_off,
                    w_byte_off,
                    scores_byte_off: out_byte_off,
                    out_off: *out_off,
                });
                break;
            }
            let (kr, kw) = step_offsets(step_j);
            inter_reads.extend(kr);
            inter_writes.extend(kw);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn fuse_hc_combine_mix_pass(sched: Vec<Step>) -> Vec<Step> {
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let Step::Qwen4HcCombineRmsNorm {
            res_off,
            y_off,
            inject_off,
            gamma_off,
            combine_out_off,
            norm_out_off,
            s: 1,
            hc: 4,
            d: 2048,
            inv_hc,
            eps,
        } = &sched[i]
        else {
            continue;
        };
        let (_, prod_writes) = step_offsets(&sched[i]);
        let limit = (i + 64).min(sched.len());
        let mut inter_reads = std::collections::HashSet::new();
        let mut inter_writes = std::collections::HashSet::new();
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            if replaced[j].is_none()
                && let Step::DequantMatmulGgufMulti {
                    m: 1,
                    k: 8192,
                    scheme_id: 20,
                    mode: 0,
                    n_projs,
                    ns,
                    x_byte_off,
                    w_byte_offs,
                    out_byte_offs,
                    silu_scale0_bits,
                } = &sched[j]
                && (*n_projs == 1 || *n_projs == 2)
                && ns[0] > 0
                && (*n_projs == 1 || ns[1] > 0)
                && ns[0] + ns[1] <= 512
                && x_byte_off.is_multiple_of(4)
                && (*x_byte_off / 4) == *norm_out_off as u64
                && w_byte_offs[0].is_multiple_of(4)
                && out_byte_offs[0].is_multiple_of(4)
                && (*n_projs == 1
                    || (w_byte_offs[1].is_multiple_of(4) && out_byte_offs[1].is_multiple_of(4)))
            {
                let out0_off = (out_byte_offs[0] / 4) as u32;
                let out1_off = if *n_projs == 2 {
                    (out_byte_offs[1] / 4) as u32
                } else {
                    0
                };
                let distinct = (*n_projs == 1 || out0_off != out1_off)
                    && ![
                        *res_off,
                        *y_off,
                        *inject_off,
                        *gamma_off,
                        *combine_out_off,
                        *norm_out_off,
                    ]
                    .into_iter()
                    .any(|o| o == out0_off || (*n_projs == 2 && o == out1_off));
                if distinct && step_independent_of_interval(&sched[j], &inter_reads, &inter_writes)
                {
                    consumed[j] = true;
                    replaced[i] = Some(Step::Qwen4HcCombineRmsNormMixQ8Gguf {
                        res_off: *res_off,
                        y_off: *y_off,
                        inject_off: *inject_off,
                        gamma_off: *gamma_off,
                        combine_out_off: *combine_out_off,
                        norm_out_off: *norm_out_off,
                        n0: ns[0],
                        n1: if *n_projs == 2 { ns[1] } else { 0 },
                        w0_byte_off: w_byte_offs[0],
                        w1_byte_off: if *n_projs == 2 { w_byte_offs[1] } else { 0 },
                        out0_off,
                        out1_off,
                        inv_hc: *inv_hc,
                        eps: *eps,
                        silu_scale0_bits: *silu_scale0_bits,
                    });
                    break;
                }
            }
            let (k_reads, k_writes) = step_offsets(&sched[j]);
            if prod_writes.iter().any(|w| k_writes.contains(w)) {
                break;
            }
            inter_reads.extend(k_reads);
            inter_writes.extend(k_writes);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn fuse_qwen4_gdn_conv_prep_pass(sched: Vec<Step>) -> Vec<Step> {
    if rlx_ir::env::var("RLX_ROCM_GDN_FUSE").as_deref() == Some("0") {
        return sched;
    }
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let step_i = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        let (
            is_ring,
            x_off,
            st_or_ring_off,
            w_off,
            shift_or_ctrl_off,
            conv_out_off,
            seq,
            channels,
            k,
            flags,
        ) = match &step_i {
            Step::Qwen4CarriedConv1d {
                x_off,
                state_off,
                w_off,
                shift_off,
                out_off,
                seq,
                channels,
                k,
                dilation,
                flags,
            } if *seq == 1 && *k == 4 && *dilation == 1 && (*flags == 5 || *flags == 7) => (
                false, *x_off, *state_off, *w_off, *shift_off, *out_off, *seq, *channels, *k,
                *flags,
            ),
            Step::Qwen4CarriedConv1dRing {
                x_off,
                conv_ring_off,
                w_off,
                ctrl_off,
                out_off,
                seq,
                channels,
                k,
                dilation,
                flags,
                ring_slots,
            } if *seq >= 1
                && *seq <= 16
                && *k == 4
                && *dilation == 1
                && *flags == 1
                && *ring_slots > 0 =>
            {
                (
                    true,
                    *x_off,
                    *conv_ring_off,
                    *w_off,
                    *ctrl_off,
                    *out_off,
                    *seq,
                    *channels,
                    *k,
                    *flags,
                )
            }
            _ => continue,
        };

        let has_shift = u32::from(!is_ring && (flags & 2) != 0);
        let ring_slots = match &step_i {
            Step::Qwen4CarriedConv1dRing { ring_slots, .. } => *ring_slots,
            _ => 0,
        };
        let limit = (i + 32).min(sched.len());
        let mut found: Option<(usize, Step)> = None;
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
            if let Step::Qwen4GdnPrep {
                conv_off,
                alpha_off,
                beta_off,
                ssm_a_off,
                dt_bias_off,
                pad_off,
                out_off: prep_out_off,
                s,
                nk,
                nv,
                state,
                conv_dim,
                eps,
                has_pad,
            } = step_j
                && (*has_pad == 0 || *has_pad == 1)
                && *conv_off == conv_out_off
                && *s == seq
                && *conv_dim == channels
                && *state > 0
                && *state <= 256
                && *nk > 0
                && (*nv).is_multiple_of(*nk)
                && *conv_dim == 2 * *nk * *state + *nv * *state
            {
                let (ir, iw) = interval_reads_writes(&sched, &replaced, &consumed, i + 1, j);
                let indep = step_independent_of_interval(&step_i, &ir, &iw);
                let s_nv_al = ((*s * *nv).div_ceil(64)) * 64;
                let prep_bytes = ((2 * *s * *nv * *state + 2 * s_nv_al) as u64) * 4;
                let conv_bytes =
                    ((*s + if is_ring { 0 } else { k - 1 }) as u64) * (*conv_dim as u64) * 4;
                let x_bytes = (*s as u64) * (*conv_dim as u64) * 4;
                let w_bytes = (*conv_dim as u64) * (k as u64) * 4;
                let st_bytes = if is_ring {
                    (ring_slots as u64) * (*conv_dim as u64) * 4
                } else {
                    ((k - 1) as u64) * (*conv_dim as u64) * 4
                };
                let inputs_disjoint = byte_ranges_disjoint(
                    (x_off as u64) * 4,
                    x_bytes,
                    (*prep_out_off as u64) * 4,
                    prep_bytes,
                ) && byte_ranges_disjoint(
                    (st_or_ring_off as u64) * 4,
                    st_bytes,
                    (*prep_out_off as u64) * 4,
                    prep_bytes,
                ) && byte_ranges_disjoint(
                    (w_off as u64) * 4,
                    w_bytes,
                    (*prep_out_off as u64) * 4,
                    prep_bytes,
                ) && (has_shift == 0
                    || byte_ranges_disjoint(
                        (shift_or_ctrl_off as u64) * 4,
                        4,
                        (*prep_out_off as u64) * 4,
                        prep_bytes,
                    ))
                    && byte_ranges_disjoint(
                        (conv_out_off as u64) * 4,
                        conv_bytes,
                        (*prep_out_off as u64) * 4,
                        prep_bytes,
                    );
                if !ir.contains(&conv_out_off) && indep {
                    if inputs_disjoint {
                        let fused = if is_ring {
                            Step::Qwen4CarriedConv1dRingGdnPrep {
                                x_off,
                                conv_ring_off: st_or_ring_off,
                                conv_w_off: w_off,
                                ctrl_off: shift_or_ctrl_off,
                                conv_out_off,
                                alpha_off: *alpha_off,
                                beta_off: *beta_off,
                                ssm_a_off: *ssm_a_off,
                                dt_bias_off: *dt_bias_off,
                                pad_off: *pad_off,
                                prep_out_off: *prep_out_off,
                                s: *s,
                                nk: *nk,
                                nv: *nv,
                                state: *state,
                                conv_dim: *conv_dim,
                                conv_k: k,
                                ring_slots,
                                has_pad: *has_pad,
                                eps: *eps,
                            }
                        } else {
                            Step::Qwen4CarriedConv1dGdnPrep {
                                x_off,
                                state_off: st_or_ring_off,
                                conv_w_off: w_off,
                                shift_off: shift_or_ctrl_off,
                                conv_out_off,
                                alpha_off: *alpha_off,
                                beta_off: *beta_off,
                                ssm_a_off: *ssm_a_off,
                                dt_bias_off: *dt_bias_off,
                                pad_off: *pad_off,
                                prep_out_off: *prep_out_off,
                                nk: *nk,
                                nv: *nv,
                                state: *state,
                                conv_dim: *conv_dim,
                                conv_k: k,
                                has_shift,
                                has_pad: *has_pad,
                                eps: *eps,
                            }
                        };
                        found = Some((j, fused));
                        break;
                    }
                }
            }
        }
        if let Some((j, fused)) = found {
            consumed[i] = true;
            replaced[j] = Some(fused);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

fn fuse_qwen4_gdn_gated_norm_q8_pass(sched: Vec<Step>) -> Vec<Step> {
    if rlx_ir::env::var("RLX_ROCM_GDN_FUSE").as_deref() == Some("0") {
        return sched;
    }
    let mut consumed = vec![false; sched.len()];
    let mut replaced: Vec<Option<Step>> = vec![None; sched.len()];
    for i in 0..sched.len() {
        if consumed[i] {
            continue;
        }
        let step_i = replaced[i].as_ref().unwrap_or(&sched[i]).clone();
        let Step::Qwen4GdnGatedRmsNorm {
            scan_off,
            z_off,
            gamma_off,
            out_off: norm_out_off,
            outer,
            n: head_dim,
            eps,
            use_sigmoid,
        } = step_i
        else {
            continue;
        };
        if head_dim != 128 || outer == 0 {
            continue;
        }
        let limit = (i + 16).min(sched.len());
        let mut found: Option<(usize, Step)> = None;
        for j in (i + 1)..limit {
            if consumed[j] {
                continue;
            }
            let step_j = replaced[j].as_ref().unwrap_or(&sched[j]);
            if let Step::DequantMatmulGguf {
                m,
                k,
                n,
                scheme_id,
                dtype_in,
                dtype_out,
                x_byte_off,
                w_byte_off,
                out_byte_off,
            } = step_j
                && *scheme_id == 20
                && *dtype_in == crate::kreg_hook::KREG_DT_F32
                && *dtype_out == crate::kreg_hook::KREG_DT_F32
                && *m >= 1
                && *m <= 16
                && (*k as usize).is_multiple_of(256)
                && (*m > 1 || *k <= 4096)
                && (outer as u64) * (head_dim as u64) == (*m as u64) * (*k as u64)
                && x_byte_off.is_multiple_of(4)
                && w_byte_off.is_multiple_of(4)
                && out_byte_off.is_multiple_of(4)
                && (*x_byte_off / 4) == norm_out_off as u64
            {
                let (ir, iw) = interval_reads_writes(&sched, &replaced, &consumed, i + 1, j);
                let mut norm_used_after = false;
                for st_idx in (j + 1)..sched.len() {
                    if consumed[st_idx] {
                        continue;
                    }
                    let st = replaced[st_idx].as_ref().unwrap_or(&sched[st_idx]);
                    let (tr, tw) = step_offsets(st);
                    if tr.contains(&norm_out_off) {
                        norm_used_after = true;
                        break;
                    }
                    if tw.contains(&norm_out_off) {
                        break;
                    }
                }
                let norm_used_elsewhere =
                    ir.contains(&norm_out_off) || iw.contains(&norm_out_off) || norm_used_after;
                let out_bytes = (*m as u64) * (*n as u64) * 4;
                let kz_bytes = (*m as u64) * (*k as u64) * 4;
                let g_bytes = (head_dim as u64) * 4;
                let indep = step_independent_of_interval(&step_i, &ir, &iw);
                let dis_scan =
                    byte_ranges_disjoint((scan_off as u64) * 4, kz_bytes, *out_byte_off, out_bytes);
                let dis_z =
                    byte_ranges_disjoint((z_off as u64) * 4, kz_bytes, *out_byte_off, out_bytes);
                let dis_g =
                    byte_ranges_disjoint((gamma_off as u64) * 4, g_bytes, *out_byte_off, out_bytes);
                if !norm_used_elsewhere && indep && dis_scan && dis_z && dis_g {
                    found = Some((
                        j,
                        Step::Qwen4GdnGatedRmsNormMatmulQ8Gguf {
                            m: *m,
                            k: *k,
                            n: *n,
                            scan_off,
                            z_off,
                            gamma_off,
                            w_byte_off: *w_byte_off,
                            out_off: (*out_byte_off / 4) as u32,
                            head_dim,
                            eps,
                            use_sigmoid,
                        },
                    ));
                    break;
                }
            }
        }
        if let Some((j, fused)) = found {
            consumed[i] = true;
            replaced[j] = Some(fused);
        }
    }
    compact_schedule(sched, replaced, consumed)
}

/// Where the schedule's static-pack steps (`Concat`/`ConcatMulti`/`Narrow`)
/// are. [`fuse_elementwise_chains`] keeps each of them, in order, but moves
/// those after a pair it merges.
pub(crate) fn static_pack_positions(schedule: &[Step]) -> Vec<usize> {
    schedule
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            matches!(
                s,
                Step::Concat { .. } | Step::ConcatMulti { .. } | Step::Narrow { .. }
            )
        })
        .map(|(i, _)| i)
        .collect()
}

impl Step {
    /// True when every arena offset this step passes is an f32-element index
    /// (`byte / 4`) computed and used in 32-bit math that stays below 2^32
    /// elements — so it is correct in an arena up to 16 GiB, not just 4 GiB.
    /// Audited per variant (host conversion in `compile.rs` + its kernel);
    /// anything not listed is refused past 4 GiB.
    ///
    /// Audited 2026-10-27 for the Qwen3 LoRA training graph: every field is
    /// built as `arena.offset(..) / 4`, the kernels index `float*` with
    /// `unsigned int`, and the vendor-GEMM paths widen to `u64` before `* 4`.
    /// The RmsNormBackward* steps and RopeBackward hold `u64` byte offsets and pass
    /// `byte / 4` to `unsigned int` parameters (HIP reads the low 4 bytes).
    pub fn offsets_reach_16_gib(&self) -> bool {
        matches!(
            self,
            Step::ActivationBackward { .. }
                | Step::FusedGqaDecodeAttn { .. }
                | Step::Ink2FusedOp { .. }
                | Step::Ink2MoeW13SituF16 { .. }
                | Step::FusedResidualRmsNorm { .. }
                | Step::FusedBinaryUnary { .. }
                // u64 byte offsets, passed to `argreduce` as u64 element
                // offsets.
                | Step::ArgReduce { .. }
                | Step::Attention { .. }
                | Step::AttentionBackward { .. }
                | Step::Binary { .. }
                // binary_broadcast.cu: f32 element offsets, `size_t` indices.
                | Step::BinaryBroadcast { .. }
                | Step::Concat { .. }
                | Step::ConcatMulti { .. }
                // conv2d*.cu / conv_bias_act_epilogue.cu index f32 elements
                // with products bounded by their own tensors; the backward
                // steps keep u64 byte offsets and pass `bytes / 4`; MIOpen
                // pointers are built in u64.
                | Step::Conv2d { .. }
                | Step::Conv2dBackwardInput { .. }
                | Step::Conv2dBackwardWeight { .. }
                // conv3d.cu / conv_transpose3d.cu: `arena[in_off + idx]`, f32
                // element offsets, `idx` bounded by the tensor; MIOpen's
                // pointers are `arena + off_f32 as u64 * 4`.
                | Step::Conv3d { .. }
                | Step::ConvTranspose3d { .. }
                | Step::DequantMatmulGguf { .. }
                // group_norm.cu (split kernels): element offsets, the stats
                // scratch included; `base + i` < the group's tensor.
                | Step::GroupNorm { .. }
                | Step::Expand { .. }
                | Step::Gather { .. }
                // gated_residual.cu: element offsets, `mod_base + col` < gate size.
                | Step::GatedResidual { .. }
                | Step::GatedDeltaNet { .. }
                | Step::GatherAxis { .. }
                | Step::TopK { .. }
                | Step::DflashDynConv { .. }
                | Step::DflashSwiGluSplit { .. }
                | Step::DflashGqaAttnSplitK { .. }
                | Step::IndexingNd {
                    kind: IndexingNdKind::GatherElements { .. },
                    ..
                }
                | Step::DequantGroupedMatmulGguf { .. }
                | Step::DequantMatmulGgufMulti { .. }
                | Step::DequantMatmulGgufHcCollapse { .. }
                | Step::DequantGroupedSwiGluGguf { .. }
                | Step::DequantGroupedSwiGluRideQ8Gguf { .. }
                | Step::DequantGroupedMoeCombineGguf { .. }
                | Step::DequantGroupedMoeCombineRideQ8Gguf { .. }
                | Step::DequantGroupedMatmulRideQ8Gguf { .. }
                | Step::DequantLmHeadQ4ScreenArgmaxGguf { .. }
                | Step::Qwen4HcCombineRmsNormMixQ8Gguf { .. }
                | Step::Qwen4SwiGlu2 { .. }
                | Step::Qwen4GdnGatedRmsNormMatmulQ8Gguf { .. }
                | Step::Qwen4CarriedConv1dGdnPrep { .. }
                | Step::Qwen4CarriedConv1dRingGdnPrep { .. }
                | Step::Qwen4GdnLazyFused3 { .. }
                | Step::Qwen4GdnLazyFused35l { .. }
                | Step::Qwen4GdnFused3M1 { .. }
                | Step::Qwen4MoeRouterProj { .. }
                // Audited 2026-12-29 (Wave 50): all 11 qwen4_fused.cu ops use `elem_off_u32`
                // (`f32` element offsets -> 16 GiB safe); Qwen4QsaAppendAndSelect and
                // Qwen4KvQ8Attend pass `u64` / `unsigned long long` byte offsets.
                | Step::Qwen4HcGroupedRmsNorm { .. }
                | Step::Qwen4HcLoSilu { .. }
                | Step::Qwen4HcMixCollapse { .. }
                | Step::Qwen4MoeCombine { .. }
                | Step::Qwen4HcCombineRmsNorm { .. }
                | Step::Qwen4MoeRouter { .. }
                | Step::Qwen4SigmoidMul { .. }
                | Step::Qwen4CarriedConv1d { .. }
                | Step::Qwen4GdnPrep { .. }
                | Step::Qwen4GdnGatedRmsNorm { .. }
                | Step::Qwen4PerHeadRmsRope { .. }
                | Step::Qwen4QsaAppendAndSelect { .. }
                | Step::Qwen4KvQ8Attend { .. }
                | Step::LayerNorm { .. }
                | Step::Matmul { .. }
                | Step::Narrow { .. }
                | Step::KvAppend { .. }
                | Step::CollectiveHost { .. }
                | Step::Reduce { .. }
                | Step::RmsNormBackwardInput { .. }
                | Step::RmsNormBackwardGamma { .. }
                | Step::RmsNormBackwardBeta { .. }
                | Step::Rope { .. }
                // round_to_format.cu: `arena + in_off` / `out_off` / `amax_off`
                // as f32 element offsets, `t < n`.
                | Step::RoundToFormat { .. }
                | Step::RopeBackward { .. }
                | Step::ScatterAddAcc { .. }
                | Step::ScatterAddZero { .. }
                // softmax.cu: `in_off + base + j * stride` < in_off + tensor size.
                | Step::Softmax { .. }
                | Step::SoftmaxCrossEntropyBackward { .. }
                | Step::SoftmaxCrossEntropyWithLogits { .. }
                | Step::Transpose { .. }
                | Step::Unary { .. }
        )
    }

    /// True when the step is kernel launches on the stream it is given, over
    /// arena tensors that `step_offsets` lists in full: no handle, scratch,
    /// host work or other stream. Audited per variant; the others are barriers
    /// under `ExecMode::MultiStream`.
    pub fn runs_on_any_stream(&self) -> bool {
        matches!(
            self,
            Step::Binary { .. }
                | Step::BinaryBroadcast { .. }
                | Step::Compare { .. }
                | Step::Concat { .. }
                | Step::ConcatMulti { .. }
                | Step::Expand { .. }
                | Step::FusedBinaryUnary { .. }
                | Step::Gather { .. }
                | Step::Narrow { .. }
                | Step::Reduce { .. }
                | Step::Softmax { .. }
                | Step::Transpose { .. }
                | Step::Unary { .. }
                | Step::Where { .. }
        )
    }

    /// True when this Step variant honors active-extent dispatch (PLAN L1).
    /// Initial coverage matches rlx-cuda's: simple element-wise +
    /// reductions + softmax + LayerNorm + cumsum. Matmul and the
    /// rest still default to unsafe.
    pub fn safe_for_active_extent(&self) -> bool {
        matches!(
            self,
            Step::Binary { .. }
                | Step::BinaryBroadcast { .. }
                | Step::Compare { .. }
                | Step::Unary { .. }
                | Step::Where { .. }
                | Step::Fma { .. }
                | Step::Reduce { .. }
                | Step::Softmax { .. }
                | Step::ReluBackward { .. }
                | Step::ActivationBackward { .. }
                | Step::SoftmaxCrossEntropy { .. }
                | Step::SoftmaxCrossEntropyWithLogits { .. }
                | Step::SoftmaxCrossEntropyBackward { .. }
                | Step::LayerNorm { .. }
                | Step::BatchNormInference { .. }
                | Step::BatchNormInferenceBackwardInput { .. }
                | Step::FusedResidualLn { .. }
                | Step::FusedResidualRmsNorm { .. }
                | Step::AdaLayerNorm { .. }
                | Step::GatedResidual { .. }
                | Step::AdaLayerNormBackward { .. }
                | Step::GatedResidualBackward { .. }
                | Step::Cumsum { .. }
                | Step::CumScan { .. }
                | Step::FusedBinaryUnary { .. }
                | Step::ElementwiseRegion { .. }
                | Step::BatchElementwiseRegion { .. }
        )
    }

    /// False when the step performs host-side work or stream sync during dispatch.
    pub fn graph_capture_safe(&self, rng_on_device: bool) -> bool {
        match self {
            Step::Im2ColHost { use_gpu, .. } | Step::Fft { use_gpu, .. } => *use_gpu,
            // Philox / Zero fill entirely on-device (capturable); Ort / Bnns
            // host-fill. `rng_on_device` reflects the live RNG policy — a policy
            // change drops the captured graph in `set_rng`, so a captured
            // Philox/Zero fill never replays a stale seed.
            Step::RngNormal { .. } | Step::RngUniform { .. } => rng_on_device,
            // With its state carried in the arena (a decode step's) it is one
            // kernel launch (`run.rs`); the host fallback, any other shape,
            // downloads its operands mid-run. Ruling them all out kept every
            // Qwen3.5 stage — a delta-net in each linear-attention layer —
            // from being captured at all.
            Step::GatedDeltaNet {
                use_carry,
                state_size,
                ..
            } => gdn_on_device(*use_carry, *state_size),
            Step::FusedGqaDecodeAttn { .. }
            | Step::Ink2FusedOp { .. }
            | Step::DflashGqaAttnSplitK { .. }
            | Step::Qwen4QsaAppendAndSelect { .. }
            | Step::Qwen4KvQuantizeQ8 { .. }
            | Step::Qwen4KvQ8Attend { .. } => true,
            Step::Ink2MoeW13SituF16 { .. } => {
                crate::kreg_hook::capture_mode() && crate::kreg_hook::has_w13_situ()
            }
            Step::DequantMatmulGguf {
                m,
                n,
                k,
                scheme_id,
                dtype_in,
                dtype_out,
                ..
            } => {
                if crate::kreg_hook::enabled() {
                    crate::kreg_hook::capture_mode()
                        && crate::kreg_hook::serves_quant_step_dt(
                            *m, *n, *k, *scheme_id, 1, 1, *dtype_in, *dtype_out,
                        )
                } else {
                    true
                }
            }
            Step::DequantGroupedMatmulGguf {
                m,
                n,
                k,
                num_experts,
                scheme_id,
                n_used,
                dtype_in,
                dtype_out,
                ..
            } => {
                if crate::kreg_hook::enabled() {
                    crate::kreg_hook::capture_mode()
                        && crate::kreg_hook::serves_quant_step_dt(
                            *m,
                            *n,
                            *k,
                            *scheme_id,
                            *num_experts,
                            *n_used,
                            *dtype_in,
                            *dtype_out,
                        )
                } else {
                    (!crate::gguf_gpu::gguf_routed_env_disabled()
                        && crate::gguf_gpu::gguf_routed_gemv_supported(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                        ))
                        || crate::gguf_gpu::supports_gguf_grouped_wmma(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                            *num_experts as usize,
                        )
                        || crate::gguf_gpu::grouped_device_supported(*m as usize)
                }
            }
            Step::Llada2GroupLimitedGate { attrs, .. } => {
                crate::host_ops::llada2_gate_gpu_supported(attrs)
            }
            // `run.rs` dispatches f32 `GroupedMatmul` via `hip_stream_sync` +
            // `hip_memcpy_dtoh` for hot-cold / sorted-batch hipBLAS routing.
            Step::GroupedMatmul { .. }
            | Step::MsDeformAttnHost { .. }
            | Step::CollectiveHost { .. }
            | Step::UmapKnn { .. }
            | Step::LogMelHost { .. }
            | Step::LogMelBackwardHost { .. }
            | Step::WelchPeaksHost { .. }
            | Step::ScanHost { .. }
            | Step::HostOp { .. }
            | Step::CpuIndexing { .. }
            | Step::SpdHost { .. }
            | Step::EighNative { .. }
            | Step::DenseSolveNative { .. }
            | Step::BatchedDenseSolveNative { .. }
            | Step::ReverseHost { .. }
            | Step::GruHost { .. }
            | Step::RnnHost { .. }
            | Step::Mamba2Host { .. }
            | Step::GaussianSplatRender { .. }
            | Step::GaussianSplatRenderBackward { .. }
            | Step::GaussianSplatPrepare { .. }
            | Step::GaussianSplatRasterize { .. } => false,
            _ => true,
        }
    }
}

/// Whether a `GatedDeltaNet` step runs as one GPU kernel (its state carried
/// in the arena, at most 1024 wide): `run.rs` takes that path for exactly
/// these, and only these can be captured.
pub(crate) fn gdn_on_device(use_carry: bool, state_size: u32) -> bool {
    use_carry && state_size <= 1024
}

pub(crate) fn schedule_graph_capture_safe(schedule: &[Step], rng_on_device: bool) -> bool {
    schedule.iter().all(|s| s.graph_capture_safe(rng_on_device))
}

pub(crate) fn step_is_tail_host(step: &Step) -> bool {
    matches!(
        step,
        Step::LogMelHost { .. } | Step::LogMelBackwardHost { .. } | Step::WelchPeaksHost { .. }
    )
}

#[cfg(test)]
mod graph_capture_tests {
    use super::*;

    fn rng_normal_step() -> Step {
        Step::RngNormal {
            dst_byte_off: 0,
            len: 8,
            mean: 0.0,
            scale: 1.0,
            key: 1,
            op_seed: None,
        }
    }

    fn rng_uniform_step() -> Step {
        Step::RngUniform {
            dst_byte_off: 0,
            len: 8,
            low: 0.0,
            high: 1.0,
            key: 1,
            op_seed: None,
        }
    }

    #[test]
    fn rng_steps_capture_safe_only_on_device() {
        // Philox / Zero fill on-device via `rng_philox.cu` → capturable.
        assert!(rng_normal_step().graph_capture_safe(true));
        assert!(rng_uniform_step().graph_capture_safe(true));
        // Ort / Bnns host-fill → never capturable.
        assert!(!rng_normal_step().graph_capture_safe(false));
        assert!(!rng_uniform_step().graph_capture_safe(false));
    }

    #[test]
    fn schedule_capture_gated_by_rng_policy() {
        let sched = vec![rng_normal_step(), rng_uniform_step()];
        assert!(schedule_graph_capture_safe(&sched, true));
        assert!(!schedule_graph_capture_safe(&sched, false));
    }

    fn mk_conv_prep_ring(s: u32, conv_out_off: u32, prep_out_off: u32, pad_off: u32) -> Step {
        Step::Qwen4CarriedConv1dRingGdnPrep {
            x_off: 100,
            conv_ring_off: 200,
            conv_w_off: 300,
            ctrl_off: 400,
            conv_out_off,
            alpha_off: 500,
            beta_off: 600,
            ssm_a_off: 700,
            dt_bias_off: 800,
            pad_off,
            prep_out_off,
            s,
            nk: 16,
            nv: 32,
            state: 128,
            conv_dim: 8192,
            conv_k: 4,
            ring_slots: 32,
            has_pad: u32::from(pad_off != 0),
            eps: 1e-6,
        }
    }

    fn mk_gdn_lazy(s: u32, conv_out_off: u32, prep_out_off: u32, dst_off: u32) -> Step {
        let nv = 32u32;
        let nk = 16u32;
        let s_nv_al = (s * nv).div_ceil(64) * 64;
        Step::Qwen4GdnLazy {
            q_byte_off: (prep_out_off as u64) * 4,
            k_byte_off: ((prep_out_off + s * nv * 128) as u64) * 4,
            v_byte_off: ((conv_out_off + 2 * nk * 128) as u64) * 4,
            g_byte_off: ((prep_out_off + 2 * s * nv * 128) as u64) * 4,
            beta_byte_off: ((prep_out_off + 2 * s * nv * 128 + s_nv_al) as u64) * 4,
            state_byte_off: 900 * 4,
            ring_byte_off: 1000 * 4,
            ctrl_byte_off: 400 * 4,
            dst_byte_off: (dst_off as u64) * 4,
            batch: 1,
            seq: s,
            heads: nv,
            state_size: 128,
            gate_per_channel: 0,
            v_row_stride: 8192,
            ring_slots: 48,
        }
    }

    #[test]
    fn fuse_qwen4_gdn_lazy_fused3_ignores_reused_arena_slots() {
        for s in [8u32, 16u32] {
            let conv_out = 200_000u32;
            let prep_out = 400_000u32;
            let dst_off = 600_000u32;
            let sched = vec![
                mk_conv_prep_ring(s, conv_out, prep_out, 50),
                mk_gdn_lazy(s, conv_out, prep_out, dst_off),
                // Next layer reuses conv_out and prep_out as destinations, then reads them.
                Step::Binary {
                    n: 64,
                    a_off: dst_off,
                    b_off: 4100,
                    c_off: conv_out,
                    op: 0,
                },
                Step::Binary {
                    n: 64,
                    a_off: dst_off,
                    b_off: 4200,
                    c_off: prep_out,
                    op: 0,
                },
                Step::Unary {
                    n: 64,
                    in_off: conv_out,
                    out_off: 5000,
                    op: 0,
                    row_elems: 0,
                    row_stride: 0,
                },
                Step::Unary {
                    n: 64,
                    in_off: prep_out,
                    out_off: 5100,
                    op: 0,
                    row_elems: 0,
                    row_stride: 0,
                },
            ];
            let fused = fuse_qwen4_gdn_fused3_pass(sched);
            assert!(
                fused
                    .iter()
                    .any(|st| matches!(st, Step::Qwen4GdnLazyFused3 { s: fs, .. } if *fs == s)),
                "expected Qwen4GdnLazyFused3 for s={s}, got {:?}",
                fused.iter().map(step_name).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn fuse_qwen4_gdn_lazy_fused3_refuses_true_live_reader() {
        let conv_out = 200_000u32;
        let prep_out = 400_000u32;
        let sched = vec![
            mk_conv_prep_ring(8, conv_out, prep_out, 50),
            mk_gdn_lazy(8, conv_out, prep_out, 600_000),
            Step::Unary {
                n: 64,
                in_off: conv_out,
                out_off: 800_000,
                op: 0,
                row_elems: 0,
                row_stride: 0,
            },
        ];
        let fused = fuse_qwen4_gdn_fused3_pass(sched);
        assert!(
            !fused
                .iter()
                .any(|st| matches!(st, Step::Qwen4GdnLazyFused3 { .. })),
            "must not fuse when conv_out_off is still live after gdn_lazy"
        );
    }

    #[test]
    fn fuse_qwen4_moe_ride_down_proj_with_x_row_div_one() {
        let sched = vec![
            Step::Qwen4GdnLazyFused3 {
                x_off: 10,
                conv_ring_off: 20,
                conv_w_off: 30,
                ctrl_off: 40,
                alpha_off: 50,
                beta_off: 60,
                ssm_a_off: 70,
                dt_bias_off: 80,
                pad_off: 90,
                state_off: 100,
                ring_off: 110,
                dst_off: 120,
                s: 8,
                nk: 16,
                nv: 32,
                conv_ring_slots: 32,
                ring_slots: 48,
                has_pad: 1,
                eps: 1e-6,
            },
            Step::DequantGroupedMatmulGguf {
                m: 80,
                k: 512,
                n: 2048,
                num_experts: 512,
                scheme_id: 0,
                n_used: 1,
                dtype_in: crate::kreg_hook::KREG_DT_F32,
                dtype_out: crate::kreg_hook::KREG_DT_F32,
                x_byte_off: 1_000_000,
                w_byte_off: 2_000_000,
                idx_byte_off: 3_000_000,
                out_byte_off: 4_000_000,
                x_row_div: 1,
                idx_width: 1,
                idx_row_stride: 1,
            },
            Step::DequantMatmulGguf {
                m: 8,
                k: 512,
                n: 2048,
                scheme_id: 20,
                dtype_in: crate::kreg_hook::KREG_DT_F32,
                dtype_out: crate::kreg_hook::KREG_DT_F32,
                x_byte_off: 5_000_000,
                w_byte_off: 6_000_000,
                out_byte_off: 7_000_000,
            },
        ];
        let fused = populate_moe_pad_skip_pass(fuse_qwen4_moe_ride_pass(sched));
        assert!(fused.iter().any(|st| matches!(
            st,
            Step::DequantGroupedMatmulRideQ8Gguf {
                m: 80,
                s_sh: 8,
                x_row_div: 1,
                pad_off: 90,
                sh_n: 2048,
                ..
            }
        )));
    }

    #[test]
    fn fuse_hc_combine_mix_fuses_two_and_single_proj() {
        let sched = vec![
            Step::Qwen4HcCombineRmsNorm {
                res_off: 100,
                y_off: 200,
                inject_off: 300,
                gamma_off: 400,
                combine_out_off: 500,
                norm_out_off: 600,
                s: 1,
                hc: 4,
                d: 2048,
                inv_hc: 0.25,
                eps: 1e-6,
            },
            Step::DequantMatmulGgufMulti {
                m: 1,
                k: 8192,
                scheme_id: 20,
                mode: 0,
                n_projs: 2,
                ns: [256, 4, 0],
                x_byte_off: 600 * 4,
                w_byte_offs: [1_000_000, 2_000_000, 0],
                out_byte_offs: [700 * 4, 800 * 4, 0],
                silu_scale0_bits: 0.25f32.to_bits(),
            },
            Step::Qwen4HcCombineRmsNorm {
                res_off: 1100,
                y_off: 1200,
                inject_off: 1300,
                gamma_off: 1400,
                combine_out_off: 1500,
                norm_out_off: 1600,
                s: 1,
                hc: 4,
                d: 2048,
                inv_hc: 0.25,
                eps: 1e-6,
            },
            Step::DequantMatmulGgufMulti {
                m: 1,
                k: 8192,
                scheme_id: 20,
                mode: 0,
                n_projs: 1,
                ns: [256, 0, 0],
                x_byte_off: 1600 * 4,
                w_byte_offs: [3_000_000, 0, 0],
                out_byte_offs: [1700 * 4, 0, 0],
                silu_scale0_bits: 0.25f32.to_bits(),
            },
        ];
        let fused = fuse_hc_combine_mix_pass(sched);
        assert_eq!(fused.len(), 2);
        assert!(matches!(
            fused[0],
            Step::Qwen4HcCombineRmsNormMixQ8Gguf {
                n0: 256,
                n1: 4,
                out0_off: 700,
                out1_off: 800,
                ..
            }
        ));
        assert!(matches!(
            fused[1],
            Step::Qwen4HcCombineRmsNormMixQ8Gguf {
                n0: 256,
                n1: 0,
                out0_off: 1700,
                out1_off: 0,
                ..
            }
        ));
    }
}
