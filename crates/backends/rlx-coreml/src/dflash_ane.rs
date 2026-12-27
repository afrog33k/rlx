// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Experimental real-weight DFlash2 drafter compiler & reference runner for Raw ANE.
// Loads Qwen4-35B-A3B DFlash2 BF16 safetensors weights with zero extra crate
// dependencies, quantizes linears to per-channel INT8 (`constexpr_blockwise_shift_scale`)
// or FP16, builds the 5-layer MIL 1.3 program, and provides an exact FP32 CPU reference.

use std::collections::HashMap;
use std::path::Path;

use half::f16;

use crate::raw_ane::{MilProgramBuilder, bf16_to_f32};
use crate::{CoremlError, Result};

pub const FEAT_SCALE: f32 = 0.125;
const RESID_SCALE: f32 = 256.0;

#[derive(Debug, Clone)]
pub struct SafetensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafetensorsFile {
    data: Vec<u8>,
    payload_offset: usize,
    pub tensors: HashMap<String, SafetensorMeta>,
}

enum JsonVal {
    Obj(Vec<(String, JsonVal)>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(u64),
    Other,
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn expect(&mut self, ch: u8) -> Result<()> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != ch {
            return Err(CoremlError::Runtime(format!(
                "safetensors JSON parse error at {}: expected '{}'",
                self.pos, ch as char
            )));
        }
        self.pos += 1;
        Ok(())
    }

    fn parse_str(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    break;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 <= self.bytes.len() {
                            if let Ok(hex_str) = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]) {
                                if let Ok(cp) = u32::from_str_radix(hex_str, 16) {
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                }
                            }
                            self.pos += 4;
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                out.push(b as char);
            }
        }
        Err(CoremlError::Runtime("unterminated JSON string".into()))
    }

    fn parse_val(&mut self) -> Result<JsonVal> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(CoremlError::Runtime("unexpected EOF in JSON".into()));
        }
        match self.bytes[self.pos] {
            b'{' => {
                self.pos += 1;
                let mut entries = Vec::new();
                self.skip_ws();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                loop {
                    let k = self.parse_str()?;
                    self.expect(b':')?;
                    let v = self.parse_val()?;
                    entries.push((k, v));
                    self.skip_ws();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    } else {
                        self.expect(b'}')?;
                        break;
                    }
                }
                Ok(JsonVal::Obj(entries))
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                loop {
                    items.push(self.parse_val()?);
                    self.skip_ws();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    } else {
                        self.expect(b']')?;
                        break;
                    }
                }
                Ok(JsonVal::Arr(items))
            }
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b'0'..=b'9' => {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| CoremlError::Runtime("bad int".into()))?;
                let n: u64 = s
                    .parse()
                    .map_err(|_| CoremlError::Runtime("bad int val".into()))?;
                Ok(JsonVal::Num(n))
            }
            _ => {
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b',' | b'}' | b']')
                {
                    self.pos += 1;
                }
                Ok(JsonVal::Other)
            }
        }
    }
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).map_err(|e| {
            CoremlError::Runtime(format!("failed to read safetensors {}: {e}", path.display()))
        })?;
        if data.len() < 8 {
            return Err(CoremlError::Runtime("safetensors file too short".into()));
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into().expect("8 bytes")) as usize;
        if 8 + header_len > data.len() {
            return Err(CoremlError::Runtime("safetensors header length exceeds file".into()));
        }
        let payload_offset = 8 + header_len;
        let mut parser = JsonParser {
            bytes: &data[8..payload_offset],
            pos: 0,
        };
        let root = parser.parse_val()?;
        let JsonVal::Obj(entries) = root else {
            return Err(CoremlError::Runtime("safetensors root is not JSON object".into()));
        };

        let mut tensors = HashMap::new();
        for (name, val) in entries {
            if name == "__metadata__" {
                continue;
            }
            let JsonVal::Obj(fields) = val else {
                continue;
            };
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offsets = [0usize; 2];
            for (fk, fv) in fields {
                match (fk.as_str(), fv) {
                    ("dtype", JsonVal::Str(s)) => dtype = s,
                    ("shape", JsonVal::Arr(arr)) => {
                        for item in arr {
                            if let JsonVal::Num(n) = item {
                                shape.push(n as usize);
                            }
                        }
                    }
                    ("data_offsets", JsonVal::Arr(arr)) if arr.len() == 2 => {
                        if let (JsonVal::Num(a), JsonVal::Num(b)) = (&arr[0], &arr[1]) {
                            offsets = [*a as usize, *b as usize];
                        }
                    }
                    _ => {}
                }
            }
            tensors.insert(
                name,
                SafetensorMeta {
                    dtype,
                    shape,
                    start: offsets[0],
                    end: offsets[1],
                },
            );
        }

        Ok(Self {
            data,
            payload_offset,
            tensors,
        })
    }

    pub fn meta(&self, name: &str) -> Result<&SafetensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| CoremlError::Runtime(format!("missing tensor '{name}' in safetensors")))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self.meta(name)?;
        let lo = self.payload_offset + m.start;
        let hi = self.payload_offset + m.end;
        if hi > self.data.len() || lo > hi {
            return Err(CoremlError::Runtime(format!("invalid byte range for '{name}'")));
        }
        Ok(&self.data[lo..hi])
    }

    pub fn tensor_slice_bytes(&self, name: &str, elem_off: usize, elem_count: usize) -> Result<&[u8]> {
        let m = self.meta(name)?;
        let esz = match m.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            other => return Err(CoremlError::Runtime(format!("unsupported dtype '{other}'"))),
        };
        let bytes = self.tensor_bytes(name)?;
        let lo = elem_off * esz;
        let hi = lo + elem_count * esz;
        if hi > bytes.len() {
            return Err(CoremlError::Runtime(format!("slice out of bounds on '{name}'")));
        }
        Ok(&bytes[lo..hi])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = self.tensor_bytes(name)?;
        match m.dtype.as_str() {
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            other => Err(CoremlError::Runtime(format!("unsupported dtype '{other}'"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DflashAneConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub ctx_rows: usize,
    pub window: usize,
    pub taps: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub int8: bool,
}

impl Default for DflashAneConfig {
    fn default() -> Self {
        Self {
            hidden: 2048,
            intermediate: 6144,
            layers: 5,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 128,
            block: 8,
            ctx_rows: 8,
            window: 128,
            taps: 5,
            conv_group_size: 16,
            selector_rank: 256,
            eps: 1e-6,
            rope_theta: 1e7,
            int8: true,
        }
    }
}

impl DflashAneConfig {
    pub fn groups(&self) -> usize {
        self.hidden / self.conv_group_size
    }

    pub fn gqa_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    pub fn feat_dim(&self) -> usize {
        self.hidden * self.taps
    }
}

struct LayerVars {
    q: String,
    k: String,
    v: String,
    o: String,
    gate: String,
    up: String,
    down: String,
    akp: String,
    mkp: String,
    in_ln: String,
    post_ln: String,
    qn: String,
    kn: String,
    abase: [[String; 2]; 2],
    mbase: [[String; 2]; 2],
}

pub struct BuiltDflashAne {
    pub mil_text: String,
    pub weight_blob: Vec<u8>,
    pub input_specs: Vec<(String, Vec<usize>)>,
    pub output_specs: Vec<(String, Vec<usize>)>,
}

fn load_linear(
    g: &mut MilProgramBuilder,
    sf: &SafetensorsFile,
    name: &str,
    co: usize,
    ci: usize,
    int8: bool,
) -> Result<String> {
    let m = sf.meta(name)?;
    if m.dtype != "BF16" {
        return Err(CoremlError::Runtime(format!(
            "expected BF16 linear '{name}', got {}",
            m.dtype
        )));
    }
    if m.shape != vec![co, ci] {
        return Err(CoremlError::Runtime(format!(
            "linear '{name}' shape mismatch: expected [{co}, {ci}], got {:?}",
            m.shape
        )));
    }
    let bytes = sf.tensor_bytes(name)?;
    Ok(g.emit_weight_1x1_from_bf16(co, ci, bytes, int8))
}

fn load_vector(
    g: &mut MilProgramBuilder,
    sf: &SafetensorsFile,
    name: &str,
    elem_off: usize,
    dims: &[usize],
) -> Result<String> {
    let count: usize = dims.iter().product();
    let bytes = sf.tensor_slice_bytes(name, elem_off, count)?;
    Ok(g.emit_blob_f16_from_bf16(dims, bytes))
}

fn rms_hidden(g: &mut MilProgramBuilder, x: &str, w: &str, h: usize, seq: usize, eps: f32) -> String {
    let sh = [1, h, 1, seq];
    let r_sh = [1, 1, 1, seq];
    let ax = g.unary_shaped("abs", x, &sh);
    let m0 = g.reduce_shaped("reduce_max", &ax, &[1], &r_sh);
    let m = g.binary_scalar_f16("maximum", &m0, 1e-3, &r_sh);
    let xs = g.binary_shaped("real_div", x, &m, &sh);
    let xs2 = g.binary_shaped("mul", &xs, &xs, &sh);
    let mean_xs2 = g.reduce_shaped("reduce_mean", &xs2, &[1], &r_sh);
    let m2 = g.binary_shaped("mul", &m, &m, &r_sh);
    let eps_v = g.emit_const_f16_vals(&[1, 1, 1, 1], &[eps]);
    let e_m2 = g.binary_shaped("real_div", &eps_v, &m2, &r_sh);
    let ms = g.binary_shaped("add", &mean_xs2, &e_m2, &r_sh);
    let inv = g.rsqrt_shaped(&ms, 0.0, &r_sh);
    let normed = g.binary_shaped("mul", &xs, &inv, &sh);
    g.binary_shaped("mul", &normed, w, &sh)
}

fn rms_last(
    g: &mut MilProgramBuilder,
    x: &str,
    w: &str,
    heads: usize,
    rows: usize,
    hd: usize,
    eps: f32,
) -> String {
    let sh = [heads, rows, hd];
    let r_sh = [heads, rows, 1];
    let x2 = g.binary_shaped("mul", x, x, &sh);
    let ms = g.reduce_shaped("reduce_mean", &x2, &[-1], &r_sh);
    let inv = g.rsqrt_shaped(&ms, eps, &r_sh);
    let normed = g.binary_shaped("mul", x, &inv, &sh);
    g.binary_shaped("mul", &normed, w, &sh)
}

fn to_heads(g: &mut MilProgramBuilder, x: &str, n: usize, hd: usize, rows: usize) -> String {
    let r = g.reshape_shaped(x, &[n, hd, rows]);
    g.transpose_shaped(&r, &[0, 2, 1], &[n, rows, hd])
}

fn neox_rope(
    g: &mut MilProgramBuilder,
    t: &str,
    cos: &str,
    sin: &str,
    heads: usize,
    rows: usize,
    hd: usize,
) -> String {
    let half = hd / 2;
    let half_sh = [heads, rows, half];
    let full_sh = [heads, rows, hd];
    let lo = g.slice_by_index(t, &[0, 0, 0], &[heads as i32, rows as i32, half as i32], &half_sh);
    let hi = g.slice_by_index(
        t,
        &[0, 0, half as i32],
        &[heads as i32, rows as i32, hd as i32],
        &half_sh,
    );
    let neg_hi = g.binary_scalar_f16("mul", &hi, -1.0, &half_sh);
    let rh = g.concat_shaped(&[&neg_hi, &lo], 2, &full_sh);
    let tc = g.binary_shaped("mul", t, cos, &full_sh);
    let rs = g.binary_shaped("mul", &rh, sin, &full_sh);
    g.binary_shaped("add", &tc, &rs, &full_sh)
}

fn tsilu(g: &mut MilProgramBuilder, x: &str, sh: &[usize]) -> String {
    let h = g.binary_scalar_f16("mul", x, 0.5, sh);
    let th = g.unary_shaped("tanh", &h, sh);
    let p1 = g.binary_scalar_f16("add", &th, 1.0, sh);
    g.binary_shaped("mul", &h, &p1, sh)
}

fn emit_gconv(
    g: &mut MilProgramBuilder,
    cfg: &DflashAneConfig,
    u: &str,
    dyn_v: &str,
    half: usize,
    base0: &str,
    base1: &str,
    shift_const: &str,
    seq: usize,
) -> String {
    let groups = cfg.groups();
    let cg = cfg.conv_group_size;
    let g_sh = [groups, cg, seq];
    let d4 = g.reshape_shaped(dyn_v, &[4, groups, seq]);
    let ug = g.reshape_shaped(u, &g_sh);
    let prev = g.matmul_shaped(&ug, shift_const, false, false, &g_sh);

    let slice0 = g.slice_by_index(
        &d4,
        &[(half * 2) as i32, 0, 0],
        &[(half * 2 + 1) as i32, groups as i32, seq as i32],
        &[1, groups, seq],
    );
    let coef0 = g.reshape_shaped(&slice0, &[groups, 1, seq]);
    let k0 = g.binary_shaped("add", &coef0, base0, &g_sh);
    let term0 = g.binary_shaped("mul", &k0, &ug, &g_sh);

    let slice1 = g.slice_by_index(
        &d4,
        &[(half * 2 + 1) as i32, 0, 0],
        &[(half * 2 + 2) as i32, groups as i32, seq as i32],
        &[1, groups, seq],
    );
    let coef1 = g.reshape_shaped(&slice1, &[groups, 1, seq]);
    let k1 = g.binary_shaped("add", &coef1, base1, &g_sh);
    let term1 = g.binary_shaped("mul", &k1, &prev, &g_sh);

    let sum = g.binary_shaped("add", &term0, &term1, &g_sh);
    g.reshape_shaped(&sum, &[1, cfg.hidden, 1, seq])
}

pub fn build_real_dflash2_ane_mil(
    sf: &SafetensorsFile,
    cfg: &DflashAneConfig,
) -> Result<BuiltDflashAne> {
    let h = cfg.hidden;
    let ffn = cfg.intermediate;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let grp = cfg.gqa_group();
    let groups = cfg.groups();
    let cg = cfg.conv_group_size;
    let t = cfg.block;
    let r = cfg.ctx_rows;
    let w = cfg.window;
    let cols = w + r + t;
    let feat_dim = cfg.feat_dim();

    let mut input_specs: Vec<(String, Vec<usize>)> = vec![
        ("feat".into(), vec![1, feat_dim, 1, r]),
        ("ctx_cos".into(), vec![r, hd]),
        ("ctx_sin".into(), vec![r, hd]),
        ("x".into(), vec![1, h, 1, t]),
        ("q_cos".into(), vec![t, hd]),
        ("q_sin".into(), vec![t, hd]),
        ("mask".into(), vec![t, cols]),
    ];
    for li in 0..cfg.layers {
        input_specs.push((format!("kc{li}"), vec![nkv, w, hd]));
        input_specs.push((format!("vc{li}"), vec![nkv, w, hd]));
    }
    let in_refs: Vec<(&str, &[usize])> = input_specs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();

    let mut g = MilProgramBuilder::new_multi("main", &in_refs, 256 * 1024 * 1024);

    let fc = load_linear(&mut g, sf, "fc.weight", h, feat_dim, cfg.int8)?;
    let hidden_norm = load_vector(&mut g, sf, "hidden_norm.weight", 0, &[1, h, 1, 1])?;
    let norm = load_vector(&mut g, sf, "norm.weight", 0, &[1, h, 1, 1])?;
    let sel = load_linear(
        &mut g,
        sf,
        "candidate_selector.hidden_projection.weight",
        cfg.selector_rank,
        h,
        cfg.int8,
    )?;

    let mut lw = Vec::with_capacity(cfg.layers);
    for li in 0..cfg.layers {
        let q = load_linear(&mut g, sf, &format!("layers.{li}.self_attn.q_proj.weight"), nh * hd, h, cfg.int8)?;
        let k = load_linear(&mut g, sf, &format!("layers.{li}.self_attn.k_proj.weight"), nkv * hd, h, cfg.int8)?;
        let v = load_linear(&mut g, sf, &format!("layers.{li}.self_attn.v_proj.weight"), nkv * hd, h, cfg.int8)?;
        let o = load_linear(&mut g, sf, &format!("layers.{li}.self_attn.o_proj.weight"), h, nh * hd, cfg.int8)?;
        let gate = load_linear(&mut g, sf, &format!("layers.{li}.mlp.gate_proj.weight"), ffn, h, cfg.int8)?;
        let up = load_linear(&mut g, sf, &format!("layers.{li}.mlp.up_proj.weight"), ffn, h, cfg.int8)?;
        let down = load_linear(&mut g, sf, &format!("layers.{li}.mlp.down_proj.weight"), h, ffn, cfg.int8)?;
        let akp = load_linear(&mut g, sf, &format!("layers.{li}.attention_conv.kernel_projection.weight"), 4 * groups, h, cfg.int8)?;
        let mkp = load_linear(&mut g, sf, &format!("layers.{li}.mlp_conv.kernel_projection.weight"), 4 * groups, h, cfg.int8)?;
        let in_ln = load_vector(&mut g, sf, &format!("layers.{li}.input_layernorm.weight"), 0, &[1, h, 1, 1])?;
        let post_ln = load_vector(&mut g, sf, &format!("layers.{li}.post_attention_layernorm.weight"), 0, &[1, h, 1, 1])?;
        let qn = load_vector(&mut g, sf, &format!("layers.{li}.self_attn.q_norm.weight"), 0, &[hd])?;
        let kn = load_vector(&mut g, sf, &format!("layers.{li}.self_attn.k_norm.weight"), 0, &[hd])?;

        let ab00 = load_vector(&mut g, sf, &format!("layers.{li}.attention_conv.base_kernel"), 0, &[groups, cg, 1])?;
        let ab01 = load_vector(&mut g, sf, &format!("layers.{li}.attention_conv.base_kernel"), h, &[groups, cg, 1])?;
        let ab10 = load_vector(&mut g, sf, &format!("layers.{li}.attention_conv.base_kernel"), 2 * h, &[groups, cg, 1])?;
        let ab11 = load_vector(&mut g, sf, &format!("layers.{li}.attention_conv.base_kernel"), 3 * h, &[groups, cg, 1])?;

        let mb00 = load_vector(&mut g, sf, &format!("layers.{li}.mlp_conv.base_kernel"), 0, &[groups, cg, 1])?;
        let mb01 = load_vector(&mut g, sf, &format!("layers.{li}.mlp_conv.base_kernel"), h, &[groups, cg, 1])?;
        let mb10 = load_vector(&mut g, sf, &format!("layers.{li}.mlp_conv.base_kernel"), 2 * h, &[groups, cg, 1])?;
        let mb11 = load_vector(&mut g, sf, &format!("layers.{li}.mlp_conv.base_kernel"), 3 * h, &[groups, cg, 1])?;

        lw.push(LayerVars {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            akp,
            mkp,
            in_ln,
            post_ln,
            qn,
            kn,
            abase: [[ab00, ab01], [ab10, ab11]],
            mbase: [[mb00, mb01], [mb10, mb11]],
        });
    }

    let mut shift_vals = vec![0.0f32; t * t];
    for step in 1..t {
        shift_vals[(step - 1) * t + step] = 1.0;
    }
    let shift_const = g.emit_const_f16_vals(&[t, t], &shift_vals);

    // Context ingest: fc(feat) -> rmsHidden -> per-layer K_new, V_new
    let fc_out = g.conv1x1("feat", &fc, h, r);
    let fused = rms_hidden(&mut g, &fc_out, &hidden_norm, h, r, cfg.eps);
    let mut kx_vars = Vec::with_capacity(cfg.layers);
    let mut vx_vars = Vec::with_capacity(cfg.layers);
    for l in &lw {
        let k_lin = g.conv1x1(&fused, &l.k, nkv * hd, r);
        let k_heads = to_heads(&mut g, &k_lin, nkv, hd, r);
        let k_normed = rms_last(&mut g, &k_heads, &l.kn, nkv, r, hd, cfg.eps);
        let k_rope = neox_rope(&mut g, &k_normed, "ctx_cos", "ctx_sin", nkv, r, hd);
        kx_vars.push(k_rope);

        let v_lin = g.conv1x1(&fused, &l.v, nkv * hd, r);
        let v_heads = to_heads(&mut g, &v_lin, nkv, hd, r);
        vx_vars.push(v_heads);
    }

    let scale_attn = 1.0f32 / (hd as f32).sqrt();
    let mut x = "x".to_string();

    for (li, l) in lw.iter().enumerate() {
        let kc = format!("kc{li}");
        let vc = format!("vc{li}");
        let kx = &kx_vars[li];
        let vx = &vx_vars[li];

        let n = rms_hidden(&mut g, &x, &l.in_ln, h, t, cfg.eps);
        if li == 0 {
            x = g.binary_scalar_f16("mul", &x, 1.0 / RESID_SCALE, &[1, h, 1, t]);
        }

        let dyn_a = g.conv1x1(&n, &l.akp, 4 * groups, t);
        let a = emit_gconv(
            &mut g,
            cfg,
            &n,
            &dyn_a,
            0,
            &l.abase[0][0],
            &l.abase[0][1],
            &shift_const,
            t,
        );

        let q_lin = g.conv1x1(&a, &l.q, nh * hd, t);
        let q_h = to_heads(&mut g, &q_lin, nh, hd, t);
        let q_n = rms_last(&mut g, &q_h, &l.qn, nh, t, hd, cfg.eps);
        let q = neox_rope(&mut g, &q_n, "q_cos", "q_sin", nh, t, hd);

        let kb_lin = g.conv1x1(&a, &l.k, nkv * hd, t);
        let kb_h = to_heads(&mut g, &kb_lin, nkv, hd, t);
        let kb_n = rms_last(&mut g, &kb_h, &l.kn, nkv, t, hd, cfg.eps);
        let kb = neox_rope(&mut g, &kb_n, "q_cos", "q_sin", nkv, t, hd);

        let vb_lin = g.conv1x1(&a, &l.v, nkv * hd, t);
        let vb = to_heads(&mut g, &vb_lin, nkv, hd, t);

        let qg = g.reshape_shaped(&q, &[nkv, grp * t, hd]);
        let sc0 = g.matmul_shaped(&qg, &kc, false, true, &[nkv, grp * t, w]);
        let sc1 = g.matmul_shaped(&qg, kx, false, true, &[nkv, grp * t, r]);
        let sc2 = g.matmul_shaped(&qg, &kb, false, true, &[nkv, grp * t, t]);
        let sc_cat = g.concat_shaped(&[&sc0, &sc1, &sc2], 2, &[nkv, grp * t, cols]);
        let sc_scaled = g.binary_scalar_f16("mul", &sc_cat, scale_attn, &[nkv, grp * t, cols]);

        let s4 = g.reshape_shaped(&sc_scaled, &[nkv, grp, t, cols]);
        let masked = g.binary_shaped("add", &s4, "mask", &[nkv, grp, t, cols]);
        let probs4 = g.softmax_shaped(&masked, -1, &[nkv, grp, t, cols]);
        let pr = g.reshape_shaped(&probs4, &[nkv, grp * t, cols]);

        let p0 = g.slice_by_index(&pr, &[0, 0, 0], &[nkv as i32, (grp * t) as i32, w as i32], &[nkv, grp * t, w]);
        let p1 = g.slice_by_index(&pr, &[0, 0, w as i32], &[nkv as i32, (grp * t) as i32, (w + r) as i32], &[nkv, grp * t, r]);
        let p2 = g.slice_by_index(&pr, &[0, 0, (w + r) as i32], &[nkv as i32, (grp * t) as i32, cols as i32], &[nkv, grp * t, t]);

        let o0 = g.matmul_shaped(&p0, &vc, false, false, &[nkv, grp * t, hd]);
        let o1 = g.matmul_shaped(&p1, vx, false, false, &[nkv, grp * t, hd]);
        let o2 = g.matmul_shaped(&p2, &vb, false, false, &[nkv, grp * t, hd]);
        let o01 = g.binary_shaped("add", &o0, &o1, &[nkv, grp * t, hd]);
        let o_acc = g.binary_shaped("add", &o01, &o2, &[nkv, grp * t, hd]);

        let o_h = g.reshape_shaped(&o_acc, &[nh, t, hd]);
        let o_t = g.transpose_shaped(&o_h, &[0, 2, 1], &[nh, hd, t]);
        let o_flat = g.reshape_shaped(&o_t, &[1, nh * hd, 1, t]);
        let o_scaled = g.binary_scalar_f16("mul", &o_flat, 1.0 / RESID_SCALE, &[1, nh * hd, 1, t]);
        let o_proj = g.conv1x1(&o_scaled, &l.o, h, t);
        let o_conv = emit_gconv(
            &mut g,
            cfg,
            &o_proj,
            &dyn_a,
            1,
            &l.abase[1][0],
            &l.abase[1][1],
            &shift_const,
            t,
        );
        x = g.binary_shaped("add", &x, &o_conv, &[1, h, 1, t]);

        let post_n = rms_hidden(&mut g, &x, &l.post_ln, h, t, cfg.eps);
        let dyn_m = g.conv1x1(&post_n, &l.mkp, 4 * groups, t);
        let m = emit_gconv(
            &mut g,
            cfg,
            &post_n,
            &dyn_m,
            0,
            &l.mbase[0][0],
            &l.mbase[0][1],
            &shift_const,
            t,
        );
        let gate = g.conv1x1(&m, &l.gate, ffn, t);
        let up = g.conv1x1(&m, &l.up, ffn, t);
        let gate_act = tsilu(&mut g, &gate, &[1, ffn, 1, t]);
        let swi = g.binary_shaped("mul", &gate_act, &up, &[1, ffn, 1, t]);
        let swi_scaled = g.binary_scalar_f16("mul", &swi, 1.0 / RESID_SCALE, &[1, ffn, 1, t]);
        let down = g.conv1x1(&swi_scaled, &l.down, h, t);
        let m_conv = emit_gconv(
            &mut g,
            cfg,
            &down,
            &dyn_m,
            1,
            &l.mbase[1][0],
            &l.mbase[1][1],
            &shift_const,
            t,
        );
        x = g.binary_shaped("add", &x, &m_conv, &[1, h, 1, t]);
    }

    let hidden_out = rms_hidden(&mut g, &x, &norm, h, t, cfg.eps);
    let hp_lin = g.conv1x1(&hidden_out, &sel, cfg.selector_rank, t);

    let mut output_specs: Vec<(String, Vec<usize>)> = Vec::new();
    let mut out_names: Vec<String> = Vec::new();
    for li in 0..cfg.layers {
        let kn = format!("k_new{li}");
        let vn = format!("v_new{li}");
        g.identity_named(&kx_vars[li], &kn, &[nkv, r, hd]);
        g.identity_named(&vx_vars[li], &vn, &[nkv, r, hd]);
        output_specs.push((kn.clone(), vec![nkv, r, hd]));
        output_specs.push((vn.clone(), vec![nkv, r, hd]));
        out_names.push(kn);
        out_names.push(vn);
    }
    g.identity_named(&hp_lin, "hp", &[1, cfg.selector_rank, 1, t]);
    g.identity_named(&hidden_out, "hidden", &[1, h, 1, t]);
    output_specs.push(("hp".into(), vec![1, cfg.selector_rank, 1, t]));
    output_specs.push(("hidden".into(), vec![1, h, 1, t]));
    out_names.push("hp".into());
    out_names.push("hidden".into());

    let out_refs: Vec<&str> = out_names.iter().map(|s| s.as_str()).collect();
    let (mil_text, weight_blob) = g.finish_multi(&out_refs);

    Ok(BuiltDflashAne {
        mil_text,
        weight_blob,
        input_specs,
        output_specs,
    })
}

pub struct DflashTestInputs {
    pub feat: Vec<f32>,
    pub ctx_cos: Vec<f32>,
    pub ctx_sin: Vec<f32>,
    pub x: Vec<f32>,
    pub q_cos: Vec<f32>,
    pub q_sin: Vec<f32>,
    pub mask: Vec<f32>,
    pub kc: Vec<Vec<f32>>,
    pub vc: Vec<Vec<f32>>,
}

fn fill_rope_table(pos_start: usize, count: usize, hd: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let mut cos = vec![0.0f32; count * hd];
    let mut sin = vec![0.0f32; count * hd];
    for r in 0..count {
        let pos = (pos_start + r) as f64;
        for j in 0..half {
            let freq = pos / theta.powf((2 * j) as f64 / hd as f64);
            let c = freq.cos() as f32;
            let s = freq.sin() as f32;
            cos[r * hd + j] = c;
            cos[r * hd + half + j] = c;
            sin[r * hd + j] = s;
            sin[r * hd + half + j] = s;
        }
    }
    (cos, sin)
}

pub fn make_deterministic_inputs(cfg: &DflashAneConfig) -> DflashTestInputs {
    let h = cfg.hidden;
    let hd = cfg.head_dim;
    let r = cfg.ctx_rows;
    let t = cfg.block;
    let w = cfg.window;
    let nkv = cfg.n_kv_heads;
    let cols = w + r + t;

    let pseudo = |idx: usize, salt: u32, amp: f32| -> f32 {
        let v = (idx as u32).wrapping_mul(2654435761) ^ salt.wrapping_mul(2246822519);
        let u = ((v >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5;
        u * amp
    };

    let feat_dim = cfg.feat_dim();
    let mut feat = vec![0.0f32; feat_dim * r];
    for c in 0..feat_dim {
        for pos in 0..r {
            // Host multiplies raw hidden taps by FEAT_SCALE = 0.125 identically for ANE & CPU
            feat[c * r + pos] = pseudo(c * r + pos, 11, 2.0) * FEAT_SCALE;
        }
    }
    let (ctx_cos, ctx_sin) = fill_rope_table(64, r, hd, cfg.rope_theta);
    let mut x = vec![0.0f32; h * t];
    for c in 0..h {
        for pos in 0..t {
            x[c * t + pos] = pseudo(c * t + pos, 23, 1.5);
        }
    }
    let (q_cos, q_sin) = fill_rope_table(64 + r, t, hd, cfg.rope_theta);

    let mut mask = vec![-1e4f32; t * cols];
    for q in 0..t {
        // Active ring slots [w - 32 .. w], all new ctx rows [w .. w + r], and current block [w + r .. cols]
        for k in (w.saturating_sub(32))..cols {
            mask[q * cols + k] = 0.0;
        }
    }

    let mut kc = Vec::with_capacity(cfg.layers);
    let mut vc = Vec::with_capacity(cfg.layers);
    for li in 0..cfg.layers {
        let mut k_buf = vec![0.0f32; nkv * w * hd];
        let mut v_buf = vec![0.0f32; nkv * w * hd];
        for slot in w.saturating_sub(32)..w {
            for h_idx in 0..nkv {
                for d in 0..hd {
                    let off = (h_idx * w + slot) * hd + d;
                    k_buf[off] = pseudo(off, (100 + li * 2) as u32, 0.8);
                    v_buf[off] = pseudo(off, (101 + li * 2) as u32, 0.8);
                }
            }
        }
        kc.push(k_buf);
        vc.push(v_buf);
    }

    DflashTestInputs {
        feat,
        ctx_cos,
        ctx_sin,
        x,
        q_cos,
        q_sin,
        mask,
        kc,
        vc,
    }
}

pub struct CpuRefOutputs {
    pub hidden: Vec<f32>,
    pub hp: Vec<f32>,
    pub k_new0: Vec<f32>,
}

fn cpu_linear_c_seq(x: &[f32], ci: usize, seq: usize, w: &[f32], co: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; co * seq];
    for o in 0..co {
        let w_row = &w[o * ci..(o + 1) * ci];
        for s in 0..seq {
            let mut acc = 0.0f32;
            for i in 0..ci {
                acc += w_row[i] * x[i * seq + s];
            }
            out[o * seq + s] = acc;
        }
    }
    out
}

fn cpu_rms_hidden(x: &[f32], w: &[f32], h: usize, seq: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; h * seq];
    for s in 0..seq {
        let mut ss = 0.0f32;
        for c in 0..h {
            let v = x[c * seq + s];
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / h as f32 + eps).sqrt();
        for c in 0..h {
            out[c * seq + s] = x[c * seq + s] * inv * w[c];
        }
    }
    out
}

fn cpu_to_heads_and_norm_rope(
    x_c_seq: &[f32],
    n: usize,
    hd: usize,
    seq: usize,
    norm_w: Option<&[f32]>,
    cos_sin: Option<(&[f32], &[f32])>,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n * seq * hd];
    let half = hd / 2;
    for h_idx in 0..n {
        for s in 0..seq {
            let base = (h_idx * seq + s) * hd;
            let mut tmp = vec![0.0f32; hd];
            let mut ss = 0.0f32;
            for d in 0..hd {
                let v = x_c_seq[(h_idx * hd + d) * seq + s];
                tmp[d] = v;
                ss += v * v;
            }
            if let Some(nw) = norm_w {
                let inv = 1.0f32 / (ss / hd as f32 + eps).sqrt();
                for d in 0..hd {
                    tmp[d] = tmp[d] * inv * nw[d];
                }
            }
            if let Some((cos, sin)) = cos_sin {
                let r_off = s * hd;
                for d in 0..half {
                    let lo = tmp[d];
                    let hi = tmp[d + half];
                    out[base + d] = lo * cos[r_off + d] + (-hi) * sin[r_off + d];
                    out[base + half + d] = hi * cos[r_off + half + d] + lo * sin[r_off + half + d];
                }
            } else {
                out[base..base + hd].copy_from_slice(&tmp);
            }
        }
    }
    out
}

fn cpu_gconv(
    cfg: &DflashAneConfig,
    u: &[f32],
    dyn_v: &[f32],
    half: usize,
    base0: &[f32],
    base1: &[f32],
    seq: usize,
) -> Vec<f32> {
    let groups = cfg.groups();
    let cg = cfg.conv_group_size;
    let mut out = vec![0.0f32; cfg.hidden * seq];
    for g in 0..groups {
        for s in 0..seq {
            let d0 = dyn_v[((half * 2) * groups + g) * seq + s];
            let d1 = dyn_v[((half * 2 + 1) * groups + g) * seq + s];
            for c_in_g in 0..cg {
                let ch = g * cg + c_in_g;
                let k0 = base0[ch] + d0;
                let k1 = base1[ch] + d1;
                let u_cur = u[ch * seq + s];
                let u_prev = if s > 0 { u[ch * seq + (s - 1)] } else { 0.0 };
                out[ch * seq + s] = k0 * u_cur + k1 * u_prev;
            }
        }
    }
    out
}

pub fn run_real_dflash2_cpu_ref(
    sf: &SafetensorsFile,
    cfg: &DflashAneConfig,
    inp: &DflashTestInputs,
) -> Result<CpuRefOutputs> {
    let h = cfg.hidden;
    let ffn = cfg.intermediate;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let grp = cfg.gqa_group();
    let groups = cfg.groups();
    let t = cfg.block;
    let r = cfg.ctx_rows;
    let w = cfg.window;
    let cols = w + r + t;

    let fc_w = sf.tensor_f32("fc.weight")?;
    let hidden_norm_w = sf.tensor_f32("hidden_norm.weight")?;
    let norm_w = sf.tensor_f32("norm.weight")?;
    let sel_w = sf.tensor_f32("candidate_selector.hidden_projection.weight")?;

    let fc_out = cpu_linear_c_seq(&inp.feat, cfg.feat_dim(), r, &fc_w, h);
    let fused = cpu_rms_hidden(&fc_out, &hidden_norm_w, h, r, cfg.eps);

    let mut x = inp.x.clone();
    let mut k_new0 = Vec::new();
    let scale = 1.0f32 / (hd as f32).sqrt();

    for li in 0..cfg.layers {
        let k_w = sf.tensor_f32(&format!("layers.{li}.self_attn.k_proj.weight"))?;
        let v_w = sf.tensor_f32(&format!("layers.{li}.self_attn.v_proj.weight"))?;
        let q_w = sf.tensor_f32(&format!("layers.{li}.self_attn.q_proj.weight"))?;
        let o_w = sf.tensor_f32(&format!("layers.{li}.self_attn.o_proj.weight"))?;
        let qn_w = sf.tensor_f32(&format!("layers.{li}.self_attn.q_norm.weight"))?;
        let kn_w = sf.tensor_f32(&format!("layers.{li}.self_attn.k_norm.weight"))?;
        let in_ln_w = sf.tensor_f32(&format!("layers.{li}.input_layernorm.weight"))?;
        let post_ln_w = sf.tensor_f32(&format!("layers.{li}.post_attention_layernorm.weight"))?;
        let akp_w = sf.tensor_f32(&format!("layers.{li}.attention_conv.kernel_projection.weight"))?;
        let mkp_w = sf.tensor_f32(&format!("layers.{li}.mlp_conv.kernel_projection.weight"))?;
        let abase = sf.tensor_f32(&format!("layers.{li}.attention_conv.base_kernel"))?;
        let mbase = sf.tensor_f32(&format!("layers.{li}.mlp_conv.base_kernel"))?;
        let gate_w = sf.tensor_f32(&format!("layers.{li}.mlp.gate_proj.weight"))?;
        let up_w = sf.tensor_f32(&format!("layers.{li}.mlp.up_proj.weight"))?;
        let down_w = sf.tensor_f32(&format!("layers.{li}.mlp.down_proj.weight"))?;

        let kx = cpu_to_heads_and_norm_rope(
            &cpu_linear_c_seq(&fused, h, r, &k_w, nkv * hd),
            nkv,
            hd,
            r,
            Some(&kn_w),
            Some((&inp.ctx_cos, &inp.ctx_sin)),
            cfg.eps,
        );
        let vx = cpu_to_heads_and_norm_rope(
            &cpu_linear_c_seq(&fused, h, r, &v_w, nkv * hd),
            nkv,
            hd,
            r,
            None,
            None,
            cfg.eps,
        );
        if li == 0 {
            k_new0 = kx.clone();
        }

        let n = cpu_rms_hidden(&x, &in_ln_w, h, t, cfg.eps);
        let dyn_a = cpu_linear_c_seq(&n, h, t, &akp_w, 4 * groups);
        let a = cpu_gconv(cfg, &n, &dyn_a, 0, &abase[0..h], &abase[h..2 * h], t);

        let q = cpu_to_heads_and_norm_rope(
            &cpu_linear_c_seq(&a, h, t, &q_w, nh * hd),
            nh,
            hd,
            t,
            Some(&qn_w),
            Some((&inp.q_cos, &inp.q_sin)),
            cfg.eps,
        );
        let kb = cpu_to_heads_and_norm_rope(
            &cpu_linear_c_seq(&a, h, t, &k_w, nkv * hd),
            nkv,
            hd,
            t,
            Some(&kn_w),
            Some((&inp.q_cos, &inp.q_sin)),
            cfg.eps,
        );
        let vb = cpu_to_heads_and_norm_rope(
            &cpu_linear_c_seq(&a, h, t, &v_w, nkv * hd),
            nkv,
            hd,
            t,
            None,
            None,
            cfg.eps,
        );

        let mut attn_flat = vec![0.0f32; nh * hd * t];
        for h_idx in 0..nh {
            let kvh = h_idx / grp;
            for q_s in 0..t {
                let mut scores = vec![0.0f32; cols];
                let mut max_s = f32::NEG_INFINITY;
                for k_s in 0..cols {
                    let (k_src, k_off) = if k_s < w {
                        (&inp.kc[li][..], (kvh * w + k_s) * hd)
                    } else if k_s < w + r {
                        (&kx[..], (kvh * r + (k_s - w)) * hd)
                    } else {
                        (&kb[..], (kvh * t + (k_s - w - r)) * hd)
                    };
                    let mut dot = 0.0f32;
                    let q_off = (h_idx * t + q_s) * hd;
                    for d in 0..hd {
                        dot += q[q_off + d] * k_src[k_off + d];
                    }
                    let sc = dot * scale + inp.mask[q_s * cols + k_s];
                    scores[k_s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for k_s in 0..cols {
                        let (v_src, v_off) = if k_s < w {
                            (&inp.vc[li][..], (kvh * w + k_s) * hd)
                        } else if k_s < w + r {
                            (&vx[..], (kvh * r + (k_s - w)) * hd)
                        } else {
                            (&vb[..], (kvh * t + (k_s - w - r)) * hd)
                        };
                        acc += (scores[k_s] / denom) * v_src[v_off + d];
                    }
                    attn_flat[(h_idx * hd + d) * t + q_s] = acc;
                }
            }
        }

        let o_proj = cpu_linear_c_seq(&attn_flat, nh * hd, t, &o_w, h);
        let o_conv = cpu_gconv(cfg, &o_proj, &dyn_a, 1, &abase[2 * h..3 * h], &abase[3 * h..4 * h], t);
        for i in 0..x.len() {
            x[i] += o_conv[i];
        }

        let post_n = cpu_rms_hidden(&x, &post_ln_w, h, t, cfg.eps);
        let dyn_m = cpu_linear_c_seq(&post_n, h, t, &mkp_w, 4 * groups);
        let m = cpu_gconv(cfg, &post_n, &dyn_m, 0, &mbase[0..h], &mbase[h..2 * h], t);
        let gate = cpu_linear_c_seq(&m, h, t, &gate_w, ffn);
        let up = cpu_linear_c_seq(&m, h, t, &up_w, ffn);
        let mut swi = vec![0.0f32; ffn * t];
        for i in 0..swi.len() {
            let g = gate[i];
            let ts = 0.5 * g * ((0.5 * g).tanh() + 1.0);
            swi[i] = ts * up[i];
        }
        let down = cpu_linear_c_seq(&swi, ffn, t, &down_w, h);
        let m_conv = cpu_gconv(cfg, &down, &dyn_m, 1, &mbase[2 * h..3 * h], &mbase[3 * h..4 * h], t);
        for i in 0..x.len() {
            x[i] += m_conv[i];
        }
    }

    let hidden = cpu_rms_hidden(&x, &norm_w, h, t, cfg.eps);
    let hp = cpu_linear_c_seq(&hidden, h, t, &sel_w, cfg.selector_rank);
    Ok(CpuRefOutputs { hidden, hp, k_new0 })
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 0.0 };
    (cos, max_abs)
}
