use gguf::Value;

pub struct TensorSpec {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<u8>,
}

pub fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return value;
    }
    (value + alignment - 1) / alignment * alignment
}

pub fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub fn value_type_id(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

pub fn write_value(out: &mut Vec<u8>, v: &Value) {
    out.extend_from_slice(&value_type_id(v).to_le_bytes());
    write_payload(out, v);
}

pub fn write_payload(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::String(s) => write_str(out, s),
        Value::Array(items) => {
            let elem = items.first().map(value_type_id).unwrap_or(4);
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_payload(out, item);
            }
        }
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

pub fn gguf_bytes(kv: &[(&str, Value)], tensors: &[(&str, &[u64], u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (key, value) in kv {
        write_str(&mut out, key);
        write_value(&mut out, value);
    }
    for (name, dims, ty) in tensors {
        write_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims.iter() {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
    }
    out
}

pub fn gguf_bytes_with_data(
    kv: &[(&str, Value)],
    tensors: &[TensorSpec],
    alignment: u64,
) -> Vec<u8> {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (key, value) in kv {
        write_str(&mut header, key);
        write_value(&mut header, value);
    }

    let mut offsets = Vec::new();
    let mut cursor = 0u64;
    for t in tensors {
        cursor = align_up(cursor, alignment);
        offsets.push(cursor);
        cursor += t.data.len() as u64;
    }

    for (t, off) in tensors.iter().zip(offsets.iter()) {
        write_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ty.to_le_bytes());
        header.extend_from_slice(&off.to_le_bytes());
    }

    let data_start = align_up(header.len() as u64, alignment) as usize;
    let mut out = header;
    out.resize(data_start, 0);
    for (t, off) in tensors.iter().zip(offsets.iter()) {
        let at = data_start + *off as usize;
        if out.len() < at + t.data.len() {
            out.resize(at + t.data.len(), 0);
        }
        out[at..at + t.data.len()].copy_from_slice(&t.data);
    }
    out
}

/// A tiny but structurally complete qwen3 model: 2 layers, hidden 64, 4 q heads,
/// 2 kv heads, head dim 16, ffn 128, vocab 32. All tensors are F32.
/// fill receives the element count of each tensor and returns its raw bytes.
pub fn qwen3_fixture_with(mut fill: impl FnMut(u64) -> Vec<u8>) -> Vec<u8> {
    qwen3_fixture_with_vocab(32, false, &mut fill)
}

/// The same model, with a vocabulary of the given size and, when it is asked
/// for, a byte-level tokenizer in the metadata.
fn qwen3_fixture_with_vocab(
    vocab: u64,
    with_tokenizer: bool,
    fill: &mut dyn FnMut(u64) -> Vec<u8>,
) -> Vec<u8> {
    dense_fixture(vocab, with_tokenizer, "qwen3", &[], fill)
}

/// The same dense model under another architecture name, with the extra
/// metadata keys it is given.
///
/// The architecture decides the rotary convention, so a build that runs both
/// conventions has to be checked against a model of an architecture that uses
/// each of them.
pub fn dense_fixture_seeded(arch: &str, extra: &[(&str, Value)], seed: u32) -> Vec<u8> {
    let mut state = (seed as u64) | 1;
    let mut fill = move |count: u64| {
        let mut out = Vec::with_capacity((count * 4) as usize);
        for _ in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            out.extend_from_slice(&((unit - 0.5) * 0.1).to_le_bytes());
        }
        out
    };
    dense_fixture(32, false, arch, extra, &mut fill)
}

/// The dense fixture itself: `arch` names the architecture, `extra` are the
/// metadata keys it carries on top of the ones every model needs.
fn dense_fixture(
    vocab: u64,
    with_tokenizer: bool,
    arch: &str,
    extra: &[(&str, Value)],
    fill: &mut dyn FnMut(u64) -> Vec<u8>,
) -> Vec<u8> {
    let hidden = 64u64;
    let ffn = 128u64;
    let q_dim = 64u64;
    let kv_dim = 32u64;
    let head_dim = 16u64;

    let kv = vec![
        ("general.architecture", Value::String(arch.to_owned())),
        ("general.alignment", Value::U32(32)),
    ];
    // The keys of an architecture live under its own namespace, so the fixture
    // is written for the architecture it is asked for.
    let namespaced: Vec<(String, Value)> = vec![
        ("block_count".to_owned(), Value::U32(2)),
        ("embedding_length".to_owned(), Value::U32(hidden as u32)),
        ("feed_forward_length".to_owned(), Value::U32(ffn as u32)),
        ("attention.head_count".to_owned(), Value::U32(4)),
        ("attention.head_count_kv".to_owned(), Value::U32(2)),
        (
            "attention.key_length".to_owned(),
            Value::U32(head_dim as u32),
        ),
        (
            "attention.value_length".to_owned(),
            Value::U32(head_dim as u32),
        ),
        (
            "rope.dimension_count".to_owned(),
            Value::U32(head_dim as u32),
        ),
        (
            "attention.layer_norm_rms_epsilon".to_owned(),
            Value::F32(1e-6),
        ),
    ];
    let mut keys: Vec<(String, Value)> = kv
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    keys.extend(
        namespaced
            .into_iter()
            .map(|(suffix, value)| (format!("{arch}.{suffix}"), value)),
    );
    if with_tokenizer {
        keys.push((
            "tokenizer.ggml.model".to_owned(),
            Value::String("gpt2".into()),
        ));
        keys.push((
            "tokenizer.ggml.tokens".to_owned(),
            Value::Array(byte_vocabulary()),
        ));
        keys.push((
            "tokenizer.ggml.token_type".to_owned(),
            Value::Array(vec![Value::I32(1); BYTE_VOCABULARY]),
        ));
        keys.push(("tokenizer.ggml.merges".to_owned(), Value::Array(Vec::new())));
    }
    for (key, value) in extra {
        keys.push(((*key).to_owned(), value.clone()));
    }

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut push = |name: String, dims: Vec<u64>| {
        let count: u64 = dims.iter().product();
        let data = fill(count);
        specs.push(TensorSpec {
            name,
            dims,
            ty: 0,
            data,
        });
    };

    push("token_embd.weight".into(), vec![hidden, vocab]);
    for i in 0..2 {
        push(format!("blk.{i}.attn_norm.weight"), vec![hidden]);
        push(format!("blk.{i}.attn_q.weight"), vec![hidden, q_dim]);
        push(format!("blk.{i}.attn_k.weight"), vec![hidden, kv_dim]);
        push(format!("blk.{i}.attn_v.weight"), vec![hidden, kv_dim]);
        push(format!("blk.{i}.attn_q_norm.weight"), vec![head_dim]);
        push(format!("blk.{i}.attn_k_norm.weight"), vec![head_dim]);
        push(format!("blk.{i}.attn_output.weight"), vec![q_dim, hidden]);
        push(format!("blk.{i}.ffn_norm.weight"), vec![hidden]);
        push(format!("blk.{i}.ffn_gate.weight"), vec![hidden, ffn]);
        push(format!("blk.{i}.ffn_up.weight"), vec![hidden, ffn]);
        push(format!("blk.{i}.ffn_down.weight"), vec![ffn, hidden]);
    }
    push("output_norm.weight".into(), vec![hidden]);
    push("output.weight".into(), vec![hidden, vocab]);

    let kv_ref: Vec<(&str, Value)> = keys.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    gguf_bytes_with_data(&kv_ref, &specs, 32)
}

/// The size of the byte-level vocabulary: one entry per byte.
const BYTE_VOCABULARY: usize = 256;

/// The byte-level vocabulary, in the GPT-2 byte-unicode form the tokenizer
/// uses. A token id is the byte value of the byte it stands for.
fn byte_vocabulary() -> Vec<Value> {
    tokenizer::bytes_to_unicode_table()
        .iter()
        .map(|c| Value::String(c.to_string()))
        .collect()
}

pub fn qwen3_fixture() -> Vec<u8> {
    qwen3_fixture_with(|count| vec![0u8; (count * 4) as usize])
}

pub fn qwen3_fixture_seeded(seed: u32) -> Vec<u8> {
    let mut state = (seed as u64) | 1;
    qwen3_fixture_with(move |count| {
        let mut out = Vec::with_capacity((count * 4) as usize);
        for _ in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            out.extend_from_slice(&((unit - 0.5) * 0.1).to_le_bytes());
        }
        out
    })
}

/// The tiny qwen3 fixture, with a byte-level tokenizer so that a prompt can
/// be encoded. The plain fixture carries no tokenizer metadata, and the
/// tokenizer refuses it.
///
/// The vocabulary holds one entry per byte, so a token id is a byte value and
/// the embedding matrix has one row per byte.
pub fn qwen3_fixture_seeded_with_tokenizer(seed: u32) -> Vec<u8> {
    let mut state = (seed as u64) | 1;
    let mut fill = move |count: u64| {
        let mut out = Vec::with_capacity((count * 4) as usize);
        for _ in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            out.extend_from_slice(&((unit - 0.5) * 0.1).to_le_bytes());
        }
        out
    };
    qwen3_fixture_with_vocab(BYTE_VOCABULARY as u64, true, &mut fill)
}

/// The hidden width of the mixture-of-experts fixture.
pub const MOE_HIDDEN: u64 = 64;
/// The width of one expert feed-forward of the fixture.
pub const MOE_EXPERT_FFN: u64 = 32;
/// How many experts the fixture has.
pub const MOE_EXPERTS: u64 = 4;
/// How many experts one token of the fixture uses.
pub const MOE_EXPERTS_USED: u64 = 2;
/// The vocabulary of the fixture.
pub const MOE_VOCAB: u64 = 32;
/// The architecture string of the fixture.
pub const MOE_ARCH: &str = "qwen3moe";

/// A tiny mixture-of-experts model with a shared expert: 2 layers, hidden 64,
/// 4 query heads, 2 key-value heads, head dim 16, 4 experts of width 32 of
/// which a token uses 2, a shared expert of width 32, vocabulary 32. Every
/// tensor is F32.
pub fn moe_fixture_seeded(seed: u32) -> Vec<u8> {
    moe_fixture(seed, true, 0)
}

/// The same model without the shared expert, so a build can be checked
/// against a model whose every feed-forward weight is routed.
pub fn moe_fixture_seeded_without_shared_expert(seed: u32) -> Vec<u8> {
    moe_fixture(seed, false, 0)
}

/// The same model with the experts that project back down held as Q8_0, so a
/// build is checked against a model whose three expert tensors are not all of
/// one type. A real mixture-of-experts model is quantised this way: the gate
/// and up projections of one quantisation and the down projection of another.
pub fn moe_fixture_seeded_with_quantised_down_experts(seed: u32) -> Vec<u8> {
    moe_fixture(seed, true, 8)
}

/// The same model with the experts 20 times larger, so that what the routed
/// experts contribute is the largest part of the answer rather than a
/// thousandth of it. A mixture of experts computed against the wrong expert's
/// activation cannot hide in a fixture like this one.
pub fn moe_fixture_seeded_with_dominant_experts(seed: u32) -> Vec<u8> {
    moe_fixture_with_expert_scale(seed, true, 0, 20.0)
}

/// The type id of Q8_0, as a GGUF file names it.
const Q8_0: u32 = 8;

/// The bits of an f32 as an f16.
///
/// The fixtures hold small values, so the normal range is all that is needed:
/// a value below the smallest f16 normal is flushed to zero and one above the
/// largest is an infinity. The decoder reads the same bits back, so a fixture
/// and a reader of it cannot disagree.
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    if value == 0.0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent as u16) << 10) | mantissa
}

/// The values of a tensor as Q8_0 blocks: 32 values to a block, each block a
/// scale in f16 followed by 32 signed bytes. The scale is the largest
/// magnitude of the block over 127, which is the quantisation ggml uses.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks(32) {
        let amax = block.iter().fold(0.0f32, |largest, v| largest.max(v.abs()));
        let d = amax / 127.0;
        out.extend_from_slice(&f16_bits(d).to_le_bytes());
        for value in block {
            let q = if d > 0.0 { (value / d).round() } else { 0.0 };
            out.push(q.clamp(-127.0, 127.0) as i8 as u8);
        }
        // A block of the file always holds 32 quants, even when the tensor
        // ends early: the reader walks whole blocks.
        out.resize(out.len() + (32 - block.len()), 0);
    }
    out
}

fn moe_fixture(seed: u32, shared: bool, down_experts_ty: u32) -> Vec<u8> {
    moe_fixture_with_expert_scale(seed, shared, down_experts_ty, 1.0)
}

/// The same model with the three routed-expert tensors scaled.
///
/// A fixture whose experts are small beside the rest of the residual stream
/// cannot tell a right mixture of experts from a wrong one: the difference
/// between the two is far below the tolerance a float comparison needs. A
/// model whose experts carry the answer can.
fn moe_fixture_with_expert_scale(
    seed: u32,
    shared: bool,
    down_experts_ty: u32,
    expert_scale: f32,
) -> Vec<u8> {
    let hidden = MOE_HIDDEN;
    let ffn = MOE_EXPERT_FFN;
    let experts = MOE_EXPERTS;
    let q_dim = 64u64;
    let kv_dim = 32u64;
    let head_dim = 16u64;

    let key = |suffix: &str| format!("{MOE_ARCH}.{suffix}");
    let mut kv: Vec<(String, Value)> = vec![
        (
            "general.architecture".to_owned(),
            Value::String(MOE_ARCH.into()),
        ),
        ("general.alignment".to_owned(), Value::U32(32)),
        (key("block_count"), Value::U32(2)),
        (key("embedding_length"), Value::U32(hidden as u32)),
        (key("feed_forward_length"), Value::U32(ffn as u32)),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::U32(2)),
        (key("attention.key_length"), Value::U32(head_dim as u32)),
        (key("attention.value_length"), Value::U32(head_dim as u32)),
        (key("rope.dimension_count"), Value::U32(head_dim as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (key("expert_count"), Value::U32(experts as u32)),
        (
            key("expert_used_count"),
            Value::U32(MOE_EXPERTS_USED as u32),
        ),
        (key("expert_feed_forward_length"), Value::U32(ffn as u32)),
        (key("expert_weights_scale"), Value::F32(1.0)),
    ];
    if shared {
        kv.push((
            key("expert_shared_feed_forward_length"),
            Value::U32(ffn as u32),
        ));
    }

    let mut state = (seed as u64) | 1;
    let mut fill = move |count: u64| {
        let mut out = Vec::with_capacity((count * 4) as usize);
        for _ in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            out.extend_from_slice(&((unit - 0.5) * 0.1).to_le_bytes());
        }
        out
    };

    let mut specs: Vec<TensorSpec> = Vec::new();
    // The values of a tensor come from the same stream whatever type they are
    // written as, so adding a type changes how a tensor is stored and never
    // what the tensor holds.
    let mut push = |name: String, dims: Vec<u64>, ty: u32| {
        let count: u64 = dims.iter().product();
        let mut data = fill(count);
        if expert_scale != 1.0 && name.contains("exps") {
            for value in data.chunks_exact_mut(4) {
                let v = f32::from_le_bytes([value[0], value[1], value[2], value[3]]);
                value.copy_from_slice(&(v * expert_scale).to_le_bytes());
            }
        }
        let data = if ty == Q8_0 {
            let values: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            q8_0(&values)
        } else {
            data
        };
        specs.push(TensorSpec {
            name,
            dims,
            ty,
            data,
        });
    };

    push("token_embd.weight".into(), vec![hidden, MOE_VOCAB], 0);
    for i in 0..2 {
        push(format!("blk.{i}.attn_norm.weight"), vec![hidden], 0);
        push(format!("blk.{i}.attn_q.weight"), vec![hidden, q_dim], 0);
        push(format!("blk.{i}.attn_k.weight"), vec![hidden, kv_dim], 0);
        push(format!("blk.{i}.attn_v.weight"), vec![hidden, kv_dim], 0);
        push(format!("blk.{i}.attn_q_norm.weight"), vec![head_dim], 0);
        push(format!("blk.{i}.attn_k_norm.weight"), vec![head_dim], 0);
        push(
            format!("blk.{i}.attn_output.weight"),
            vec![q_dim, hidden],
            0,
        );
        push(format!("blk.{i}.ffn_norm.weight"), vec![hidden], 0);
        push(
            format!("blk.{i}.ffn_gate_inp.weight"),
            vec![hidden, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_gate_exps.weight"),
            vec![hidden, ffn, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_up_exps.weight"),
            vec![hidden, ffn, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_down_exps.weight"),
            vec![ffn, hidden, experts],
            down_experts_ty,
        );
        if shared {
            push(
                format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                vec![hidden],
                0,
            );
            push(
                format!("blk.{i}.ffn_gate_shexp.weight"),
                vec![hidden, ffn],
                0,
            );
            push(format!("blk.{i}.ffn_up_shexp.weight"), vec![hidden, ffn], 0);
            push(
                format!("blk.{i}.ffn_down_shexp.weight"),
                vec![ffn, hidden],
                0,
            );
        }
    }
    push("output_norm.weight".into(), vec![hidden], 0);
    push("output.weight".into(), vec![hidden, MOE_VOCAB], 0);

    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    gguf_bytes_with_data(&kv_ref, &specs, 32)
}

/// The architecture string of the qwen4exp fixture.
pub const QWEN4EXP_ARCH: &str = "qwen4exp";
/// The hidden width of the qwen4exp fixture.
pub const QWEN4EXP_HIDDEN: u64 = 32;
/// The vocabulary of the qwen4exp fixture.
pub const QWEN4EXP_VOCAB: u64 = 32;
/// How many trunk layers the qwen4exp fixture has. The block after them is
/// the multi-token-prediction head, which a forward pass does not read.
pub const QWEN4EXP_TRUNK_LAYERS: u64 = 4;
/// The layer the n-gram embedding of the fixture belongs to.
pub const QWEN4EXP_PLE_LAYER: u64 = 1;
/// How many cells one indexer pool of the fixture holds.
pub const QWEN4EXP_KPOOL: u64 = 4;
/// How many cells the indexer of the fixture keeps.
pub const QWEN4EXP_TOP_K: u64 = 8;
/// How many experts a token of the fixture uses.
pub const QWEN4EXP_EXPERTS_USED: u64 = 2;
/// The type id of bfloat16, as a GGUF file names it.
const BF16: u32 = 30;

/// The bits of an f32 as a bfloat16: the top half of the f32.
///
/// The fixture values are small, so truncation is all that is needed. A reader
/// decodes the same bits, so a fixture and a reader of it cannot disagree.
fn bf16(value: f32) -> [u8; 2] {
    ((value.to_bits() >> 16) as u16).to_le_bytes()
}

/// A tiny but structurally complete qwen4exp model: 4 trunk layers plus the
/// multi-token-prediction head, hidden 32, two hyper-connection streams of low
/// rank 4, three linear layers and one attention layer with a sparse indexer,
/// four experts of width 16 of which a token uses two, a shared expert, and an
/// n-gram embedding on layer 1.
///
/// Every tensor the real architecture carries is here, under the name the real
/// file gives it, so a build that reads this fixture reads the same names.
pub fn qwen4exp_fixture_seeded(seed: u32) -> Vec<u8> {
    qwen4exp_fixture(seed, |_kv, _tensors| {})
}

/// The same model, after `edit` has had its way with the metadata and the
/// tensor list: a test that needs a model this build must refuse builds one by
/// taking a tensor away or by giving one the wrong shape.
///
/// The weights are drawn from a range of `±QWEN4EXP_AMPLITUDE`.
pub fn qwen4exp_fixture(
    seed: u32,
    edit: impl FnOnce(&mut Vec<(String, Value)>, &mut Vec<TensorSpec>),
) -> Vec<u8> {
    qwen4exp_fixture_scaled(seed, QWEN4EXP_AMPLITUDE, edit)
}

/// How far from zero the weights of the qwen4exp fixture reach.
pub const QWEN4EXP_AMPLITUDE: f32 = 0.05;

/// The same model with weights drawn from a wider or a narrower range.
///
/// A forward pass is a chain of products, so a fixture whose weights are all
/// tiny leaves the deep blocks of the architecture contributing almost nothing
/// to the answer: a test of the whole model then passes whatever those blocks
/// compute. A test that has to see a mistake in one of them -- the state of a
/// gated delta net, the pooled keys of an indexer -- asks for a wider range.
pub fn qwen4exp_fixture_scaled(
    seed: u32,
    amplitude: f32,
    edit: impl FnOnce(&mut Vec<(String, Value)>, &mut Vec<TensorSpec>),
) -> Vec<u8> {
    qwen4exp_fixture_inner(seed, amplitude, QWEN4EXP_VOCAB, false, edit)
}

/// The same model with a byte-level tokenizer, and one token per byte.
///
/// The vocabulary is the size of the tokenizer's, so a text encoded by the
/// tokenizer is a sequence of token ids the embedding matrix has a row for.
/// This is the fixture a session loads: a load needs a tokenizer.
pub fn qwen4exp_fixture_with_tokenizer(seed: u32) -> Vec<u8> {
    qwen4exp_fixture_with_tokenizer_scaled(seed, QWEN4EXP_AMPLITUDE)
}

/// The same model with a byte-level tokenizer and weights drawn from a wider
/// range.
///
/// A session loads a model that carries a tokenizer, and a test that has to see
/// what the state of one sequence does to the tokens of the next one needs
/// weights large enough for the deep blocks of the architecture to reach the
/// answer: at the narrow range they contribute almost nothing, and the tokens of
/// two different sequences come out the same.
pub fn qwen4exp_fixture_with_tokenizer_scaled(seed: u32, amplitude: f32) -> Vec<u8> {
    qwen4exp_fixture_inner(
        seed,
        amplitude,
        BYTE_VOCABULARY as u64,
        true,
        |_kv, _tensors| {},
    )
}

fn qwen4exp_fixture_inner(
    seed: u32,
    amplitude: f32,
    vocab: u64,
    with_tokenizer: bool,
    edit: impl FnOnce(&mut Vec<(String, Value)>, &mut Vec<TensorSpec>),
) -> Vec<u8> {
    let hidden = QWEN4EXP_HIDDEN;
    let hc = 2u64;
    let hc_lr = 4u64;
    let hc_dim = hc * hidden;
    let head_dim = 8u64;
    let heads = 2u64;
    let kv_heads = 1u64;
    let state = 4u64;
    let k_heads = 2u64;
    let v_heads = 4u64;
    let key_dim = state * k_heads;
    let value_dim = state * v_heads;
    let conv_dim = key_dim * 2 + value_dim;
    let idx_dim = 4u64;
    let idx_heads = 2u64;
    let ple_dim = 8u64;
    let ple_conv = 2u64;
    let experts = 4u64;
    let ffn = 16u64;
    let trunk = QWEN4EXP_TRUNK_LAYERS;
    let blocks = trunk + 1;
    // The layer kinds of the real model: three linear layers, then a full
    // attention layer, and the prediction head is an attention layer too.
    let recurrent = [true, true, true, false, false];
    let compress_ratios = [0i32, 0, 0, 4, 4];

    let key = |suffix: &str| format!("{QWEN4EXP_ARCH}.{suffix}");
    let mut kv: Vec<(String, Value)> = vec![
        (
            "general.architecture".to_owned(),
            Value::String(QWEN4EXP_ARCH.to_owned()),
        ),
        ("general.alignment".to_owned(), Value::U32(32)),
        (key("block_count"), Value::U32(blocks as u32)),
        (key("embedding_length"), Value::U32(hidden as u32)),
        (
            key("embedding_length_per_layer_input"),
            Value::U32(ple_dim as u32),
        ),
        (key("context_length"), Value::U32(128)),
        (key("attention.head_count"), Value::U32(heads as u32)),
        (key("attention.head_count_kv"), Value::U32(kv_heads as u32)),
        (key("attention.key_length"), Value::U32(head_dim as u32)),
        (key("attention.value_length"), Value::U32(head_dim as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (
            key("attention.indexer.head_count"),
            Value::U32(idx_heads as u32),
        ),
        (
            key("attention.indexer.key_length"),
            Value::U32(idx_dim as u32),
        ),
        (
            key("attention.indexer.top_k"),
            Value::U32(QWEN4EXP_TOP_K as u32),
        ),
        (
            key("attention.compress_ratios"),
            Value::Array(compress_ratios.iter().map(|r| Value::I32(*r)).collect()),
        ),
        (
            key("attention.recurrent_layers"),
            Value::Array(recurrent.iter().map(|r| Value::Bool(*r)).collect()),
        ),
        (key("full_attention_interval"), Value::U32(4)),
        (key("expert_count"), Value::U32(experts as u32)),
        (
            key("expert_used_count"),
            Value::U32(QWEN4EXP_EXPERTS_USED as u32),
        ),
        (key("expert_feed_forward_length"), Value::U32(ffn as u32)),
        (
            key("expert_shared_feed_forward_length"),
            Value::U32(ffn as u32),
        ),
        (key("expert_weights_scale"), Value::F32(1.0)),
        (key("hyper_connection.count"), Value::U32(hc as u32)),
        (key("hyper_connection.low_rank"), Value::U32(hc_lr as u32)),
        (key("nextn_predict_layers"), Value::U32(1)),
        (key("ple.conv_kernel"), Value::U32(ple_conv as u32)),
        (key("ple.eos_token_id"), Value::U32(1)),
        (key("ple.image_token_id"), Value::U32(2)),
        (key("ple.heads_per_ngram"), Value::U32(2)),
        (key("ple.ngram_size"), Value::U32(3)),
        (
            key("ple.layers"),
            Value::Array(vec![Value::U32(QWEN4EXP_PLE_LAYER as u32)]),
        ),
        (
            key("ple.layer_multipliers"),
            Value::Array(vec![
                Value::U64(23703573157769),
                Value::U64(20109073645365),
                Value::U64(8052911324071),
            ]),
        ),
        (
            key("ple.head_offsets"),
            Value::Array(vec![
                Value::U64(0),
                Value::U64(8),
                Value::U64(16),
                Value::U64(24),
            ]),
        ),
        (
            key("ple.head_vocab_sizes"),
            Value::Array(vec![
                Value::U64(8),
                Value::U64(8),
                Value::U64(8),
                Value::U64(8),
            ]),
        ),
        (key("rope.dimension_count"), Value::U32(4)),
        (
            key("rope.dimension_sections"),
            Value::Array(vec![
                Value::I32(1),
                Value::I32(1),
                Value::I32(0),
                Value::I32(0),
            ]),
        ),
        (key("rope.freq_base"), Value::F32(10_000.0)),
        (key("ssm.conv_kernel"), Value::U32(3)),
        (key("ssm.group_count"), Value::U32(k_heads as u32)),
        (key("ssm.inner_size"), Value::U32(value_dim as u32)),
        (key("ssm.state_size"), Value::U32(state as u32)),
        (key("ssm.time_step_rank"), Value::U32(v_heads as u32)),
    ];

    if with_tokenizer {
        kv.push((
            "tokenizer.ggml.model".to_owned(),
            Value::String("gpt2".into()),
        ));
        kv.push((
            "tokenizer.ggml.tokens".to_owned(),
            Value::Array(byte_vocabulary()),
        ));
        kv.push((
            "tokenizer.ggml.token_type".to_owned(),
            Value::Array(vec![Value::I32(1); BYTE_VOCABULARY]),
        ));
        kv.push(("tokenizer.ggml.merges".to_owned(), Value::Array(Vec::new())));
    }

    let mut state_seed = (seed as u64) | 1;
    let mut next_value = move || -> f32 {
        state_seed = state_seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state_seed >> 33) as f32) / ((1u64 << 31) as f32);
        (unit - 0.5) * 2.0 * amplitude
    };

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut push = |name: String, dims: Vec<u64>, ty: u32| {
        let count: u64 = dims.iter().product();
        let mut data = Vec::with_capacity((count * 4) as usize);
        for _ in 0..count {
            let value = next_value();
            if ty == BF16 {
                data.extend_from_slice(&bf16(value));
            } else {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        specs.push(TensorSpec {
            name,
            dims,
            ty,
            data,
        });
    };

    push("token_embd.weight".into(), vec![hidden, vocab], 0);
    push("per_layer_token_embd.weight".into(), vec![ple_dim, 32], 0);
    push("output.weight".into(), vec![hidden, vocab], 0);
    // There is no output_norm: the final hyper-connection mixer carries it.
    push("output_hc_norm.weight".into(), vec![hc_dim], 0);
    push("output_hc_down.weight".into(), vec![hc_dim, hc_lr], 0);
    push("output_hc_up.weight".into(), vec![hc_lr, hc_dim], 0);

    for i in 0..trunk {
        // The two hyper-connection mixers of a layer, one before the token
        // mixer and one before the feed-forward.
        push(format!("blk.{i}.hc_attn_norm.weight"), vec![hc_dim], 0);
        push(format!("blk.{i}.hc_attn_up.weight"), vec![hc_lr, hc_dim], 0);
        push(
            format!("blk.{i}.hc_attn_down_inject.weight"),
            vec![hc_dim, hc_lr + hc],
            0,
        );
        push(format!("blk.{i}.hc_ffn_norm.weight"), vec![hc_dim], 0);
        push(format!("blk.{i}.hc_ffn_up.weight"), vec![hc_lr, hc_dim], 0);
        push(
            format!("blk.{i}.hc_ffn_down_inject.weight"),
            vec![hc_dim, hc_lr + hc],
            0,
        );

        if recurrent[i as usize] {
            push(
                format!("blk.{i}.attn_qkv_gate.weight"),
                vec![hidden, key_dim * 2 + value_dim + value_dim],
                0,
            );
            push(
                format!("blk.{i}.ssm_beta_alpha.weight"),
                vec![hidden, v_heads * 2],
                0,
            );
            push(format!("blk.{i}.ssm_conv1d.weight"), vec![3, conv_dim], 0);
            push(
                format!("blk.{i}.ssm_out.weight"),
                vec![value_dim, hidden],
                0,
            );
            push(format!("blk.{i}.ssm_norm.weight"), vec![state], 0);
            push(format!("blk.{i}.ssm_a"), vec![v_heads], 0);
            push(format!("blk.{i}.ssm_dt.bias"), vec![v_heads], 0);
        } else {
            // The query projection holds the query and the gate of a head one
            // after the other.
            push(
                format!("blk.{i}.attn_q.weight"),
                vec![hidden, head_dim * heads * 2],
                0,
            );
            push(
                format!("blk.{i}.attn_k.weight"),
                vec![hidden, head_dim * kv_heads],
                0,
            );
            push(
                format!("blk.{i}.attn_v.weight"),
                vec![hidden, head_dim * kv_heads],
                0,
            );
            push(format!("blk.{i}.attn_q_norm.weight"), vec![head_dim], 0);
            push(format!("blk.{i}.attn_k_norm.weight"), vec![head_dim], 0);
            push(
                format!("blk.{i}.attn_output.weight"),
                vec![head_dim * heads, hidden],
                0,
            );
            // The indexer projections are bfloat16 in a real file.
            push(
                format!("blk.{i}.indexer.q_proj.weight"),
                vec![hidden, idx_dim * idx_heads],
                BF16,
            );
            push(
                format!("blk.{i}.indexer.k_proj.weight"),
                vec![hidden, idx_dim],
                BF16,
            );
            push(format!("blk.{i}.indexer.q_norm.weight"), vec![idx_dim], 0);
            push(format!("blk.{i}.indexer.k_norm.weight"), vec![idx_dim], 0);
        }

        if i == QWEN4EXP_PLE_LAYER {
            push(format!("blk.{i}.ple_key.weight"), vec![hidden, hc_dim], 0);
            push(format!("blk.{i}.ple_value.weight"), vec![hidden, hidden], 0);
            push(
                format!("blk.{i}.ple_conv1d.weight"),
                vec![ple_conv, hc_dim],
                0,
            );
            push(format!("blk.{i}.ple_norm_key.weight"), vec![hc_dim], 0);
            push(format!("blk.{i}.ple_norm_query.weight"), vec![hc_dim], 0);
            push(format!("blk.{i}.ple_norm_conv.weight"), vec![hc_dim], 0);
        }

        push(
            format!("blk.{i}.ffn_gate_inp.weight"),
            vec![hidden, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_gate_exps.weight"),
            vec![hidden, ffn, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_up_exps.weight"),
            vec![hidden, ffn, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_down_exps.weight"),
            vec![ffn, hidden, experts],
            0,
        );
        push(
            format!("blk.{i}.ffn_gate_inp_shexp.weight"),
            vec![hidden],
            0,
        );
        push(
            format!("blk.{i}.ffn_gate_shexp.weight"),
            vec![hidden, ffn],
            0,
        );
        push(format!("blk.{i}.ffn_up_shexp.weight"), vec![hidden, ffn], 0);
        push(
            format!("blk.{i}.ffn_down_shexp.weight"),
            vec![ffn, hidden],
            0,
        );
    }

    // The multi-token-prediction head: a block this build does not run, which
    // a model may carry without being refused for it.
    let mtp = trunk;
    push(
        format!("blk.{mtp}.nextn.eh_proj.weight"),
        vec![hidden * 2, hidden],
        0,
    );
    push(format!("blk.{mtp}.nextn.enorm.weight"), vec![hidden], 0);
    push(format!("blk.{mtp}.nextn.hnorm.weight"), vec![hc_dim], 0);

    edit(&mut kv, &mut specs);

    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    gguf_bytes_with_data(&kv_ref, &specs, 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_ascii_string_round_trips_through_the_tokenizer() {
        let bytes = qwen3_fixture_seeded_with_tokenizer(7);
        let file = gguf::parse(&bytes).expect("the fixture parses");
        let tok = tokenizer::Tokenizer::from_metadata(&file.metadata).expect("the tokenizer");
        for text in ["hello", "hello world", "a"] {
            let ids = tok.encode(text).expect("the text encodes");
            assert_eq!(tok.decode(&ids).expect("the ids decode"), text);
        }
    }

    #[test]
    fn the_plain_fixture_carries_no_tokenizer() {
        let bytes = qwen3_fixture_seeded(7);
        let file = gguf::parse(&bytes).expect("the fixture parses");
        assert!(file.metadata.get("tokenizer.ggml.tokens").is_none());
        assert!(
            tokenizer::Tokenizer::from_metadata(&file.metadata).is_err(),
            "the tokenizer refuses a fixture without its metadata"
        );
    }

    #[test]
    fn the_qwen4exp_fixture_parses_and_carries_every_kind_of_block() {
        let bytes = qwen4exp_fixture_seeded(11);
        let file = gguf::parse(&bytes).expect("the fixture parses");
        assert_eq!(
            file.metadata.str("general.architecture").expect("the arch"),
            QWEN4EXP_ARCH
        );
        let names: Vec<&str> = file.tensors.iter().map(|t| t.name.as_str()).collect();
        // A linear layer, an attention layer, the n-gram embedding and the
        // prediction head are all there, under the names a real file uses.
        for wanted in [
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_a",
            "blk.0.ssm_dt.bias",
            "blk.3.attn_q.weight",
            "blk.3.indexer.k_proj.weight",
            "blk.1.ple_key.weight",
            "per_layer_token_embd.weight",
            "output_hc_up.weight",
            "blk.4.nextn.eh_proj.weight",
        ] {
            assert!(names.contains(&wanted), "the fixture carries {wanted}");
        }
        // The indexer projections are bfloat16, as they are in a real file.
        let indexer = file
            .tensors
            .iter()
            .find(|t| t.name == "blk.3.indexer.k_proj.weight")
            .expect("the indexer key projection");
        assert_eq!(indexer.ggml_type, BF16);
        // A file with no output_norm: the head mixer is the norm.
        assert!(!names.contains(&"output_norm.weight"));
    }
}
