"""Independent Qwen3 forward pass in NumPy.

Reads the GGUF directly, dequantizes IQ4_XS and Q6_K from the block layout,
and runs the transformer one position at a time with an f16 KV cache. Nothing
here shares code with the Rust crates, so agreement on the logits is evidence
that the engine's math is right rather than a restatement of it.
"""
import json
import math
import struct
import sys

import numpy as np

MODEL = sys.argv[1]

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

IQ4_XS_DTYPE = np.dtype([
    ('d', '<f2'),
    ('scales_h', '<u2'),
    ('scales_l', 'u1', (4,)),
    ('qs', 'u1', (128,)),
])
Q6_K_DTYPE = np.dtype([
    ('ql', 'u1', (128,)),
    ('qh', 'u1', (64,)),
    ('scales', 'i1', (16,)),
    ('d', '<f2'),
])

assert IQ4_XS_DTYPE.itemsize == 136, IQ4_XS_DTYPE.itemsize
assert Q6_K_DTYPE.itemsize == 210, Q6_K_DTYPE.itemsize

SCALAR = {
    0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2),
    4: ('<I', 4), 5: ('<i', 4), 6: ('<f', 4), 7: ('<?', 1),
    10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8),
}


class Gguf:
    def __init__(self, path):
        self.f = open(path, 'rb')
        magic = self.f.read(4)
        assert magic == b'GGUF', magic
        self.version = self._read('u32')
        self.tensor_count = self._read('u64')
        self.kv_count = self._read('u64')
        self.kv = {}
        for _ in range(self.kv_count):
            key = self._string()
            self.kv[key] = self._value()
        self.tensors = {}
        for _ in range(self.tensor_count):
            name = self._string()
            n_dims = self._read('u32')
            dims = [self._read('u64') for _ in range(n_dims)]
            ty = self._read('u32')
            offset = self._read('u64')
            self.tensors[name] = (dims, ty, offset)
        align = self.kv.get('general.alignment', 32)
        pos = self.f.tell()
        self.data_start = (pos + align - 1) // align * align

    def _read(self, kind):
        fmt = {'u32': '<I', 'u64': '<Q', 'i32': '<i'}[kind]
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.f.read(size))[0]

    def _string(self):
        n = self._read('u64')
        return self.f.read(n).decode('utf-8')

    def _value(self):
        ty = self._read('u32')
        if ty == 8:
            return self._string()
        if ty == 9:
            elem = self._read('u32')
            count = self._read('u64')
            if elem == 8:
                return [self._string() for _ in range(count)]
            fmt, size = SCALAR[elem]
            raw = self.f.read(size * count)
            return list(struct.unpack('<' + fmt[1] * count, raw))
        fmt, size = SCALAR[ty]
        return struct.unpack(fmt, self.f.read(size))[0]

    def raw(self, name):
        dims, ty, offset = self.tensors[name]
        cols = dims[0]
        rows = dims[1] if len(dims) > 1 else 1
        return dims, ty, offset, rows, cols

    def f32_tensor(self, name):
        dims, ty, offset, rows, cols = self.raw(name)
        assert ty == 0, (name, ty)
        self.f.seek(self.data_start + offset)
        data = np.frombuffer(self.f.read(rows * cols * 4), dtype='<f4')
        return data.reshape(rows, cols).astype(np.float32)

    def blocks(self, name, dtype, block_bytes):
        dims, ty, offset, rows, cols = self.raw(name)
        nblocks = cols // 256
        self.f.seek(self.data_start + offset)
        raw = np.frombuffer(self.f.read(rows * nblocks * block_bytes), dtype=dtype)
        return raw.reshape(rows, nblocks)


def dequant_iq4_xs(blocks):
    """blocks: [rows, nblocks] structured -> [rows, nblocks*256] float32"""
    rows, nb = blocks.shape
    out = np.empty((rows, nb, 256), dtype=np.float32)
    d = blocks['d'].astype(np.float32)
    scales_h = blocks['scales_h'].astype(np.int32)
    scales_l = blocks['scales_l'].astype(np.int32)
    qs = blocks['qs'].astype(np.int32)
    low = qs & 0xF
    high = qs >> 4
    for ib in range(8):
        ls = (scales_l[:, :, ib // 2] >> (4 * (ib % 2))) & 0xF
        hs = (scales_h >> (2 * ib)) & 3
        scale = ls | (hs << 4)
        dl = d * (scale - 32).astype(np.float32)
        seg_low = low[:, :, ib * 16:(ib + 1) * 16]
        seg_high = high[:, :, ib * 16:(ib + 1) * 16]
        out[:, :, ib * 32:ib * 32 + 16] = dl[:, :, None] * KVALUES_IQ4NL[seg_low]
        out[:, :, ib * 32 + 16:ib * 32 + 32] = dl[:, :, None] * KVALUES_IQ4NL[seg_high]
    return out.reshape(rows, nb * 256)


def dequant_q6_k(blocks):
    rows, nb = blocks.shape
    out = np.empty((rows, nb, 256), dtype=np.float32)
    d = blocks['d'].astype(np.float32)
    ql = blocks['ql'].astype(np.int32)
    qh = blocks['qh'].astype(np.int32)
    sc = blocks['scales'].astype(np.float32)
    l = np.arange(32)
    is_ = l // 16
    for g in range(2):
        qlg = ql[:, :, g * 64:(g + 1) * 64]
        qhg = qh[:, :, g * 32:(g + 1) * 32]
        scg = sc[:, :, g * 8:(g + 1) * 8]
        q1 = ((qlg[:, :, l] & 0xF) | (((qhg[:, :, l] >> 0) & 3) << 4)) - 32
        q2 = ((qlg[:, :, l + 32] & 0xF) | (((qhg[:, :, l] >> 2) & 3) << 4)) - 32
        q3 = ((qlg[:, :, l] >> 4) | (((qhg[:, :, l] >> 4) & 3) << 4)) - 32
        q4 = ((qlg[:, :, l + 32] >> 4) | (((qhg[:, :, l] >> 6) & 3) << 4)) - 32
        base = g * 128
        out[:, :, base + l] = d[:, :, None] * scg[:, :, is_ + 0] * q1
        out[:, :, base + 32 + l] = d[:, :, None] * scg[:, :, is_ + 2] * q2
        out[:, :, base + 64 + l] = d[:, :, None] * scg[:, :, is_ + 4] * q3
        out[:, :, base + 96 + l] = d[:, :, None] * scg[:, :, is_ + 6] * q4
    return out.reshape(rows, nb * 256)


def load_weight(g, name):
    dims, ty, offset, rows, cols = g.raw(name)
    if ty == 0:
        return g.f32_tensor(name)
    if ty == 23:
        return dequant_iq4_xs(g.blocks(name, IQ4_XS_DTYPE, 136))
    if ty == 14:
        return dequant_q6_k(g.blocks(name, Q6_K_DTYPE, 210))
    raise SystemExit('unsupported type %d for %s' % (ty, name))


def rmsnorm(x, w, eps):
    inv = 1.0 / math.sqrt(float(np.mean(x.astype(np.float64) ** 2)) + eps)
    return (x * inv * w).astype(np.float32)


def rope_neox(x, pos, base, rope_dim):
    """x: [heads, head_dim]"""
    half = rope_dim // 2
    i = np.arange(half)
    freq = 1.0 / (base ** (2.0 * i / rope_dim))
    ang = pos * freq
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    a = x[:, :half].copy()
    b = x[:, half:rope_dim].copy()
    x[:, :half] = a * c - b * s
    x[:, half:rope_dim] = a * s + b * c
    return x


def main():
    prompt_ids = [int(v) for v in sys.argv[2].split()]
    sample_ids = [int(v) for v in sys.argv[3].split()]

    g = Gguf(MODEL)
    kv = g.kv
    n_layers = kv['qwen3.block_count']
    h = kv['qwen3.embedding_length']
    f = kv['qwen3.feed_forward_length']
    n_heads = kv['qwen3.attention.head_count']
    n_kv = kv['qwen3.attention.head_count_kv']
    head_dim = kv.get('qwen3.attention.key_length', h // n_heads)
    rope_dim = kv.get('qwen3.rope.dimension_count', head_dim)
    eps = kv['qwen3.attention.layer_norm_rms_epsilon']
    base = kv.get('qwen3.rope.freq_base', 10000.0)
    print('layers=%d h=%d f=%d heads=%d/%d head_dim=%d rope_dim=%d eps=%s base=%s'
          % (n_layers, h, f, n_heads, n_kv, head_dim, rope_dim, eps, base))

    # Embedding rows are needed one at a time; the tied output projection is
    # evaluated only on the sampled ids.
    emb_dims, emb_ty, emb_off, emb_rows, emb_cols = g.raw('token_embd.weight')

    def emb_row(idx):
        if emb_ty == 14:
            nb = emb_cols // 256
            g.f.seek(g.data_start + emb_off + idx * nb * 210)
            raw = np.frombuffer(g.f.read(nb * 210), dtype=Q6_K_DTYPE).reshape(1, nb)
            return dequant_q6_k(raw)[0]
        if emb_ty == 23:
            nb = emb_cols // 256
            g.f.seek(g.data_start + emb_off + idx * nb * 136)
            raw = np.frombuffer(g.f.read(nb * 136), dtype=IQ4_XS_DTYPE).reshape(1, nb)
            return dequant_iq4_xs(raw)[0]
        raise SystemExit('unsupported embedding type %d' % emb_ty)

    def load_layer(i):
        return {
            'attn_norm': g.f32_tensor('blk.%d.attn_norm.weight' % i)[0],
            'q_norm': g.f32_tensor('blk.%d.attn_q_norm.weight' % i)[0],
            'k_norm': g.f32_tensor('blk.%d.attn_k_norm.weight' % i)[0],
            'ffn_norm': g.f32_tensor('blk.%d.ffn_norm.weight' % i)[0],
            'wq': load_weight(g, 'blk.%d.attn_q.weight' % i),
            'wk': load_weight(g, 'blk.%d.attn_k.weight' % i),
            'wv': load_weight(g, 'blk.%d.attn_v.weight' % i),
            'wo': load_weight(g, 'blk.%d.attn_output.weight' % i),
            'wg': load_weight(g, 'blk.%d.ffn_gate.weight' % i),
            'wu': load_weight(g, 'blk.%d.ffn_up.weight' % i),
            'wd': load_weight(g, 'blk.%d.ffn_down.weight' % i),
        }
    out_norm = g.f32_tensor('output_norm.weight')[0]

    K = [np.zeros((len(prompt_ids), n_kv, head_dim), dtype=np.float16) for _ in range(n_layers)]
    V = [np.zeros((len(prompt_ids), n_kv, head_dim), dtype=np.float16) for _ in range(n_layers)]

    x = None
    for pos, token in enumerate(prompt_ids):
        x = emb_row(token).astype(np.float32)
        for i in range(n_layers):
            L = load_layer(i)
            xb = rmsnorm(x, L['attn_norm'], eps)
            q = (L['wq'] @ xb).reshape(n_heads, head_dim)
            k = (L['wk'] @ xb).reshape(n_kv, head_dim)
            v = (L['wv'] @ xb).reshape(n_kv, head_dim)
            for hh in range(n_heads):
                q[hh] = rmsnorm(q[hh], L['q_norm'], eps)
            for hh in range(n_kv):
                k[hh] = rmsnorm(k[hh], L['k_norm'], eps)
            q = rope_neox(q, pos, base, rope_dim)
            k = rope_neox(k, pos, base, rope_dim)
            K[i][pos] = k.astype(np.float16)
            V[i][pos] = v.astype(np.float16)

            group = n_heads // n_kv
            attn = np.zeros((n_heads, head_dim), dtype=np.float32)
            for hh in range(n_heads):
                kvh = hh // group
                kk = K[i][:pos + 1, kvh].astype(np.float32)
                vv = V[i][:pos + 1, kvh].astype(np.float32)
                scores = (kk @ q[hh]) / math.sqrt(head_dim)
                m = scores.max()
                e = np.exp(scores - m)
                w = e / e.sum()
                attn[hh] = w @ vv
            x = x + (L['wo'] @ attn.reshape(-1))
            xb = rmsnorm(x, L['ffn_norm'], eps)
            gate = L['wg'] @ xb
            up = L['wu'] @ xb
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + (L['wd'] @ act)

    xb = rmsnorm(x, out_norm, eps)
    logits = {}
    for idx in sample_ids:
        logits[idx] = float(emb_row(idx) @ xb)
    print(json.dumps(logits))


if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit('usage: np_forward_ref.py MODEL PROMPT_IDS SAMPLE_IDS')
    main()
