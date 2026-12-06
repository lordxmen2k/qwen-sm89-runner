pub fn sample_greedy(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

pub fn sample_top_k_top_p(
    logits: &[f32],
    k: usize,
    p: f32,
    temperature: f32,
    rng: &mut Rng,
) -> u32 {
    if temperature <= 0.0 {
        return sample_greedy(logits);
    }
    let scaled: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
    let mut idx: Vec<usize> = (0..scaled.len()).collect();
    idx.sort_by(|a, b| {
        scaled[*b]
            .partial_cmp(&scaled[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if k > 0 && k < idx.len() {
        idx.truncate(k);
    }
    let max = scaled[idx[0]];
    let exps: Vec<f32> = idx.iter().map(|i| (scaled[*i] - max).exp()).collect();
    let total: f32 = exps.iter().sum();

    let mut cutoff = exps.len();
    let mut cumulative = 0.0f32;
    for (n, e) in exps.iter().enumerate() {
        cumulative += e / total;
        if cumulative >= p {
            cutoff = n + 1;
            break;
        }
    }
    cutoff = cutoff.max(1);

    let weights = &exps[..cutoff];
    let kept = &idx[..cutoff];
    let sum: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (n, w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return kept[n] as u32;
        }
    }
    kept[kept.len() - 1] as u32
}
