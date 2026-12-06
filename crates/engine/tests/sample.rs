use engine::{sample_greedy, sample_top_k_top_p, Rng};

#[test]
fn greedy_is_the_argmax() {
    let logits = vec![0.5f32, -2.0, 9.0, 3.0];
    assert_eq!(sample_greedy(&logits), 2);
}

#[test]
fn seeded_sampling_is_deterministic() {
    let logits: Vec<f32> = (0..64).map(|i| ((i * 7) % 13) as f32).collect();
    let mut a = Rng::new(42);
    let mut b = Rng::new(42);
    let seq_a: Vec<u32> = (0..16)
        .map(|_| sample_top_k_top_p(&logits, 8, 0.9, 0.8, &mut a))
        .collect();
    let seq_b: Vec<u32> = (0..16)
        .map(|_| sample_top_k_top_p(&logits, 8, 0.9, 0.8, &mut b))
        .collect();
    assert_eq!(seq_a, seq_b, "the same seed must give the same sequence");

    let mut c = Rng::new(43);
    let seq_c: Vec<u32> = (0..16)
        .map(|_| sample_top_k_top_p(&logits, 8, 0.9, 0.8, &mut c))
        .collect();
    assert_ne!(seq_a, seq_c, "a different seed must give a different sequence");
}

#[test]
fn zero_temperature_falls_back_to_greedy() {
    let logits = vec![0.5f32, -2.0, 9.0, 3.0];
    let mut rng = Rng::new(1);
    assert_eq!(sample_top_k_top_p(&logits, 8, 0.9, 0.0, &mut rng), 2);
}
