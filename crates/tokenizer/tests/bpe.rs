use tokenizer::Tokenizer;

fn synthetic() -> Tokenizer {
    // Ids 0..255 are the 256 byte tokens in GPT-2 byte-unicode form.
    let table = tokenizer::bytes_to_unicode_table();
    let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
    let mut types: Vec<i32> = vec![1; 256];

    tokens.push("ab".into());
    types.push(1);
    tokens.push("cd".into());
    types.push(1);
    tokens.push("<|im_start|>".into());
    types.push(3);
    tokens.push("<|im_end|>".into());
    types.push(3);

    let merges = vec!["a b".to_string(), "c d".to_string()];
    Tokenizer::new(tokens, merges, types, Some(1), Some(2)).unwrap()
}

#[test]
fn merges_are_applied_in_rank_order() {
    let tk = synthetic();
    assert_eq!(tk.encode("abcd").unwrap(), vec![256, 257]);
    assert_eq!(tk.encode("ab").unwrap(), vec![256]);
    assert_eq!(tk.encode("ax").unwrap(), vec![b'a' as u32, b'x' as u32]);
}

#[test]
fn round_trips_ascii_cjk_and_emoji() {
    let tk = synthetic();
    for text in ["hello world", "hello  world", "你好，世界", "🙂 ok", "a\nb\n"] {
        let ids = tk.encode(text).unwrap();
        assert_eq!(tk.decode(&ids).unwrap(), text, "round trip failed for {text:?}");
    }
}

#[test]
fn special_tokens_are_matched_atomically() {
    let tk = synthetic();
    let ids = tk.encode("<|im_start|>hi").unwrap();
    assert_eq!(ids[0], 258);
    assert_eq!(&ids[1..], &[b'h' as u32, b'i' as u32]);
}

#[test]
fn chatml_rendering_shape() {
    let tk = synthetic();
    let rendered = tk.render_chatml(&[("user".to_string(), "hi".to_string())]);
    assert_eq!(rendered, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
}

#[test]
fn rejects_malformed_merge() {
    let table = tokenizer::bytes_to_unicode_table();
    let tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
    let types = vec![1; 256];
    assert!(Tokenizer::new(tokens, vec!["noseparator".to_string()], types, None, None).is_err());
}
