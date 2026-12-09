//! Tests for the values the two dropdowns of a load offer.
//!
//! Everything here is pure arithmetic on facts: no window, no card and no
//! model file, apart from the one test that reads the header of a fixture.

use std::fs;
use std::path::PathBuf;

use barracuda::choices::{
    budget_choices, clamp_budget, context_choices, default_budget, default_context, defaults,
    format_bytes, Choice, Facts, CONTEXT_LADDER, MAX_TOKEN_LADDER, UNTIL_FULL_LABEL,
    UNTIL_FULL_NUMBER,
};
use gguf::Value;
use tempfile::tempdir;
use testutil::gguf_bytes;

/// A model of 8K of context, whose cache costs 4 KiB a token, whose attention
/// runs in the CUDA attention kernel of this build.
fn facts() -> Facts {
    Facts {
        native_context: Some(8192),
        kv_bytes_per_token: Some(4096),
        thinks: Some(false),
        attention_position_cap: Some(barracuda::tuning::ATTENTION_POSITION_CAP),
        cache_in_host: false,
    }
}

/// The entry of a list, by label.
fn entry<'a>(choices: &'a [Choice], label: &str) -> &'a Choice {
    choices
        .iter()
        .find(|choice| choice.label == label)
        .unwrap_or_else(|| panic!("there is no entry {label:?} in {choices:?}"))
}

/// The labels of a list, in order.
fn labels(choices: &[Choice]) -> Vec<&str> {
    choices.iter().map(|choice| choice.label.as_str()).collect()
}

#[test]
fn the_context_ladder_is_the_powers_of_two_in_k_form() {
    assert_eq!(
        CONTEXT_LADDER.to_vec(),
        vec![
            (2048, "2K"),
            (4096, "4K"),
            (8192, "8K"),
            (16384, "16K"),
            (32768, "32K"),
            (65536, "64K"),
            (131072, "128K"),
            (262144, "256K"),
            (524288, "512K"),
            (1048576, "1M"),
        ]
    );
}

#[test]
fn the_budget_ladder_is_the_values_of_the_table_and_until_the_context_is_full() {
    assert_eq!(
        MAX_TOKEN_LADDER.to_vec(),
        vec![
            (256, "256"),
            (512, "512"),
            (1024, "1K"),
            (2048, "2K"),
            (4096, "4K"),
            (8192, "8K"),
            (16384, "16K"),
            (32768, "32K"),
        ]
    );
    assert_eq!(UNTIL_FULL_LABEL, "Until context is full");
    assert_eq!(UNTIL_FULL_NUMBER, -1);
}

#[test]
fn an_entry_writes_the_exact_value_under_its_label() {
    let mut model = facts();
    model.native_context = Some(1_048_576);
    let choices = context_choices(&model, None, usize::MAX);
    assert_eq!(entry(&choices, "8K").value.as_deref(), Some("8192"));
    assert_eq!(entry(&choices, "1M").value.as_deref(), Some("1048576"));

    let budgets = budget_choices(None);
    assert_eq!(entry(&budgets, "2K").value.as_deref(), Some("2048"));
    assert_eq!(
        entry(&budgets, UNTIL_FULL_LABEL).value.as_deref(),
        Some("-1"),
        "the last option maps to -1, as llama.cpp writes it"
    );
}

#[test]
fn every_length_is_offered_for_a_model_that_was_trained_for_less() {
    // A model of 32K of context is offered the whole ladder: the length the
    // user picks is the length the session is built at, and what a model was
    // trained for is not a limit this dropdown sets.
    let mut model = facts();
    model.native_context = Some(32_768);
    let choices = context_choices(&model, None, usize::MAX);
    assert_eq!(
        labels(&choices),
        vec![
            "auto", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M", "Custom"
        ]
    );
    assert_eq!(entry(&choices, "1M").value.as_deref(), Some("1048576"));
}

#[test]
fn a_model_of_a_million_tokens_of_context_goes_to_1m() {
    let mut model = facts();
    model.native_context = Some(1_048_576);
    let choices = context_choices(&model, None, usize::MAX);
    assert_eq!(entry(&choices, "1M").value.as_deref(), Some("1048576"));
    assert_eq!(
        labels(&choices),
        vec![
            "auto", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M", "Custom"
        ]
    );
}

#[test]
fn a_model_whose_context_is_not_known_yet_is_offered_the_whole_ladder() {
    let choices = context_choices(&Facts::unknown(), None, usize::MAX);
    assert_eq!(choices.len(), CONTEXT_LADDER.len() + 2);
    assert_eq!(entry(&choices, "1M").value.as_deref(), Some("1048576"));
}

#[test]
fn an_option_above_what_the_attention_kernel_holds_can_still_be_picked() {
    // The attention kernel of this build holds 12288 positions. 16K and above
    // are still offered and can be picked, and the length that is picked is
    // the length the session is built at: what the kernel holds is written
    // beside them, and a session that cannot hold it fails.
    let mut model = facts();
    model.native_context = Some(1_048_576);
    let choices = context_choices(&model, None, 12_288);
    let above = entry(&choices, "16K");
    assert_eq!(
        above.value.as_deref(),
        Some("16384"),
        "the entry writes the length that was picked: {above:?}"
    );
    let note = above
        .note
        .clone()
        .expect("what the kernel holds is written beside it");
    assert!(note.contains("12288"), "{note}");
    assert!(note.contains("attempted and fails"), "{note}");
    // The option the kernel can hold says nothing about it.
    let note = entry(&choices, "8K").note.clone().expect("the estimate");
    assert!(!note.contains("positions"), "{note}");
    // Every entry of the ladder is there, and an entry is a label, a value and
    // a note: there is nothing in it that could grey it out.
    assert_eq!(choices.len(), CONTEXT_LADDER.len() + 2, "{choices:?}");
}

#[test]
fn the_estimate_beside_an_option_is_the_bytes_per_token_times_the_context() {
    let choices = context_choices(&facts(), None, usize::MAX);
    // 4 KiB a token x 8192 tokens is 32 MiB.
    let note = entry(&choices, "8K").note.clone().expect("the estimate");
    assert!(note.contains("32 MiB"), "{note}");
    // 4 KiB a token x 2048 tokens is 8 MiB.
    let note = entry(&choices, "2K").note.clone().expect("the estimate");
    assert!(note.contains("8 MiB"), "{note}");
}

#[test]
fn an_option_that_does_not_fit_is_warned_about_and_still_offered() {
    // 32 MiB of cache at 8K against 16 MiB of room.
    let choices = context_choices(&facts(), Some(16 * 1024 * 1024), usize::MAX);
    let eight = entry(&choices, "8K");
    assert_eq!(
        eight.value.as_deref(),
        Some("8192"),
        "asking for it is the decision to try it: {eight:?}"
    );
    let note = eight.note.clone().expect("the estimate");
    assert!(note.contains("more than"), "{note}");
    // The option that does fit is not warned about.
    let note = entry(&choices, "2K").note.clone().expect("the estimate");
    assert!(!note.contains("more than"), "{note}");
}

#[test]
fn an_estimate_is_never_shown_when_the_cost_of_a_token_is_not_known() {
    let mut model = facts();
    model.kv_bytes_per_token = None;
    let choices = context_choices(&model, None, usize::MAX);
    assert_eq!(entry(&choices, "8K").note, None);
}

#[test]
fn a_budget_that_is_not_below_the_window_is_offered_with_what_a_call_produces() {
    let budgets = budget_choices(Some(4096));
    assert_eq!(
        entry(&budgets, "2K").note,
        None,
        "a budget below the window says nothing"
    );
    let too_long = entry(&budgets, "4K");
    assert_eq!(
        too_long.value.as_deref(),
        Some("4096"),
        "the budget can be picked: {too_long:?}"
    );
    let note = too_long
        .note
        .clone()
        .expect("what a call produces is written beside it");
    assert!(note.contains("4096"), "{note}");
    assert!(note.contains("left after its prompt"), "{note}");
    // No cap but the window is always offered: it is the window that caps it.
    assert_eq!(
        entry(&budgets, UNTIL_FULL_LABEL).value.as_deref(),
        Some("-1")
    );
}

#[test]
fn every_budget_is_offered_when_the_context_is_not_known() {
    let budgets = budget_choices(None);
    assert_eq!(
        budgets.len(),
        MAX_TOKEN_LADDER.len() + 2,
        "the ladder, the budget that has no cap, and the entry that types one: {budgets:?}"
    );
    assert!(
        budgets[..budgets.len() - 1]
            .iter()
            .all(|choice| choice.value.is_some()),
        "every entry of the ladder writes a budget: {budgets:?}"
    );
    let typed = budgets.last().expect("the last entry is there");
    assert_eq!(
        typed.value, None,
        "the last entry writes nothing, so a budget the ladder does not hold is typed: {typed:?}"
    );
}

#[test]
fn the_budget_that_was_asked_for_is_clamped_when_the_context_shrinks() {
    assert_eq!(clamp_budget(8192, 4096), 2048, "the largest option below");
    assert_eq!(clamp_budget(8192, 200), 199, "no option fits, so one less");
    assert_eq!(clamp_budget(512, 4096), 512, "a budget that fits is kept");
    assert_eq!(clamp_budget(-1, 4096), -1, "no cap stays no cap");
}

#[test]
fn the_default_context_is_8k_or_the_longest_the_model_supports() {
    let cap = 1_048_576;
    assert_eq!(default_context(Some(32_768), cap), 8192);
    assert_eq!(default_context(Some(1_048_576), cap), 8192);
    assert_eq!(default_context(Some(4096), cap), 4096);
    assert_eq!(default_context(Some(1000), cap), 1000);
    assert_eq!(default_context(None, cap), 8192);
}

#[test]
fn the_default_context_is_never_above_what_this_build_can_load() {
    // A default that the build refuses would make the first load fail with a
    // refusal the user never asked for.
    assert_eq!(default_context(Some(32_768), 12_288), 8192);
    assert_eq!(default_context(Some(1_048_576), 12_288), 8192);
    assert_eq!(default_context(None, 12_288), 8192);
    // A build that cannot even load 8K gets the longest it can load.
    assert_eq!(default_context(Some(32_768), 4096), 4096);
    assert_eq!(default_context(Some(32_768), 1000), 1000);
}

#[test]
fn a_model_that_thinks_gets_a_longer_budget() {
    assert_eq!(default_budget(Some(true), None), 8192);
    assert_eq!(default_budget(Some(false), None), 2048);
    // A file that says nothing about it is not assumed to think.
    assert_eq!(default_budget(None, None), 2048);
    // The budget stays below the window whatever the model is.
    assert_eq!(default_budget(Some(true), Some(4096)), 2048);
    assert_eq!(default_budget(Some(false), Some(1000)), 512);
}

#[test]
fn a_model_that_thinks_gets_the_window_its_budget_needs() {
    let cap = 1_048_576;
    // 8192 tokens of budget do not fit beside a prompt in 8192 tokens of
    // window, so the window is the shortest one that holds them.
    assert_eq!(defaults(Some(32_768), Some(true), cap), (16_384, 8192));
    assert_eq!(defaults(Some(1_048_576), Some(true), cap), (16_384, 8192));
    // A model that was trained for a shorter window keeps it, and the budget
    // is brought below it.
    assert_eq!(defaults(Some(4096), Some(true), cap), (4096, 2048));
    // A model that does not think is happy in 8K.
    assert_eq!(defaults(Some(32_768), Some(false), cap), (8192, 2048));
    assert_eq!(defaults(None, None, cap), (8192, 2048));
}

#[test]
fn the_defaults_are_always_a_pair_this_build_can_load() {
    // The window a thinking model wants for its budget is above what this
    // build supports, so it keeps the window it can load and the budget is
    // brought below it.
    assert_eq!(defaults(Some(32_768), Some(true), 12_288), (8192, 4096));
    assert_eq!(defaults(Some(1_048_576), Some(true), 12_288), (8192, 4096));
    assert_eq!(defaults(None, Some(true), 12_288), (8192, 4096));
    assert_eq!(defaults(Some(32_768), Some(false), 12_288), (8192, 2048));
    // Whatever the build supports, the budget is below the window.
    for (native, thinks, cap) in [
        (Some(32_768), Some(true), 12_288),
        (Some(32_768), Some(true), 1_048_576),
        (Some(2048), Some(true), 1_048_576),
        (Some(1000), Some(true), 1_048_576),
        (None, None, 12_288),
    ] {
        let (context, budget) = defaults(native, thinks, cap);
        assert!(context <= cap, "{native:?}/{thinks:?}/{cap}: the window {context}");
        if let Some(native) = native {
            assert!(context <= native, "{native:?}: the window {context} is above the model");
        }
        assert!(budget < context as i64, "{native:?}/{thinks:?}/{cap}: {budget} in {context}");
    }
}

#[test]
fn a_size_is_written_in_the_unit_that_reads_best() {
    assert_eq!(format_bytes(512), "512 B");
    assert_eq!(format_bytes(2048), "2 KiB");
    assert_eq!(format_bytes(1536), "1.5 KiB");
    assert_eq!(format_bytes(8 * 1024 * 1024), "8 MiB");
    assert_eq!(format_bytes(33_554_432), "32 MiB");
    assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3 GiB");
    assert_eq!(format_bytes(1_610_612_736), "1.5 GiB");
}

#[test]
fn the_facts_of_a_model_are_read_from_its_header_alone() {
    let kv = vec![
        ("general.architecture", Value::String("qwen3".to_owned())),
        ("general.alignment", Value::U32(32)),
        ("qwen3.block_count", Value::U32(2)),
        ("qwen3.embedding_length", Value::U32(64)),
        ("qwen3.attention.head_count", Value::U32(4)),
        ("qwen3.attention.head_count_kv", Value::U32(2)),
        ("qwen3.attention.key_length", Value::U32(16)),
        ("qwen3.attention.value_length", Value::U32(16)),
        ("qwen3.context_length", Value::U32(32_768)),
        (
            "tokenizer.ggml.tokens",
            Value::Array(vec![
                Value::String("a".to_owned()),
                Value::String("<think>".to_owned()),
                Value::String("</think>".to_owned()),
            ]),
        ),
    ];
    let dir = tempdir().unwrap();
    let path: PathBuf = dir.path().join("model.gguf");
    fs::write(&path, gguf_bytes(&kv, &[])).unwrap();

    let facts = Facts::read(&path).expect("the header is read");
    assert_eq!(facts.native_context, Some(32_768));
    // 2 layers x 2 kv heads x (16 + 16) x 2 bytes.
    assert_eq!(facts.kv_bytes_per_token, Some(256));
    assert_eq!(facts.thinks, Some(true));
    assert!(
        !facts.cache_in_host,
        "the cache of a classic model is on the device"
    );
    assert_eq!(
        facts.attention_position_cap,
        Some(barracuda::tuning::ATTENTION_POSITION_CAP),
        "the attention of a classic model runs in the CUDA attention kernel"
    );
}

/// The cache of a qwen4exp engine is kept in system memory and holds the raw
/// indexer keys beside the keys and the values, so what a token costs is its
/// own arithmetic and not the arithmetic of a classic cache, and the memory
/// the estimate is compared with is the memory of the host.
#[test]
fn the_facts_of_a_model_whose_cache_is_in_system_memory_are_read_from_its_own_rules() {
    let dir = tempdir().unwrap();
    let path: PathBuf = dir.path().join("qwen4exp.gguf");
    fs::write(&path, testutil::qwen4exp_fixture_with_tokenizer(11)).unwrap();

    let facts = Facts::read(&path).expect("the header is read");
    assert!(facts.cache_in_host, "its cache is in system memory");
    assert_eq!(
        facts.attention_position_cap, None,
        "its attention does not run in the CUDA attention kernel, so no ceiling of this build \
         bounds its window"
    );

    let model = gguf::GgufModel::open(&path).expect("the fixture opens");
    let cfg = model::qwen4exp::Qwen4ExpConfig::from_metadata(model.metadata(), &model)
        .expect("the configuration of the fixture");
    assert_eq!(
        facts.kv_bytes_per_token,
        Some(model::qwen4exp_host_bytes_per_token(&cfg) as u64),
        "what a token costs is what the planner counts for the host"
    );
    assert!(
        facts.kv_bytes_per_token.expect("a cost") > 0,
        "a token costs something"
    );
}

/// The note beside an entry names the memory the cache lives in, so a reader
/// is never told that a cache in system memory does not fit the card.
#[test]
fn the_estimate_names_the_memory_the_cache_lives_in() {
    let mut host = facts();
    host.cache_in_host = true;
    host.native_context = Some(1_048_576);
    let choices = context_choices(&host, Some(16 * 1024 * 1024), usize::MAX);
    let note = entry(&choices, "8K").note.clone().expect("the estimate");
    assert!(note.contains("of cache in system memory"), "{note}");
    assert!(note.contains("more than"), "{note}");

    let device = context_choices(&facts(), Some(16 * 1024 * 1024), usize::MAX);
    let note = entry(&device, "8K").note.clone().expect("the estimate");
    assert!(
        !note.contains("system memory"),
        "the cache of this model is on the device: {note}"
    );
}

#[test]
fn a_file_that_is_not_a_model_is_refused_with_its_path() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    fs::write(&path, b"not a model").unwrap();
    let reason = Facts::read(&path).expect_err("the file is refused");
    assert!(reason.contains("model.gguf"), "{reason}");
}
