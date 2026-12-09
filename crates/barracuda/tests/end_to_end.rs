use barracuda::runtime::{
    BackendPolicy, CallDefaults, CallParams, LoadOptions, Runtime, UNTIL_CONTEXT_FULL,
};
use barracuda::tuning::BackendChoice;
use trace::EventKind;

/// Waits until the trace holds an event that satisfies `done`, or gives up.
fn wait_for(
    rt: &Runtime,
    id: trace::TraceId,
    done: impl Fn(&[trace::Event]) -> bool,
) -> Vec<trace::Event> {
    for _ in 0..600 {
        let events = rt.registry().events_since(id, 0);
        if done(&events) {
            return events;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("the trace never reached the expected state");
}

/// The tiny fixture with a byte-level tokenizer, on disk.
fn tiny_model(dir: &std::path::Path) -> std::path::PathBuf {
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
    model
}

#[test]
fn a_load_and_a_call_produce_one_trace_with_the_documented_events() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    // The CPU reference backend is the oracle and it needs no card, so this
    // test runs on any machine.
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());

    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::TraceStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ResolveStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ResolveChosen { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::OpenStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::OpenFinished { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::PlanComputed { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ProbeFinished { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::TuneSelected { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::BackendChosen { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::EngineReady { .. })));

    rt.call(handle.id(), "hello", CallParams::default())
        .unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::CallStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::Token { .. })));
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "the call must finish: {events:?}"
    );

    rt.shutdown();
}

#[test]
fn a_qwen4exp_model_loads_and_answers_a_call() {
    // The architecture this build refused until its forward pass existed: the
    // detector knows every tensor of it, and the load has to reach an engine
    // and produce tokens.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen4exp.gguf");
    std::fs::write(&path, testutil::qwen4exp_fixture_with_tokenizer(11)).unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&path.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the qwen4exp fixture must load: {events:?}"
    );

    let arch = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::OpenFinished { arch, .. } => Some(arch.clone()),
            _ => None,
        })
        .expect("the trace names the architecture");
    assert_eq!(arch, "qwen4exp");
    assert!(
        events
            .iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. })),
        "an engine is ready: {events:?}"
    );
    // The plan says what the engine keeps outside the device, because this
    // architecture keeps its cache there.
    assert!(
        note(&events, "system memory").is_some(),
        "the trace says where the cache lives: {events:?}"
    );

    rt.call(
        handle.id(),
        "hello",
        CallParams {
            ctx: Some(64),
            max_tokens: Some(4),
            ..CallParams::default()
        },
    )
    .unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "the call must finish: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|x| matches!(x.kind, EventKind::Token { .. })),
        "the call produced tokens: {events:?}"
    );

    rt.shutdown();
}

#[test]
fn a_call_for_a_trace_that_does_not_exist_is_refused() {
    let rt = Runtime::new();
    let err = rt
        .call(trace::TraceId(9999), "hello", CallParams::default())
        .unwrap_err();
    assert!(matches!(err, barracuda::runtime::RuntimeError::NoSuchTrace));
    rt.shutdown();
}

#[test]
fn a_second_call_while_the_first_one_runs_is_refused_as_busy() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    rt.call(handle.id(), "hello", CallParams::default())
        .unwrap();
    let err = rt
        .call(handle.id(), "hello", CallParams::default())
        .unwrap_err();
    assert!(matches!(err, barracuda::runtime::RuntimeError::Busy));

    rt.shutdown();
}

#[test]
fn a_budget_above_what_the_window_has_left_is_cut_down_and_said_so() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    // The call runs at a context of its own, so the test does not depend on the
    // context the tuner chose and does not ask the CPU reference backend for
    // hundreds of tokens.
    let ctx = 8usize;

    // A budget of the whole context is above what is left of it once the
    // prompt is tokenized. The call is not refused: it runs with what is left,
    // and the trace says so.
    let named = CallParams {
        ctx: Some(ctx),
        max_tokens: Some(ctx),
        ..CallParams::default()
    };
    let events = call_and_wait(&rt, handle.id(), "hi", named, 0);
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "a budget the window cannot give in full is not a failure: {events:?}"
    );
    let text = note(&events, "the window has left after the prompt")
        .expect("the trace says the budget was cut to what the window has left");
    assert!(
        text.contains("8 tokens"),
        "the note names the budget that was asked for: {text}"
    );
    let (prompt, tokens, stop) = last_call(&events);
    assert_eq!(
        prompt + tokens,
        ctx as u32,
        "the call filled the window it was given"
    );
    assert_eq!(
        stop,
        trace::StopReason::Length,
        "the fixture carries no end-of-text token, so the reply was cut off"
    );

    rt.shutdown();
}

/// Runs a call and waits until the trace holds one more ended call than it did.
///
/// Waiting for "an ended call" alone would return at once when an earlier call
/// had already ended, so the count of the calls that ended before is named.
fn call_and_wait(
    rt: &Runtime,
    id: trace::TraceId,
    prompt: &str,
    params: CallParams,
    ended_before: usize,
) -> Vec<trace::Event> {
    rt.call(id, prompt, params).unwrap();
    wait_for(rt, id, |e| {
        e.iter()
            .filter(|x| {
                matches!(
                    x.kind,
                    EventKind::CallFinished { .. } | EventKind::CallFailed { .. }
                )
            })
            .count()
            > ended_before
    })
}

#[test]
fn a_model_that_is_not_there_is_refused_with_a_reason() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.gguf");

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&missing.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::ResolveRefused { reason } => Some(reason.clone()),
            _ => None,
        })
        .expect("the trace carries the reason");
    assert!(
        reason.contains("missing.gguf"),
        "the reason names the file: {reason}"
    );

    rt.shutdown();
}

#[test]
fn a_model_this_build_cannot_run_is_refused_before_anything_is_planned() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llama.gguf");
    std::fs::write(&path, llama_fixture()).unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&path.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::OpenRefused { .. }))
    });

    // The trace says what was found, whatever the verdict.
    let (architecture, model_kind, can_run) = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::ModelDetected {
                architecture,
                model_kind,
                can_run,
                ..
            } => Some((architecture.clone(), model_kind.clone(), *can_run)),
            _ => None,
        })
        .expect("the trace says what the detector found");
    assert_eq!(architecture.as_deref(), Some("llama"));
    assert!(
        model_kind.contains("dense"),
        "the kind is named: {model_kind}"
    );
    assert!(!can_run, "this build does not run a llama model");

    // The refusal says what the model is and what this build runs.
    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::OpenRefused { reason } => Some(reason.clone()),
            _ => None,
        })
        .expect("the trace carries the reason");
    assert!(
        reason.contains("llama"),
        "the reason names the architecture: {reason}"
    );
    assert!(
        reason.contains("it runs"),
        "the reason names what this build runs: {reason}"
    );

    // Nothing was planned, tuned or built: the refusal came before the work.
    assert!(
        !events.iter().any(|x| matches!(
            x.kind,
            EventKind::PlanComputed { .. }
                | EventKind::TuneSelected { .. }
                | EventKind::BackendChosen { .. }
                | EventKind::EngineReady { .. }
        )),
        "a refused model is never planned: {events:?}"
    );

    // The report of the session carries the detection and the reason.
    let report = rt.report(handle.id()).expect("the session is known");
    assert!(!report.ready);
    assert_eq!(report.failure.as_deref(), Some(reason.as_str()));
    let detection = report.detection.expect("the report carries the detection");
    assert_eq!(detection.architecture.as_deref(), Some("llama"));

    rt.shutdown();
}

/// A model whose blocks carry roles this build does not run, on disk: it has
/// no attention normalisation, no key or value projection and no
/// feed-forward, so whatever it calls itself it cannot be run here.
fn llama_fixture() -> Vec<u8> {
    use gguf::Value;
    use testutil::{gguf_bytes_with_data, TensorSpec};

    let kv: Vec<(&str, Value)> = vec![
        ("general.architecture", Value::String("llama".into())),
        ("general.alignment", Value::U32(32)),
        ("llama.block_count", Value::U32(1)),
        ("llama.embedding_length", Value::U32(8)),
        ("llama.feed_forward_length", Value::U32(16)),
        ("llama.attention.head_count", Value::U32(2)),
        ("llama.attention.head_count_kv", Value::U32(1)),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
    ];
    let spec = |name: &str, dims: &[u64]| {
        let count: u64 = dims.iter().product();
        TensorSpec {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ty: 0,
            data: vec![0u8; (count * 4) as usize],
        }
    };
    let specs = vec![
        spec("token_embd.weight", &[8, 16]),
        spec("blk.0.attn_q.weight", &[8, 8]),
        spec("blk.0.attn_output.weight", &[8, 8]),
    ];
    gguf_bytes_with_data(&kv, &specs, 32)
}

/// A mixture-of-experts model whose weights use a tensor type this build
/// cannot decode.
fn moe_fixture_with_an_unknown_tensor_type() -> Vec<u8> {
    use gguf::Value;
    use testutil::{gguf_bytes_with_data, TensorSpec};

    let kv: Vec<(&str, Value)> = vec![
        ("general.architecture", Value::String("qwen3".into())),
        ("general.alignment", Value::U32(32)),
        ("qwen3.block_count", Value::U32(1)),
        ("qwen3.embedding_length", Value::U32(8)),
        ("qwen3.feed_forward_length", Value::U32(16)),
        ("qwen3.attention.head_count", Value::U32(2)),
        ("qwen3.attention.head_count_kv", Value::U32(1)),
        ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("qwen3.expert_count", Value::U32(8)),
        ("qwen3.expert_used_count", Value::U32(2)),
    ];
    // The type id 8 is not one this build decodes: an opened model cannot list
    // these tensors, so only the header of the file says what they are.
    let spec = |name: &str, dims: &[u64], ty: u32| {
        let count: u64 = dims.iter().product();
        TensorSpec {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ty,
            data: vec![0u8; (count * 4) as usize],
        }
    };
    let specs = vec![
        spec("token_embd.weight", &[8, 16], 0),
        spec("blk.0.attn_q.weight", &[8, 8], 0),
        spec("blk.0.attn_output.weight", &[8, 8], 0),
        spec("blk.0.ffn_gate_inp.weight", &[8, 8], 8),
        spec("blk.0.ffn_gate_exps.weight", &[8, 16, 8], 8),
        spec("blk.0.ffn_down_exps.weight", &[16, 8, 8], 8),
    ];
    gguf_bytes_with_data(&kv, &specs, 32)
}

/// A model that carries a tensor type this build cannot decode is still
/// detected: the detector reads the tensor list from the header of the file, so
/// the kind, the vocabulary and the quantisation are known, and the refusal
/// says what the model is. Nothing in the trace may say that the detection was
/// limited to the metadata.
#[test]
fn a_model_with_a_tensor_type_this_build_cannot_decode_is_still_detected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("exotic.gguf");
    std::fs::write(&path, moe_fixture_with_an_unknown_tensor_type()).unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&path.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::OpenRefused { .. }))
    });

    let detection = rt
        .report(handle.id())
        .expect("the session is known")
        .detection
        .expect("the report carries the detection");
    assert_eq!(
        detection.facts.vocab_size,
        Some(16),
        "the vocabulary is read from the shape of the embedding matrix"
    );
    assert_eq!(
        detection.facts.dominant_quantisation.as_deref(),
        Some("Q8_0"),
        "the quantisation of the weights is named even when this build cannot decode it"
    );

    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::OpenRefused { reason } => Some(reason.clone()),
            _ => None,
        })
        .expect("the trace carries the reason");
    assert!(
        reason.contains("mixture-of-experts"),
        "the reason names the kind: {reason}"
    );
    assert!(
        !events.iter().any(|x| match &x.kind {
            EventKind::Note { text } => text.contains("tensor list could not be read"),
            _ => false,
        }),
        "the detection was not limited to the metadata: {events:?}"
    );

    rt.shutdown();
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_measured_path_uses_the_card_when_the_machine_has_one() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::new();
    let handle = rt.load(&model.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    let backend = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::BackendChosen { backend } => Some(backend.clone()),
            _ => None,
        })
        .expect("the trace names the backend");
    assert_eq!(backend, "cuda");

    rt.shutdown();
}

// ---------------------------------------------------------------------
// What was asked for before the model was loaded.
// ---------------------------------------------------------------------

/// The events of a load that ended, one way or the other.
fn load_events(rt: &Runtime, id: trace::TraceId) -> Vec<trace::Event> {
    wait_for(rt, id, |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    })
}

/// The text of a note of a trace.
fn note(events: &[trace::Event], needle: &str) -> Option<String> {
    events.iter().find_map(|x| match &x.kind {
        EventKind::Note { text } if text.contains(needle) => Some(text.clone()),
        _ => None,
    })
}

#[test]
fn a_context_set_before_the_load_is_the_context_of_the_session() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(64),
            ..LoadOptions::default()
        },
    );
    let events = load_events(&rt, handle.id());
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );

    let ctx = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::EngineReady { ctx, .. } => Some(*ctx),
            _ => None,
        })
        .expect("the engine is ready");
    assert_eq!(
        ctx, 64,
        "the session runs at the context that was asked for"
    );
    assert_eq!(
        rt.report(handle.id())
            .expect("the session is known")
            .context,
        Some(64)
    );
    assert!(
        note(&events, "64 tokens").is_some(),
        "the trace says the context was asked for: {events:?}"
    );
    // The tuner measured the backends at that context and at no other.
    let chosen = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::TuneSelected { candidates, .. } => Some(candidates.clone()),
            _ => None,
        })
        .expect("the trace carries the candidates");
    assert!(
        chosen.iter().all(|candidate| candidate.name.contains("64")),
        "every candidate is at the context that was asked for: {chosen:?}"
    );

    rt.shutdown();
}

#[test]
fn a_context_above_what_the_kernel_holds_is_built_as_it_was_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(20_000),
            ..LoadOptions::default()
        },
    );
    let events = load_events(&rt, handle.id());

    let text = note(&events, "positions the CUDA attention kernel")
        .expect("the trace says what the window will meet");
    assert!(
        text.contains("12288"),
        "the note names what the kernel holds: {text}"
    );
    assert!(
        text.contains("built at 20000 tokens"),
        "the note says the session is built at what was asked: {text}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "a window above what the kernel holds is not refused: {events:?}"
    );
    let ctx = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::EngineReady { ctx, .. } => Some(*ctx),
            _ => None,
        })
        .expect("the engine is ready");
    assert_eq!(
        ctx, 20_000,
        "the session runs at the window that was asked for"
    );
    assert_eq!(
        rt.report(handle.id())
            .expect("the session is known")
            .context,
        Some(20_000)
    );
    // The tuner measured at that context and at no other.
    let chosen = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::TuneSelected { candidates, .. } => Some(candidates.clone()),
            _ => None,
        })
        .expect("the trace carries the candidates");
    assert!(
        chosen
            .iter()
            .all(|candidate| candidate.name.contains("20000")),
        "every candidate is at the window that was asked for: {chosen:?}"
    );

    rt.shutdown();
}

#[test]
fn a_context_of_zero_runs_at_one_token_and_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(0),
            ..LoadOptions::default()
        },
    );
    let events = load_events(&rt, handle.id());
    let text = note(&events, "0 tokens").expect("the trace says what ran in its place");
    assert!(
        text.contains("1 token"),
        "the note names the window the session runs at: {text}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "a context of zero is not refused: {events:?}"
    );
    let ctx = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::EngineReady { ctx, .. } => Some(*ctx),
            _ => None,
        })
        .expect("the engine is ready");
    assert_eq!(
        ctx, 1,
        "the session runs at the smallest window that holds a token"
    );

    rt.shutdown();
}

#[test]
fn the_tokens_set_before_the_load_are_the_budget_of_a_call_that_names_none() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            max_tokens: Some(3),
            ..LoadOptions::default()
        },
    );
    load_events(&rt, handle.id());
    assert_eq!(
        rt.report(handle.id())
            .expect("the session is known")
            .max_tokens,
        Some(3),
        "the report carries what the session was asked for"
    );

    rt.call(handle.id(), "hello", CallParams::default())
        .unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    let params = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallStarted { params, .. } => Some(params.clone()),
            _ => None,
        })
        .expect("the call started");
    assert!(
        params.contains("3 tokens"),
        "the trace says the budget the call really had: {params}"
    );
    let tokens = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallFinished { tokens, .. } => Some(*tokens),
            _ => None,
        })
        .expect("the call finished");
    assert!(tokens <= 3, "the call produced {tokens} tokens");

    rt.shutdown();
}

#[test]
fn a_call_that_names_its_budget_keeps_it_against_the_session() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            max_tokens: Some(512),
            ..LoadOptions::default()
        },
    );
    load_events(&rt, handle.id());

    let params = CallParams {
        max_tokens: Some(1),
        ..CallParams::default()
    };
    rt.call(handle.id(), "hello", params).unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    let started = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallStarted { params, .. } => Some(params.clone()),
            _ => None,
        })
        .expect("the call started");
    assert!(
        started.contains("1 tokens"),
        "the budget the call named is the budget it had: {started}"
    );

    rt.shutdown();
}

#[test]
fn a_device_the_run_does_not_offer_is_not_used_and_said_so() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    // The CPU reference policy offers no GPU, whatever the machine has.
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            device: Some(BackendChoice::Cuda),
            ..LoadOptions::default()
        },
    );
    let events = load_events(&rt, handle.id());
    let text = note(&events, "the device the user asked for is not used")
        .expect("the trace says the device was not used");
    assert!(text.contains("CPU reference"), "{text}");
    assert!(text.contains("GPU"), "{text}");
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "a device this run cannot give is not a refusal: {events:?}"
    );
    let backend = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::BackendChosen { backend } => Some(backend.clone()),
            _ => None,
        })
        .expect("the trace names the backend");
    assert_eq!(
        backend, "cpu reference",
        "the session runs on what the run offers"
    );

    rt.shutdown();
}

#[test]
fn a_load_that_was_asked_for_nothing_is_the_load_the_product_always_made() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(&model.to_string_lossy(), LoadOptions::default());
    let events = load_events(&rt, handle.id());
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    let report = rt.report(handle.id()).expect("the session is known");
    assert_eq!(report.max_tokens, None, "nothing was asked for");
    assert!(report.ready);
    // The tuner chose the context: it is one of the lengths of its ladder.
    let ctx = report.context.expect("the session has a context");
    assert!(
        [512, 1024, 2048, 4096, 8192, 12_288].contains(&ctx),
        "the tuner chose {ctx}"
    );

    rt.shutdown();
}

// ---------------------------------------------------------------------
// No cap but the context window, and a budget that changes while the
// session runs.
// ---------------------------------------------------------------------

/// The prompt tokens and the tokens and the reason of the last ended call.
fn last_call(events: &[trace::Event]) -> (u32, u32, trace::StopReason) {
    let prompt = events
        .iter()
        .rev()
        .find_map(|x| match &x.kind {
            EventKind::CallPrompted { prompt_tokens, .. } => Some(*prompt_tokens),
            _ => None,
        })
        .expect("the call was prompted");
    events
        .iter()
        .rev()
        .find_map(|x| match &x.kind {
            EventKind::CallFinished {
                tokens, stop, ..
            } => Some((*tokens, *stop)),
            _ => None,
        })
        .map(|(tokens, stop)| (prompt, tokens, stop))
        .expect("the call finished")
}

#[test]
fn a_budget_of_until_the_context_is_full_fills_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(64),
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..LoadOptions::default()
        },
    );
    let events = load_events(&rt, handle.id());
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );

    rt.call(handle.id(), "hello", CallParams::default())
        .unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "no cap but the window is never refused: {events:?}"
    );
    let params = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallStarted { params, .. } => Some(params.clone()),
            _ => None,
        })
        .expect("the call started");
    assert!(
        params.contains("until the context is full"),
        "the trace says what the budget was: {params}"
    );
    let (prompt, tokens, stop) = last_call(&events);
    assert!(prompt + tokens <= 64, "{prompt} + {tokens} is above the window");
    if stop == trace::StopReason::Length {
        assert_eq!(
            prompt + tokens,
            64,
            "a reply that was cut off by the window filled it"
        );
    }

    rt.shutdown();
}

#[test]
fn a_call_that_names_no_cap_but_the_window_is_not_refused_for_its_budget() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(64),
            ..LoadOptions::default()
        },
    );
    load_events(&rt, handle.id());

    // No cap but the window is what the window is for: the call takes what the
    // window has left after its prompt.
    let params = CallParams {
        max_tokens: Some(UNTIL_CONTEXT_FULL),
        ..CallParams::default()
    };
    rt.call(handle.id(), "hello", params).unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "the call ran: {events:?}"
    );

    rt.shutdown();
}

#[test]
fn the_budget_of_a_session_that_is_loaded_can_be_changed_between_calls() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            max_tokens: Some(3),
            ..LoadOptions::default()
        },
    );
    load_events(&rt, handle.id());

    rt.call(handle.id(), "hello", CallParams::default())
        .unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
    });
    let (_, tokens, _) = last_call(&events);
    assert!(tokens <= 3, "the first call had the budget of the load");

    // The budget is a value of the calls, so it changes without a load.
    rt.set_call_defaults(
        handle.id(),
        CallDefaults {
            max_tokens: Some(7),
            ..CallDefaults::default()
        },
    )
    .unwrap();
    let events = call_and_wait(&rt, handle.id(), "hello", CallParams::default(), 1);
    let started = events
        .iter()
        .rev()
        .find_map(|x| match &x.kind {
            EventKind::CallStarted { params, .. } => Some(params.clone()),
            _ => None,
        })
        .expect("the second call started");
    assert!(
        started.contains("7 tokens"),
        "the call that named nothing took the new budget: {started}"
    );
    assert_eq!(
        rt.report(handle.id())
            .expect("the session is known")
            .max_tokens,
        Some(7),
        "the report carries the budget the session has now"
    );

    rt.shutdown();
}

#[test]
fn the_defaults_of_a_trace_that_does_not_exist_are_refused() {
    let rt = Runtime::new();
    let err = rt
        .set_call_defaults(trace::TraceId(9999), CallDefaults::default())
        .unwrap_err();
    assert!(matches!(err, barracuda::runtime::RuntimeError::NoSuchTrace));
    rt.shutdown();
}

/// A call that is stopped ends at once, and the trace says why it ended.
#[test]
fn a_call_that_is_stopped_ends_with_the_reason_it_was_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    rt.call(
        handle.id(),
        "hello",
        CallParams {
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..CallParams::default()
        },
    )
    .unwrap();
    // The session is busy from the moment the call is queued, so the stop is
    // asked for before the first token is produced.
    rt.stop(handle.id()).expect("the session is running a call");

    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
    });
    let stop = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallFinished { stop, .. } => Some(*stop),
            _ => None,
        })
        .expect("the call finished");
    assert_eq!(
        stop,
        trace::StopReason::Stopped,
        "the trace says the call was stopped: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "a call that was stopped did not fail: {events:?}"
    );
    rt.shutdown();
}

/// A session that is not running a call has nothing to stop.
#[test]
fn a_session_that_is_not_running_a_call_is_not_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    let err = rt.stop(handle.id()).unwrap_err();
    assert!(
        matches!(err, barracuda::runtime::RuntimeError::NotRunning),
        "a session at rest is not stopped: {err}"
    );
    rt.shutdown();
}

/// Unloading a session takes the model out of memory and keeps its trace, so
/// the log of what the session did can still be read.
#[test]
fn a_session_that_is_unloaded_leaves_memory_and_keeps_its_trace() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });
    assert!(
        rt.report(handle.id()).expect("the session is known").ready,
        "the session holds the model before it is unloaded"
    );

    rt.unload(handle.id()).expect("the session is unloaded");

    assert!(
        rt.report(handle.id()).is_none(),
        "the session is gone, so nothing holds the model"
    );
    assert!(
        rt.registry().handle(handle.id()).is_some(),
        "the trace of the session stays, so its log can be read"
    );
    let events = rt.registry().events_since(handle.id(), 0);
    assert!(
        events
            .iter()
            .any(|x| matches!(x.kind, EventKind::SessionUnloaded { .. })),
        "the trace says the model was unloaded: {events:?}"
    );
    assert!(
        rt.close(handle.id()).is_ok(),
        "the row of a session that was unloaded can still be deleted"
    );
    rt.shutdown();
}

/// A session that is answering a call is not unloaded under the user: the
/// call is stopped first.
#[test]
fn a_session_that_is_running_a_call_is_not_unloaded() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });
    rt.call(
        handle.id(),
        "hello",
        CallParams {
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..CallParams::default()
        },
    )
    .unwrap();

    let err = rt.unload(handle.id()).unwrap_err();
    assert!(
        matches!(err, barracuda::runtime::RuntimeError::Busy),
        "a session that is answering a call is not unloaded: {err}"
    );
    rt.stop(handle.id()).expect("the session is running a call");
    rt.shutdown();
}

/// The token ids of the last call that started in `events`, in the order the
/// call produced them.
fn tokens_of_the_last_call(events: &[trace::Event]) -> Vec<u32> {
    let call_id = events
        .iter()
        .filter_map(|x| match &x.kind {
            EventKind::CallStarted { call_id, .. } => Some(*call_id),
            _ => None,
        })
        .next_back()
        .expect("a call started");
    events
        .iter()
        .filter_map(|x| match &x.kind {
            EventKind::Token {
                call_id: id,
                token_id,
                ..
            } if *id == call_id => Some(*token_id),
            _ => None,
        })
        .collect()
}

#[test]
fn a_second_call_in_a_session_answers_what_the_first_one_answered() {
    // A session answers one call after another, and a call is a sequence of its
    // own: the same prompt with the same parameters must produce the same
    // tokens the second time. An engine that kept the state of the first
    // sequence would answer the second call with the memory of the first one,
    // which is what a model that carries its linear states, its n-gram window
    // and its pooled keys from one call into the next does.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen4exp.gguf");
    // Weights from a wide range: at the narrow one the deep blocks of the
    // architecture barely reach the answer, and two different sequences produce
    // the same tokens, so the test could not see the state that is carried.
    std::fs::write(
        &path,
        testutil::qwen4exp_fixture_with_tokenizer_scaled(11, 0.5),
    )
    .unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&path.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    let params = CallParams {
        ctx: Some(64),
        temperature: Some(0.0),
        max_tokens: Some(UNTIL_CONTEXT_FULL),
        ..CallParams::default()
    };
    let first =
        tokens_of_the_last_call(&call_and_wait(&rt, handle.id(), "hello", params.clone(), 0));
    let second = tokens_of_the_last_call(&call_and_wait(&rt, handle.id(), "hello", params, 1));

    assert!(!first.is_empty(), "the first call produced tokens");
    assert_eq!(
        first, second,
        "the same call, asked twice in one session, answered differently"
    );

    rt.shutdown();
}
