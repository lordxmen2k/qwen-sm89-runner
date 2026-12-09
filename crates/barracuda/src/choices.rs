//! The values the two dropdowns of a load offer.
//!
//! The context window is a ladder of powers of two, shown in the K form, and
//! it stops where the context the model was trained for stops. The budget of a
//! reply is a ladder of its own, and it stops below the context window: the
//! prompt and the reply share the window, so a reply as long as the window can
//! never fit beside its prompt.
//!
//! Everything here is arithmetic on facts. The facts of a model are read from
//! the header of its file alone, so no weight is ever touched to draw a
//! dropdown. A number that could not be read is `None` and is never filled in:
//! an estimate that is not known is not shown.

use std::path::Path;

/// The context lengths the dropdown offers, with the label each is shown with.
///
/// The label is the K form; the number is the exact value.
pub const CONTEXT_LADDER: [(usize, &str); 10] = [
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
];

/// The budgets of a reply the dropdown offers, with the label of each.
pub const MAX_TOKEN_LADDER: [(usize, &str); 8] = [
    (256, "256"),
    (512, "512"),
    (1024, "1K"),
    (2048, "2K"),
    (4096, "4K"),
    (8192, "8K"),
    (16384, "16K"),
    (32768, "32K"),
];

/// The label of the budget that has no cap but the context window.
pub const UNTIL_FULL_LABEL: &str = "Until context is full";

/// The number that budget is written as, in a field and in the settings file.
///
/// It is what llama.cpp writes for the same choice.
pub const UNTIL_FULL_NUMBER: i64 = -1;

/// The context the product asks for when nothing was asked for.
pub const DEFAULT_CONTEXT: usize = 8192;

/// The budget of a reply when nothing was asked for.
pub const DEFAULT_BUDGET: i64 = 2048;

/// The budget of a reply to a model that thinks before it answers.
///
/// The tokens of the thought count against the budget of the reply, so a
/// shorter budget cuts the answer off in the middle of the thought.
pub const THINKING_BUDGET: i64 = 8192;

/// The label of the entry that leaves the choice to the tuner.
pub const AUTO_LABEL: &str = "auto";

/// The label of the entry that reminds a reader the field can be typed in.
pub const CUSTOM_LABEL: &str = "Custom";

/// What the header of a model file says about the two dropdowns.
///
/// Every field is `None` when the file does not say it, and is never a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Facts {
    /// `<arch>.context_length`: the context the model was trained for.
    pub native_context: Option<usize>,
    /// The bytes one token of key and value cache costs.
    pub kv_bytes_per_token: Option<u64>,
    /// Whether the vocabulary holds the tokens that open and close a thought.
    pub thinks: Option<bool>,
}

impl Facts {
    /// The facts of a model that is not on the machine, or whose header could
    /// not be read: nothing is known about it.
    pub fn unknown() -> Facts {
        Facts::default()
    }

    /// Reads the facts from the header of the file at `path`.
    ///
    /// Only the header is read, through a read-only map of the file: no weight
    /// is touched, and a model of any size answers in the time it takes to read
    /// its metadata.
    pub fn read(path: &Path) -> Result<Facts, String> {
        let shard = gguf::Shard::open(path)
            .map_err(|e| format!("cannot read the header of {}: {e}", path.display()))?;
        let detection = model::detect::detect_file(&shard.file);
        Ok(Facts {
            native_context: detection.facts.context_length.map(|c| c as usize),
            kv_bytes_per_token: detection.kv_bytes_per_token(),
            thinks: model::detect::has_think_tokens(&shard.file.metadata),
        })
    }
}

/// One entry of a dropdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// What the entry is shown as.
    pub label: String,
    /// What the entry writes into the field, when it writes anything.
    pub value: Option<String>,
    /// What is written beside the entry: the estimate of a context, or what
    /// the entry means.
    pub note: Option<String>,
    /// Whether the entry may be picked.
    pub enabled: bool,
    /// Why the entry may not be picked, when it may not.
    pub refusal: Option<String>,
}

impl Choice {
    /// An entry that writes `value` and may be picked.
    fn of(label: &str, value: Option<String>, note: Option<String>) -> Choice {
        Choice {
            label: label.to_string(),
            value,
            note,
            enabled: true,
            refusal: None,
        }
    }
}

/// The entries of the context dropdown.
///
/// The ladder stops at the context the model was trained for, when it is
/// known; a model that is not on the machine yet is offered the whole ladder,
/// because nothing is known about it. Every entry can be picked: the length is
/// the decision to try it, so nothing in this dropdown is ever greyed out. An
/// entry above the `cap` of this build is offered with what this build supports
/// written beside it, and a load that asks for more than that is refused with
/// the reason. `room` is what the device has free: an entry whose cache does
/// not fit it is warned about and still offered.
pub fn context_choices(facts: &Facts, room: Option<u64>, cap: usize) -> Vec<Choice> {
    let mut out = Vec::with_capacity(CONTEXT_LADDER.len() + 2);
    out.push(Choice::of(
        AUTO_LABEL,
        Some(AUTO_LABEL.to_string()),
        Some("the tuner chooses".to_string()),
    ));
    for (context, label) in CONTEXT_LADDER {
        if facts.native_context.is_some_and(|native| context > native) {
            continue;
        }
        let estimate = facts
            .kv_bytes_per_token
            .map(|per_token| estimate(per_token.saturating_mul(context as u64), room));
        let note = if context > cap {
            // The entry is offered and can be picked. What this build supports
            // is written beside it, so the length is never a mystery, and the
            // load refuses it with the same reason.
            let limit = format!(
                "this build supports {cap} positions, so {label} is refused when it is loaded"
            );
            Some(match estimate {
                Some(estimate) => format!("{estimate} — {limit}"),
                None => limit,
            })
        } else {
            estimate
        };
        out.push(Choice::of(label, Some(context.to_string()), note));
    }
    out.push(Choice::of(
        CUSTOM_LABEL,
        None,
        Some("type any number of tokens".to_string()),
    ));
    out
}

/// What the cache of a context costs, beside the option.
///
/// The estimate is the bytes of one token times the context. It is an
/// estimate of an allocation the engine will make, and it says so with the
/// sign of an approximation; it is never a measurement.
fn estimate(bytes: u64, room: Option<u64>) -> String {
    let size = format_bytes(bytes);
    match room {
        Some(room) if bytes > room => format!(
            "≈ {size} of cache, more than the {} free",
            format_bytes(room)
        ),
        _ => format!("≈ {size} of cache"),
    }
}

/// The entries of the budget dropdown.
///
/// A budget must be below the context window, so an entry that is not is shown
/// and cannot be picked, with the reason beside it. The entry that has no cap
/// but the window is always offered: the window is what caps it.
pub fn budget_choices(context: Option<usize>) -> Vec<Choice> {
    let mut out = Vec::with_capacity(MAX_TOKEN_LADDER.len() + 1);
    for (tokens, label) in MAX_TOKEN_LADDER {
        let mut choice = Choice::of(label, Some(tokens.to_string()), None);
        if let Some(context) = context {
            if tokens >= context {
                choice.enabled = false;
                choice.refusal = Some(format!(
                    "a reply of {label} is not below the context window of {context} tokens"
                ));
            }
        }
        out.push(choice);
    }
    out.push(Choice::of(
        UNTIL_FULL_LABEL,
        Some(UNTIL_FULL_NUMBER.to_string()),
        Some("no cap but the context window".to_string()),
    ));
    out
}

/// The budget a context window allows, when the budget that was asked for is
/// not below it.
///
/// The longest budget of the ladder that is below the window is the answer;
/// when the window is shorter than every budget of the ladder, the answer is
/// one token less than the window. A budget that has no cap stays as it is:
/// the window is the cap.
pub fn clamp_budget(budget: i64, context: usize) -> i64 {
    if budget == UNTIL_FULL_NUMBER || budget < 0 {
        return budget;
    }
    let window = i64::try_from(context).unwrap_or(i64::MAX);
    if budget < window {
        return budget;
    }
    MAX_TOKEN_LADDER
        .iter()
        .map(|(tokens, _)| *tokens as i64)
        .filter(|tokens| *tokens < window)
        .max()
        .unwrap_or(window - 1)
}

/// The context the product asks for when nothing was asked for: 8K, or the
/// longest context of the ladder the model was trained for when that is
/// shorter, or the context of the model when it is shorter than the ladder.
///
/// The window is never above the `cap` of this build: a default that the build
/// refuses would make the first load fail with a refusal nobody asked for.
pub fn default_context(native: Option<usize>, cap: usize) -> usize {
    let limit = match native {
        Some(native) => native.min(cap),
        None => cap,
    };
    if limit >= DEFAULT_CONTEXT {
        return DEFAULT_CONTEXT;
    }
    CONTEXT_LADDER
        .iter()
        .map(|(context, _)| *context)
        .filter(|context| *context <= limit)
        .max()
        .unwrap_or(limit)
}

/// The budget the product asks for when nothing was asked for.
///
/// A model that thinks gets the longer budget, because the tokens of the
/// thought count against the budget of the reply. Either budget is brought
/// below the context window when the window is known.
pub fn default_budget(thinks: Option<bool>, context: Option<usize>) -> i64 {
    let wanted = if thinks == Some(true) {
        THINKING_BUDGET
    } else {
        DEFAULT_BUDGET
    };
    match context {
        Some(context) => clamp_budget(wanted, context),
        None => wanted,
    }
}

/// The context and the budget a model gets when nothing was asked for.
///
/// The context is 8K, or the longest the model was trained for when that is
/// shorter, and never above the `cap` of this build. A model that thinks wants
/// 8192 tokens, and a budget has to be below the window, so such a model gets
/// the shortest window of the ladder that holds its budget — when this build
/// can load that window and the model was trained for it. When no such window
/// can be loaded, the window stays where it is and the budget is brought below
/// it, so the pair is always one that can be loaded.
pub fn defaults(native: Option<usize>, thinks: Option<bool>, cap: usize) -> (usize, i64) {
    let budget = if thinks == Some(true) {
        THINKING_BUDGET
    } else {
        DEFAULT_BUDGET
    };
    let mut context = default_context(native, cap);
    if budget >= context as i64 {
        if let Some(longer) = CONTEXT_LADDER
            .iter()
            .map(|(context, _)| *context)
            .find(|context| {
                (*context as i64) > budget
                    && *context <= cap
                    && native.is_none_or(|native| *context <= native)
            })
        {
            context = longer;
        }
    }
    (context, clamp_budget(budget, context))
}

/// A number of bytes in the unit that reads best.
pub fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = KIB * 1024;
    const GIB: u64 = MIB * 1024;

    fn scaled(value: f64, unit: &str) -> String {
        // A tenth is shown only when there is one: 1.5 GiB, and 32 MiB.
        if value.fract() > 1e-9 {
            format!("{value:.1} {unit}")
        } else {
            format!("{value:.0} {unit}")
        }
    }

    if bytes < KIB {
        format!("{bytes} B")
    } else if bytes < MIB {
        scaled(bytes as f64 / KIB as f64, "KiB")
    } else if bytes < GIB {
        scaled(bytes as f64 / MIB as f64, "MiB")
    } else {
        scaled(bytes as f64 / GIB as f64, "GiB")
    }
}
