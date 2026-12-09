//! The memory plan of a qwen4exp model.
//!
//! A qwen4exp engine does not keep its cache where a classic engine keeps one,
//! and it never moves the table of its n-gram embedding at all, so the plan has
//! to say what the device holds, what stays in system memory and what is read
//! from the file. A plan that counted them all as device memory would promise
//! room the machine has not got.

use gguf::GgufModel;
use model::qwen4exp::{validate, Qwen4ExpConfig};
use model::plan_qwen4exp;
use testutil::qwen4exp_fixture_seeded;

/// The fixture on disk, opened the way a real model is opened.
fn open(bytes: &[u8]) -> (tempfile::NamedTempFile, GgufModel) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), bytes).expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    (file, model)
}

const GIB: usize = 1024 * 1024 * 1024;

#[test]
fn the_table_of_the_n_gram_embedding_is_not_a_weight_of_the_device() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    let plan = plan_qwen4exp(&model, &cfg, &map, 512, 8 * GIB).unwrap();

    let table = model
        .tensor("per_layer_token_embd.weight")
        .unwrap()
        .expect("the fixture carries the table");
    let table_bytes = quant::byte_len(table.info.ggml_type, table.info.element_count()).unwrap();
    assert_eq!(
        plan.table_bytes, table_bytes,
        "the table is reported apart, and whole"
    );

    let all: usize = model
        .tensors()
        .unwrap()
        .iter()
        .map(|t| quant::byte_len(t.info.ggml_type, t.info.element_count()).unwrap_or(0))
        .sum();
    assert!(
        plan.device.weights_bytes < all,
        "the weights of the device are less than every tensor of the file: {} against {all}",
        plan.device.weights_bytes
    );
}

#[test]
fn the_blocks_of_the_prediction_head_take_no_room_on_a_device() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    let plan = plan_qwen4exp(&model, &cfg, &map, 512, 8 * GIB).unwrap();

    // The fixture declares one prediction layer, whose tensors are named
    // blk.<trunk>.nextn.*. A forward pass reads the trunk alone.
    let head: usize = model
        .tensors()
        .unwrap()
        .iter()
        .filter(|t| t.info.name.starts_with("blk.4.nextn."))
        .map(|t| quant::byte_len(t.info.ggml_type, t.info.element_count()).unwrap_or(0))
        .sum();
    assert!(head > 0, "the fixture carries a prediction head");
    let table = plan.table_bytes;
    let every_tensor: usize = model
        .tensors()
        .unwrap()
        .iter()
        .map(|t| quant::byte_len(t.info.ggml_type, t.info.element_count()).unwrap_or(0))
        .sum();
    assert_eq!(
        plan.device.weights_bytes,
        every_tensor - table - head,
        "the device holds the trunk and nothing else"
    );
}

#[test]
fn the_cache_of_the_engine_is_counted_in_the_memory_it_lives_in() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    let plan = plan_qwen4exp(&model, &cfg, &map, 512, 8 * GIB).unwrap();

    assert!(plan.host_bytes > 0, "the engine keeps keys and values");
    let shared = plan.shared_memory();
    assert_eq!(
        shared.kv_bytes,
        plan.device.kv_bytes + plan.host_bytes,
        "the cache of a backend whose buffers are system memory is counted with them"
    );
    assert_eq!(shared.total_bytes, plan.device.total_bytes + plan.host_bytes);
    assert!(
        shared.total_bytes > plan.device.total_bytes,
        "a card is never charged for the cache it does not hold"
    );
}

#[test]
fn the_cache_grows_with_the_context() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let small = plan_qwen4exp(&model, &cfg, &map, 512, 8 * GIB).unwrap();
    let large = plan_qwen4exp(&model, &cfg, &map, 4096, 8 * GIB).unwrap();
    assert!(
        large.device.kv_bytes > small.device.kv_bytes,
        "the pooled keys of the indexer grow with the context"
    );
    assert!(
        large.host_bytes > small.host_bytes,
        "the keys and the values grow with the context"
    );
    assert_eq!(
        large.device.activation_bytes, small.device.activation_bytes,
        "what one token needs is the same at every context"
    );
}

#[test]
fn a_model_that_needs_more_than_the_device_has_does_not_fit() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let roomy = plan_qwen4exp(&model, &cfg, &map, 512, 8 * GIB).unwrap();
    assert!(roomy.device.fits);

    let tight = plan_qwen4exp(&model, &cfg, &map, 512, 1024 * 1024).unwrap();
    assert!(!tight.device.fits, "a megabyte holds no model");
    assert_eq!(
        tight.device.max_ctx_that_fits, None,
        "no context fits in a megabyte"
    );
}
