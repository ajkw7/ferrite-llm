#![no_main]

//! Reads arbitrary bytes as a model file, and uses what was accepted.

use std::sync::OnceLock;

use ferrite_gguf::{
    GgmlType, GgufFile, GgufWriter, ModelConfig, SyntheticModelConfig, Tokenizer,
    build_synthetic_llama_gguf,
};
use libfuzzer_sys::{fuzz_mutator, fuzz_target, fuzzer_mutate};

/// The metadata of a working model without its weights, so that mutations start from a file
/// that gets past the first checks.
fn valid_model() -> &'static [u8] {
    static MODEL: OnceLock<Vec<u8>> = OnceLock::new();
    MODEL.get_or_init(|| {
        let model = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))
            .expect("synthetic model");
        let model = GgufFile::from_bytes(model).expect("valid model");
        let mut writer = GgufWriter::new(model.alignment());
        for (key, value) in model.metadata() {
            writer.add_metadata(key.clone(), value.clone());
        }
        writer.to_bytes().expect("model without weights")
    })
}

fuzz_mutator!(
    |data: &mut [u8], size: usize, max_size: usize, _seed: u32| {
        let model = valid_model();
        if size < 4 && model.len() <= max_size {
            data[..model.len()].copy_from_slice(model);
            return fuzzer_mutate(data, model.len(), max_size);
        }
        fuzzer_mutate(data, size, max_size)
    }
);

fuzz_target!(|data: &[u8]| {
    let Ok(model) = GgufFile::from_bytes(data.to_vec()) else {
        return;
    };
    for tensor in model.tensors() {
        // Two tensors may have the same name, but each must be readable.
        model.tensor_data(&tensor.name).expect("accepted tensor");
    }
    let _ = ModelConfig::from_gguf(&model);
    if let Ok(tokenizer) = Tokenizer::from_gguf(&model) {
        for text in ["", "Hello, world! 123", " \n\t ", "né 你好 🦀 </s>\0"] {
            let ids = tokenizer.encode(text, true);
            let _ = tokenizer.decode(&ids);
        }
        for id in [
            0,
            1,
            tokenizer.bos_token_id(),
            tokenizer.eos_token_id(),
            u32::MAX,
        ] {
            let _ = tokenizer.token_bytes(id);
        }
    }
});
