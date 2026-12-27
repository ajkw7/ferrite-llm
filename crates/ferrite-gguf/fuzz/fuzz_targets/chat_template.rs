#![no_main]

//! Runs arbitrary chat templates, which come with the model file. They must neither crash nor
//! exceed their budget; libFuzzer's `-timeout` and `-rss_limit_mb` notice the latter.

use std::sync::OnceLock;

use ferrite_gguf::{
    GgmlType, GgufFile, GgufWriter, MetadataValue, SyntheticModelConfig, Tokenizer,
    build_synthetic_llama_gguf,
};
use libfuzzer_sys::fuzz_target;

const TEMPLATE_KEY: &str = "tokenizer.chat_template";

fn metadata() -> &'static [(String, MetadataValue)] {
    static METADATA: OnceLock<Vec<(String, MetadataValue)>> = OnceLock::new();
    METADATA.get_or_init(|| {
        let model = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))
            .expect("synthetic model");
        let model = GgufFile::from_bytes(model).expect("valid model");
        let all = model.metadata().iter();
        all.filter(|(key, _)| *key != TEMPLATE_KEY)
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    })
}

fuzz_target!(|template: &str| {
    let mut writer = GgufWriter::new(32);
    for (key, value) in metadata() {
        writer.add_metadata(key.clone(), value.clone());
    }
    writer.add_metadata(TEMPLATE_KEY, MetadataValue::String(template.to_string()));
    let bytes = writer.to_bytes().expect("model");
    let model = GgufFile::from_bytes(bytes).expect("valid model");
    let Ok(tokenizer) = Tokenizer::from_gguf(&model) else {
        return;
    };
    let messages = [
        ("system", "Be brief."),
        ("user", "Hi {{ 1 }}"),
        ("assistant", ""),
    ]
    .map(|(role, text)| (role.to_string(), text.to_string()));
    let _ = tokenizer.format_chat(&messages);
});
