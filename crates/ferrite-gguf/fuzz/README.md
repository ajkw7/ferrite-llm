# ferrite-gguf fuzz targets

[`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) targets for model files, which are often downloaded from strangers:

- `load_model` — `GgufFile::from_bytes` on arbitrary bytes, then the tensors, the model config and the tokenizer of what it accepts. Starts from the metadata of a synthetic model.
- `chat_template` — compiling and running an arbitrary `tokenizer.chat_template`.

## Run

```sh
cargo install cargo-fuzz
cd crates/ferrite-gguf
cargo +nightly fuzz run load_model -- -max_len=65536 -max_total_time=300
mkdir -p fuzz/corpus/chat_template
cargo +nightly fuzz run --sanitizer none chat_template fuzz/corpus/chat_template fuzz/seeds/chat_template -- \
  -dict=fuzz/chat_template.dict -max_len=2048 -timeout=20 -max_total_time=300
```

`chat_template` is over ten times slower with a sanitizer, because each rendering gets a large stack of its own.
The code is safe Rust, where panics and timeouts are what to look for.

Needs nightly Rust on Linux, macOS or WSL.
