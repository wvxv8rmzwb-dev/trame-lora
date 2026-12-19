use anyhow::{Result, ensure};
use harpia_core::{traits::Tokenizer, types::Message};
use harpia_local::{DType, Device, TextGenerator};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize, Deserialize)]
pub struct Comparison {
    pub before: String,
    pub after: String,
    pub seed: u64,
    pub max_new_tokens: u32,
}

pub fn compare(base: &Path, adapter: &Path, prompt: &str) -> Result<Comparison> {
    ensure!(
        !prompt.trim().is_empty() && prompt.len() <= 8192,
        "Question vide ou supérieure à 8 Ko"
    );
    trame_training::verify_base(base, adapter)?;
    let generate = |path| -> Result<String> {
        let model = TextGenerator::load_with_adapter(base, path, &Device::Cpu, DType::F32)?;
        let rendered = model.render_chat(&[Message::user(prompt)])?;
        let ids = model.tokenizer().encode(&rendered, false)?.ids;
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(base.join("config.json"))?)?;
        let context = config["max_position_embeddings"].as_u64().unwrap_or(2048) as usize;
        ensure!(
            ids.len() + 64 <= context,
            "Question trop longue : prévoir 64 tokens libres dans le contexte de {context} tokens"
        );
        let mut params = model.default_params();
        params.max_new_tokens = 64;
        params.temperature = 0.0;
        params.seed = Some(42);
        Ok(model.generate_with(&ids, &params, None, |_| {})?.text)
    };
    Ok(Comparison {
        before: generate(None)?,
        after: generate(Some(adapter))?,
        seed: 42,
        max_new_tokens: 64,
    })
}
