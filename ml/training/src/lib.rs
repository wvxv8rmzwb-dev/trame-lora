use anyhow::{Context, Result, ensure};
use harpia_core::{
    traits::{ChatTemplate, Tokenizer},
    types::Message,
};
use harpia_data::{
    pack::TokenizedSample,
    template::{JinjaChatTemplate, loss_mask},
    tokenize::HfTokenizer,
};
pub use harpia_local;
use harpia_train::{LoraConfig, LoraTrainConfig, train_lora_sft};
use std::path::{Path, PathBuf};
use trame_core::{TrainConfig, data::Example, hash_file};

pub fn model_dir(root: &Path, model: &str) -> PathBuf {
    root.join("models").join(model)
}

pub fn prepare_tiny(root: &Path) -> Result<PathBuf> {
    let dir = model_dir(root, "tiny-qwen2");
    if !dir.join("model.safetensors").exists() {
        harpia_local::testing::qwen2(&dir)?;
    }
    Ok(dir)
}

pub fn messages(e: &Example) -> Vec<Message> {
    e.messages
        .iter()
        .map(|m| match m.role.as_str() {
            "system" => Message::system(&m.content),
            "assistant" => Message::assistant(&m.content),
            _ => Message::user(&m.content),
        })
        .collect()
}

pub fn samples(base: &Path, rows: &[Example], max: usize) -> Result<Vec<TokenizedSample>> {
    let tok = HfTokenizer::from_file(base.join("tokenizer.json"))?;
    let template = JinjaChatTemplate::from_tokenizer_config(base.join("tokenizer_config.json"))?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(base.join("config.json"))?)?;
    let limit = max.min(
        cfg["max_position_embeddings"]
            .as_u64()
            .unwrap_or(max as u64) as usize,
    );
    rows.iter().enumerate().map(|(i,e)| {
        let rendered = template.render_with_spans(&messages(e))?;
        let enc = tok.encode(&rendered.text, false)?;
        ensure!(enc.ids.len() <= limit, "Exemple {} : {} tokens, limite {}. Raccourcir la conversation ou augmenter le contexte.",i+1,enc.ids.len(),limit);
        ensure!(enc.ids.len() >= 2, "Exemple {} : trop peu de tokens",i+1);
        let mask = loss_mask(&enc.offsets, &rendered.assistant_spans);
        ensure!(mask.iter().skip(1).any(|&v|v), "Exemple {} : aucune cible assistant tokenisée",i+1);
        Ok(TokenizedSample { ids: enc.ids, loss_mask: mask })
    }).collect()
}

pub fn train(
    base: &Path,
    out: &Path,
    rows: &[Example],
    cfg: &TrainConfig,
    on_step: impl FnMut(usize, usize, f64),
) -> Result<()> {
    cfg.validate()?;
    ensure!(!rows.is_empty(), "Ensemble d'entraînement vide");
    let samples = samples(base, rows, cfg.max_tokens)?;
    let config = LoraTrainConfig {
        lora: LoraConfig {
            r: cfg.rank,
            alpha: (cfg.rank * 2) as f64,
            dropout: 0.0,
            ..Default::default()
        },
        epochs: cfg.epochs,
        lr: cfg.learning_rate,
        max_len: cfg.max_tokens,
        seed: cfg.seed,
        warmup_ratio: 0.0,
        ..Default::default()
    };
    train_lora_sft(base, out, &config, &samples, on_step).context("Échec du moteur LoRA")?;
    // Hash all inference inputs, including the base weights. No model code is executed.
    let mut files = std::fs::read_dir(base)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|v| v.to_str()),
                Some("json" | "safetensors")
            )
        })
        .collect::<Vec<_>>();
    files.sort();
    let mut manifest = serde_json::Map::new();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        manifest.insert(name, serde_json::json!(hash_file(&path)?));
    }
    std::fs::write(
        out.join("base-manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    std::fs::write(
        out.join("trame-config.json"),
        serde_json::to_vec_pretty(cfg)?,
    )?;
    Ok(())
}

pub fn verify_base(base: &Path, adapter: &Path) -> Result<()> {
    let manifest: std::collections::BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(adapter.join("base-manifest.json"))?)?;
    ensure!(
        ["config.json", "tokenizer.json", "tokenizer_config.json"]
            .iter()
            .all(|n| manifest.contains_key(*n))
            && manifest.keys().any(|n| n.ends_with(".safetensors")),
        "Manifeste de base incomplet"
    );
    for (name, expected) in manifest {
        ensure!(
            Path::new(&name).components().count() == 1,
            "Nom de fichier de base invalide"
        );
        ensure!(
            hash_file(&base.join(&name))? == expected,
            "Base incompatible : {name}"
        );
    }
    Ok(())
}
