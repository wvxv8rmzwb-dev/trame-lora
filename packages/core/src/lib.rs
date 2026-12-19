pub mod data;
pub mod store;

pub fn hash_file(path: &std::path::Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    pub model: String,
    pub epochs: usize,
    pub rank: usize,
    pub learning_rate: f64,
    pub max_tokens: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model: "tiny-qwen2".into(),
            epochs: 3,
            rank: 4,
            learning_rate: 0.001,
            max_tokens: 256,
            seed: 42,
        }
    }
}

impl TrainConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            ["tiny-qwen2", "qwen2.5-0.5b"].contains(&self.model.as_str()),
            "Modèle inconnu"
        );
        ensure!((1..=50).contains(&self.epochs), "Époques : 1 à 50");
        ensure!([2, 4, 8, 16].contains(&self.rank), "Rang : 2, 4, 8 ou 16");
        ensure!(
            self.learning_rate.is_finite() && (0.000001..=0.01).contains(&self.learning_rate),
            "Taux d'apprentissage : 0.000001 à 0.01"
        );
        ensure!(
            (32..=2048).contains(&self.max_tokens),
            "Contexte : 32 à 2048 tokens"
        );
        Ok(())
    }
}

pub fn hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

pub fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}
