use anyhow::{Result, ensure};
use harpia_core::traits::Model;
use harpia_local::{DType, Device, TextGenerator};
use serde::{Deserialize, Serialize};
use std::path::Path;
use trame_core::data::Example;

#[derive(Debug, Serialize, Deserialize)]
pub struct Report {
    pub split: String,
    pub count: usize,
    pub base_mean_loglikelihood: f64,
    pub adapted_mean_loglikelihood: f64,
}

pub fn evaluate(base: &Path, adapter: &Path, rows: &[Example], split: &str) -> Result<Report> {
    ensure!(!rows.is_empty(), "Ensemble d'évaluation vide");
    trame_training::verify_base(base, adapter)?;
    let score = |path| -> Result<f64> {
        let model = TextGenerator::load_with_adapter(base, path, &Device::Cpu, DType::F32)?;
        let mut total = 0.0;
        for e in rows {
            let mut messages = trame_training::messages(e);
            messages.pop();
            let prompt = model.render_chat(&messages)?;
            total += model.loglikelihood(&prompt, &e.messages.last().unwrap().content)?;
        }
        Ok(total / rows.len() as f64)
    };
    Ok(Report {
        split: split.into(),
        count: rows.len(),
        base_mean_loglikelihood: score(None)?,
        adapted_mean_loglikelihood: score(Some(adapter))?,
    })
}
