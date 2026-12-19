use harpia_core::traits::{Model, Tokenizer};
use harpia_local::{DType, Device, TextGenerator};
use trame_core::{
    TrainConfig,
    data::{Example, Message},
};

#[test]
fn trains_real_transformer_and_reloads_peft_adapter() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let base = trame_training::prepare_tiny(temp.path())?;
    let out = temp.path().join("adapter");
    let before_hash = trame_core::hash(&std::fs::read(base.join("model.safetensors"))?);
    let rows = vec![Example {
        messages: vec![
            Message {
                role: "user".into(),
                content: "the harpy eagle".into(),
            },
            Message {
                role: "assistant".into(),
                content: "eats sloths in the forest".into(),
            },
        ],
        group: None,
    }];
    let lm = TextGenerator::load(&base)?;
    assert!(
        !lm.tokenizer()
            .encode("the harpy eagle", false)?
            .ids
            .is_empty()
    );
    let prompt = lm.render_chat(&trame_training::messages(&Example {
        messages: rows[0].messages[..1].to_vec(),
        group: None,
    }))?;
    let before = lm.loglikelihood(&prompt, "eats sloths in the forest")?;
    let cfg = TrainConfig {
        epochs: 25,
        learning_rate: 0.01,
        max_tokens: 128,
        ..Default::default()
    };
    let mut losses = vec![];
    trame_training::train(&base, &out, &rows, &cfg, |_, _, loss| losses.push(loss))?;
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
    assert_eq!(
        before_hash,
        trame_core::hash(&std::fs::read(base.join("model.safetensors"))?)
    );
    trame_training::verify_base(&base, &out)?;
    let adapted = TextGenerator::load_with_adapter(&base, Some(&out), &Device::Cpu, DType::F32)?;
    let after = adapted.loglikelihood(&prompt, "eats sloths in the forest")?;
    assert!(after > before, "{before} -> {after}");
    assert!(out.join("adapter_config.json").exists());
    assert!(out.join("adapter_model.safetensors").exists());
    eprintln!(
        "LoRA réel : loss {} -> {}; loglikelihood {before} -> {after}; base inchangée",
        losses[0],
        losses.last().unwrap()
    );
    Ok(())
}
