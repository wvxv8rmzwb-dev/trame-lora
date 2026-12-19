use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use trame_core::store::Store;

pub fn serve(root: &Path) -> Result<()> {
    let store = Store::new(root)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join("worker.lock"))?;
    lock.try_lock_exclusive()
        .context("Un worker est déjà actif")?;
    store.recover()?;
    loop {
        let resource = resource_lock(root)?;
        if resource.try_lock_exclusive().is_ok()
            && let Some(id) = store.claim()?
        {
            let result = run_child(&store, &id);
            if let Err(e) = result {
                store.finish(&id, "failed", Some(&format!("{e:#}")))?;
            }
        }
        drop(resource);
        std::thread::sleep(Duration::from_millis(300));
    }
}

fn run_child(store: &Store, id: &str) -> Result<()> {
    let dir = store.run_dir(id)?;
    let log = std::fs::File::create(dir.join("worker.log"))?;
    let mut child = Command::new(std::env::current_exe()?)
        .args(["train", id])
        .env("TRAME_VAR", &store.root)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if status.success() {
                store.finish(id, "succeeded", None)?;
            } else {
                let error = std::fs::read_to_string(dir.join("error.txt")).unwrap_or_else(|_| {
                    format!("Processus terminé : {status}. Consulter worker.log.")
                });
                store.finish(id, "failed", Some(&error))?;
            }
            return Ok(());
        }
        if store.run(id)?.cancel || start.elapsed() > Duration::from_secs(3600) {
            child.kill()?;
            child.wait()?;
            if start.elapsed() > Duration::from_secs(3600) {
                store.finish(id, "failed", Some("Durée maximale dépassée (1 heure)"))?;
            } else {
                store.finish(id, "cancelled", None)?;
            }
            return Ok(());
        }
        store.heartbeat(id)?;
        std::thread::sleep(Duration::from_millis(200));
    }
}

pub fn train_job(root: &Path, id: &str) -> Result<()> {
    let store = Store::new(root)?;
    let run = store.run(id)?;
    let dir = store.run_dir(id)?;
    let result = (|| -> Result<()> {
        ensure!(store.worker_alive(id)?, "Tâche inactive");
        let base = trame_training::model_dir(root, &run.config.model);
        let dataset = store.dataset(&run.dataset_id)?;
        ensure!(dataset.ready(), "Données invalides");
        // Tokenize all partitions up front; oversized held-out samples must not fail after training.
        trame_training::samples(&base, &dataset.validation, run.config.max_tokens)?;
        trame_training::samples(&base, &dataset.test, run.config.max_tokens)?;
        let mut log = std::fs::File::create(dir.join("metrics.jsonl"))?;
        trame_training::train(
            &base,
            &dir.join("adapter"),
            &dataset.train,
            &run.config,
            |step, total, loss| {
                // A child whose supervisor disappears exits at the next optimizer boundary.
                if !store.worker_alive(id).unwrap_or(false) {
                    std::process::exit(2);
                }
                if let Err(err) = store.progress(id, step, total, loss) {
                    eprintln!("{err}");
                    std::process::exit(3);
                }
                if let Err(err) = writeln!(
                    log,
                    "{}",
                    serde_json::json!({"step":step,"total":total,"loss":loss})
                ) {
                    eprintln!("{err}");
                    std::process::exit(4);
                }
            },
        )?;
        ensure!(store.worker_alive(id)?, "Worker interrompu");
        let report = trame_evaluation::evaluate(
            &base,
            &dir.join("adapter"),
            &dataset.validation,
            "validation",
        )?;
        std::fs::write(
            dir.join("evaluation.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        std::fs::write(
            dir.join("dataset-manifest.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "source_sha256":dataset.sha256,"train":dataset.train.len(),"validation":dataset.validation.len(),"test":dataset.test.len(),"split_seed":42
            }))?,
        )?;
        Ok(())
    })();
    if let Err(e) = &result {
        std::fs::write(dir.join("error.txt"), format!("{e:#}"))?;
    }
    result
}

pub fn compare_job(root: &Path, id: &str, prompt: &str) -> Result<String> {
    let resource = resource_lock(root)?;
    resource
        .try_lock_exclusive()
        .context("Le moteur est occupé par une autre tâche ; réessayer après sa fin")?;
    let store = Store::new(root)?;
    let run = store.run(id)?;
    ensure!(run.state == "succeeded", "Entraînement non terminé");
    Ok(serde_json::to_string(&trame_inference::compare(
        &trame_training::model_dir(root, &run.config.model),
        &store.run_dir(id)?.join("adapter"),
        prompt,
    )?)?)
}

fn resource_lock(root: &Path) -> Result<std::fs::File> {
    Ok(std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join("engine.lock"))?)
}
