use anyhow::{Context, Result, ensure};
use reqwest::blocking::{Client, multipart};
use serde_json::Value;
use std::{
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/PID", &self.0.id().to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-TERM", "--", &format!("-{}", self.0.id())])
                .status();
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn csrf(html: &str) -> Result<String> {
    Ok(html
        .split("name=\"csrf\" value=\"")
        .nth(1)
        .context("Jeton absent")?
        .split('"')
        .next()
        .unwrap()
        .into())
}
fn wait(client: &Client, url: &str, states: &[&str]) -> Result<Value> {
    let start = Instant::now();
    loop {
        let run: Value = client.get(url).send()?.error_for_status()?.json()?;
        if states.contains(&run["state"].as_str().unwrap_or("")) {
            return Ok(run);
        }
        ensure!(
            start.elapsed() < Duration::from_secs(90),
            "Délai dépassé : {run}"
        );
        thread::sleep(Duration::from_millis(100));
    }
}
#[test]
fn browser_workflow_trains_stops_fails_and_exports() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let bin = env!("CARGO_BIN_EXE_trame");
    ensure!(
        Command::new(bin)
            .arg("init-tiny")
            .env("TRAME_VAR", temp.path())
            .status()?
            .success(),
        "Initialisation"
    );
    let socket = std::net::TcpListener::bind("127.0.0.1:0")?;
    let port = socket.local_addr()?.port();
    drop(socket);
    let mut command = Command::new(bin);
    command
        .arg("serve")
        .env("TRAME_VAR", temp.path())
        .env("TRAME_PORT", port.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let _server = Server(command.spawn()?);
    let base = format!("http://127.0.0.1:{port}");
    let client = Client::builder()
        .timeout(Duration::from_secs(90))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let start = Instant::now();
    let html = loop {
        if let Ok(r) = client.get(&base).send() {
            break r.error_for_status()?.text()?;
        }
        ensure!(
            start.elapsed() < Duration::from_secs(15),
            "Serveur indisponible"
        );
        thread::sleep(Duration::from_millis(100));
    };
    let token = csrf(&html)?;
    let response = client
        .post(format!("{base}/projects"))
        .form(&[("csrf", &token), ("name", &"Essai réel".to_string())])
        .send()?;
    assert_eq!(response.status(), 303);
    let project = response.headers()["location"].to_str()?.to_string();
    let input = include_str!("../../../tests/fixtures/tiny.jsonl");
    let upload = |input: String| -> Result<()> {
        let form = multipart::Form::new()
            .text("csrf", token.clone())
            .part("file", multipart::Part::text(input).file_name("data.jsonl"));
        ensure!(
            client
                .post(format!("{base}{project}/datasets"))
                .multipart(form)
                .send()?
                .status()
                == 303,
            "Import échoué"
        );
        Ok(())
    };
    upload("{bad".into())?;
    let html = client.get(format!("{base}{project}")).send()?.text()?;
    assert!(html.contains("Ligne 1") && html.contains("À corriger"));
    upload(input.into())?;
    let html = client.get(format!("{base}{project}")).send()?.text()?;
    let dataset = html
        .split("<select id=\"dataset\" name=\"dataset\" required><option value=\"")
        .nth(1)
        .context("Dataset valide absent")?
        .split('"')
        .next()
        .unwrap();
    let enqueue = |epochs: &str, tokens: &str| -> Result<String> {
        let response = client
            .post(format!("{base}{project}/runs"))
            .form(&[
                ("csrf", token.as_str()),
                ("dataset", dataset),
                ("model", "tiny-qwen2"),
                ("epochs", epochs),
                ("rank", "4"),
                ("learning_rate", "0.001"),
                ("max_tokens", tokens),
                ("seed", "42"),
            ])
            .send()?;
        ensure!(response.status() == 303, "Lancement : {}", response.text()?);
        Ok(response.headers()["location"].to_str()?.to_string())
    };
    let run = enqueue("3", "128")?;
    let id = run.rsplit('/').next().unwrap();
    let r = wait(
        &client,
        &format!("{base}/api/runs/{id}"),
        &["succeeded", "failed"],
    )?;
    assert_eq!(r["state"], "succeeded", "{r}");
    assert!(r["step"].as_u64().unwrap() > 0);
    let response = client
        .post(format!("{base}{run}/compare"))
        .form(&[("csrf", token.as_str()), ("prompt", "the harpy eagle")])
        .send()?;
    let status = response.status();
    let html = response.text()?;
    assert_eq!(status, 200, "{html}");
    assert!(html.contains("Avec l’adaptateur"));
    let response = client
        .get(format!("{base}{run}/export"))
        .send()?
        .error_for_status()?;
    let bytes = response.bytes()?;
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes))?;
    assert_eq!(zip.len(), 6);
    let extracted = temp.path().join("extracted");
    zip.extract(&extracted)?;
    trame_training::verify_base(&temp.path().join("models/tiny-qwen2"), &extracted)?;
    let compared =
        trame_inference::compare(&temp.path().join("models/tiny-qwen2"), &extracted, "hello")?;
    assert_eq!(compared.seed, 42);
    // A real running process must stop, rather than only updating a queued row.
    let cancelled = enqueue("50", "128")?;
    let cancel_id = cancelled.rsplit('/').next().unwrap();
    wait(
        &client,
        &format!("{base}/api/runs/{cancel_id}"),
        &["running"],
    )?;
    assert_eq!(
        client
            .post(format!("{base}{cancelled}/cancel"))
            .form(&[("csrf", token.as_str())])
            .send()?
            .status(),
        303
    );
    wait(
        &client,
        &format!("{base}/api/runs/{cancel_id}"),
        &["cancelled"],
    )?;
    // Malformed model files must produce a recorded terminal failure.
    std::fs::write(
        temp.path().join("models/tiny-qwen2/tokenizer_config.json"),
        "{}",
    )?;
    let failed = enqueue("1", "128")?;
    let failed_id = failed.rsplit('/').next().unwrap();
    let r = wait(
        &client,
        &format!("{base}/api/runs/{failed_id}"),
        &["failed"],
    )?;
    assert!(r["error"].as_str().is_some_and(|e| !e.is_empty()));
    Ok(())
}
