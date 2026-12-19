use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Form, Multipart, Path, Request, State},
    http::{HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Redirect, Response},
    routing::{get, post},
};
use serde::Deserialize;
use std::{
    io::{Read, Write},
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use trame_core::{TrainConfig, store::Store};

#[derive(Clone)]
struct App {
    store: Store,
    csrf: Arc<String>,
    host: Arc<String>,
}
struct Error(anyhow::Error);
impl<E: Into<anyhow::Error>> From<E> for Error {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Html(trame_web::error(&format!("{:#}", self.0))),
        )
            .into_response()
    }
}
type WebResult<T> = std::result::Result<T, Error>;
macro_rules! web_ensure { ($condition:expr,$($arg:tt)*) => { if !$condition {return Err(Error(anyhow::anyhow!($($arg)*)));} }; }
impl App {
    fn csrf(&self, value: &str) -> Result<()> {
        ensure!(
            value == self.csrf.as_str(),
            "Formulaire expiré : recharger la page"
        );
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let root = PathBuf::from(std::env::var("TRAME_VAR").unwrap_or("var".into()));
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str).unwrap_or("serve") {
        "init-tiny" => {
            println!("{}", trame_training::prepare_tiny(&root)?.display());
            Ok(())
        }
        "worker" => trame_worker::serve(&root),
        "train" => trame_worker::train_job(&root, args.get(1).context("Identifiant requis")?),
        "compare" => {
            let mut prompt = String::new();
            std::io::stdin().take(8193).read_to_string(&mut prompt)?;
            println!(
                "{}",
                trame_worker::compare_job(
                    &root,
                    args.get(1).context("Identifiant requis")?,
                    &prompt
                )?
            );
            Ok(())
        }
        "compare-adapter" => {
            let mut prompt = String::new();
            std::io::stdin().take(8193).read_to_string(&mut prompt)?;
            let base = PathBuf::from(args.get(1).context("Chemin de base requis")?);
            let adapter = PathBuf::from(args.get(2).context("Chemin d'adaptateur requis")?);
            println!(
                "{}",
                serde_json::to_string_pretty(&trame_inference::compare(&base, &adapter, &prompt)?)?
            );
            Ok(())
        }
        "serve" => serve(root).await,
        _ => anyhow::bail!(
            "Commandes : serve | init-tiny | worker | compare-adapter BASE ADAPTER (question sur stdin)"
        ),
    }
}

fn router(app: App) -> Router {
    Router::new()
        .route("/", get(home))
        .route("/projects", post(create_project))
        .route("/projects/{id}", get(project))
        .route("/projects/{id}/datasets", post(upload))
        .route("/projects/{id}/runs", post(enqueue))
        .route("/runs/{id}", get(run))
        .route("/runs/{id}/cancel", post(cancel))
        .route("/runs/{id}/compare", post(compare))
        .route("/runs/{id}/export", get(export))
        .route("/api/runs/{id}", get(run_json))
        .route(
            "/health",
            get(|| async { Json(serde_json::json!({"status":"ok"})) }),
        )
        .route(
            "/example.jsonl",
            get(|| async {
                (
                    [("content-type", "application/x-ndjson; charset=utf-8")],
                    include_str!("../../../tests/fixtures/tiny.jsonl"),
                )
            }),
        )
        .layer(DefaultBodyLimit::max(10 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(app.clone(), local_only))
        .with_state(app)
}
async fn local_only(State(app): State<App>, request: Request, next: Next) -> Response {
    let host = request
        .headers()
        .get("host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if host != app.host.as_str() && host != app.host.replace("127.0.0.1", "localhost") {
        return (StatusCode::FORBIDDEN, "Hôte local requis").into_response();
    }
    let mut response = next.run(request).await;
    for (name, value) in [
        (
            "content-security-policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        ),
        ("x-content-type-options", "nosniff"),
        ("cache-control", "no-store"),
        ("referrer-policy", "no-referrer"),
    ] {
        response
            .headers_mut()
            .insert(name, HeaderValue::from_static(value));
    }
    response
}
async fn serve(root: PathBuf) -> Result<()> {
    let store = Store::new(root)?;
    let port: u16 = std::env::var("TRAME_PORT")
        .unwrap_or("3000".into())
        .parse()?;
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    let host = listener.local_addr()?.to_string();
    let app = App {
        store,
        csrf: Arc::new(Store::id()),
        host: Arc::new(host.clone()),
    };
    let mut worker = tokio::process::Command::new(std::env::current_exe()?)
        .arg("worker")
        .env("TRAME_VAR", &app.store.root)
        .kill_on_drop(true)
        .spawn()?;
    println!("Trame : http://{host} — Ctrl+C pour arrêter");
    let server = axum::serve(listener, router(app)).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    });
    tokio::select! {
        result=server.into_future()=>{result?;},
        status=worker.wait()=>{anyhow::bail!("Worker terminé : {}",status?);}
    }
    let _ = worker.kill().await;
    Ok(())
}
async fn home(State(app): State<App>) -> WebResult<Html<String>> {
    Ok(Html(trame_web::home(&app.store.projects()?, &app.csrf)))
}
#[derive(Deserialize)]
struct NewProject {
    csrf: String,
    name: String,
}
async fn create_project(State(app): State<App>, Form(f): Form<NewProject>) -> WebResult<Redirect> {
    app.csrf(&f.csrf)?;
    let p = app.store.create_project(&f.name)?;
    Ok(Redirect::to(&format!("/projects/{}", p.id)))
}
async fn project(State(app): State<App>, Path(id): Path<String>) -> WebResult<Html<String>> {
    let p = app.store.project(&id)?;
    let ds = app
        .store
        .datasets(&id)?
        .into_iter()
        .map(|id| Ok((id.clone(), app.store.dataset(&id)?)))
        .collect::<Result<Vec<_>>>()?;
    let models = [
        ("tiny-qwen2", "Témoin Qwen2 · 2 couches · aléatoire"),
        ("qwen2.5-0.5b", "Qwen2.5 · 0.5B Instruct · expérimental"),
    ]
    .into_iter()
    .map(|(id, label)| {
        let base = trame_training::model_dir(&app.store.root, id);
        let installed = ["config.json", "tokenizer.json", "tokenizer_config.json"]
            .iter()
            .all(|n| base.join(n).is_file())
            && (base.join("model.safetensors").is_file()
                || base.join("model.safetensors.index.json").is_file());
        (id.to_string(), label.to_string(), installed)
    })
    .collect::<Vec<_>>();
    Ok(Html(trame_web::project(
        &p,
        &ds,
        &app.store.runs(&id)?,
        &models,
        &app.csrf,
    )))
}
async fn upload(
    State(app): State<App>,
    Path(id): Path<String>,
    mut multipart: Multipart,
) -> WebResult<Redirect> {
    let mut csrf = None;
    let mut data = None;
    while let Some(field) = multipart.next_field().await? {
        match field.name() {
            Some("csrf") => csrf = Some(field.text().await?),
            Some("file") => {
                web_ensure!(data.is_none(), "Un seul fichier autorisé");
                data = Some(field.bytes().await?);
            }
            _ => return Err(Error(anyhow::anyhow!("Champ inattendu"))),
        }
    }
    app.csrf(csrf.as_deref().unwrap_or(""))?;
    let data = data.context("Fichier manquant")?;
    let input = std::str::from_utf8(&data).context("Le fichier doit être encodé en UTF-8")?;
    let store = app.store.clone();
    let project = id.clone();
    let input = input.to_string();
    tokio::task::spawn_blocking(move || store.save_dataset(&project, &input)).await??;
    Ok(Redirect::to(&format!("/projects/{id}")))
}
#[derive(Deserialize)]
struct NewRun {
    csrf: String,
    dataset: String,
    model: String,
    epochs: usize,
    rank: usize,
    learning_rate: f64,
    max_tokens: usize,
    seed: u64,
}
async fn enqueue(
    State(app): State<App>,
    Path(id): Path<String>,
    Form(f): Form<NewRun>,
) -> WebResult<Redirect> {
    app.csrf(&f.csrf)?;
    let cfg = TrainConfig {
        model: f.model,
        epochs: f.epochs,
        rank: f.rank,
        learning_rate: f.learning_rate,
        max_tokens: f.max_tokens,
        seed: f.seed,
    };
    cfg.validate()?;
    let base = trame_training::model_dir(&app.store.root, &cfg.model);
    web_ensure!(
        base.join("config.json").is_file(),
        "Modèle non installé : consulter docs/MODELES.md"
    );
    let run = app.store.enqueue(&id, &f.dataset, &cfg)?;
    Ok(Redirect::to(&format!("/runs/{run}")))
}
fn run_page(app: &App, id: &str, comparison: Option<&serde_json::Value>) -> Result<String> {
    let run = app.store.run(id)?;
    let evaluation = std::fs::read(app.store.run_dir(id)?.join("evaluation.json"))
        .ok()
        .and_then(|v| serde_json::from_slice::<serde_json::Value>(&v).ok());
    Ok(trame_web::run(
        &run,
        evaluation.as_ref(),
        comparison,
        &app.csrf,
    ))
}
async fn run(State(app): State<App>, Path(id): Path<String>) -> WebResult<Html<String>> {
    Ok(Html(run_page(&app, &id, None)?))
}
async fn run_json(
    State(app): State<App>,
    Path(id): Path<String>,
) -> WebResult<Json<trame_core::store::Run>> {
    Ok(Json(app.store.run(&id)?))
}
#[derive(Deserialize)]
struct Csrf {
    csrf: String,
}
async fn cancel(
    State(app): State<App>,
    Path(id): Path<String>,
    Form(f): Form<Csrf>,
) -> WebResult<Redirect> {
    app.csrf(&f.csrf)?;
    app.store.cancel(&id)?;
    Ok(Redirect::to(&format!("/runs/{id}")))
}
#[derive(Deserialize)]
struct Prompt {
    csrf: String,
    prompt: String,
}
async fn compare(
    State(app): State<App>,
    Path(id): Path<String>,
    Form(f): Form<Prompt>,
) -> WebResult<Html<String>> {
    app.csrf(&f.csrf)?;
    web_ensure!(
        f.prompt.len() <= 8192 && !f.prompt.trim().is_empty(),
        "Question vide ou supérieure à 8 Ko"
    );
    web_ensure!(
        app.store.run(&id)?.state == "succeeded",
        "Entraînement non terminé"
    );
    let mut child = tokio::process::Command::new(std::env::current_exe()?)
        .args(["compare", &id])
        .env("TRAME_VAR", &app.store.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    use tokio::io::AsyncWriteExt;
    child
        .stdin
        .take()
        .context("Entrée indisponible")?
        .write_all(f.prompt.as_bytes())
        .await?;
    let output = tokio::time::timeout(Duration::from_secs(180), child.wait_with_output())
        .await
        .context("Comparaison trop longue (180 secondes)")??;
    web_ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let comparison: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    Ok(Html(run_page(&app, &id, Some(&comparison))?))
}
async fn export(State(app): State<App>, Path(id): Path<String>) -> WebResult<Response> {
    web_ensure!(
        app.store.run(&id)?.state == "succeeded",
        "Entraînement non terminé"
    );
    let store = app.store.clone();
    let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let dir = store.run_dir(&id)?;
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for name in [
            "adapter_config.json",
            "adapter_model.safetensors",
            "base-manifest.json",
            "trame-config.json",
        ] {
            zip.start_file(name, options)?;
            zip.write_all(&std::fs::read(dir.join("adapter").join(name))?)?;
        }
        for name in ["evaluation.json", "dataset-manifest.json"] {
            zip.start_file(name, options)?;
            zip.write_all(&std::fs::read(dir.join(name))?)?;
        }
        Ok(zip.finish()?.into_inner())
    })
    .await??;
    Ok((
        [
            ("content-type", "application/zip"),
            (
                "content-disposition",
                "attachment; filename=trame-adapter.zip",
            ),
        ],
        bytes,
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;
    #[tokio::test]
    async fn blocks_foreign_hosts_and_forged_forms() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let app = App {
            store: Store::new(dir.path())?,
            csrf: Arc::new("secret".into()),
            host: Arc::new("127.0.0.1:3000".into()),
        };
        let router = router(app.clone());
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/")
                    .header("host", "evil.example")
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(r.status(), StatusCode::FORBIDDEN);
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/projects")
                    .method("POST")
                    .header("host", "127.0.0.1:3000")
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(Body::from("csrf=wrong&name=test"))?,
            )
            .await?;
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(app.store.projects()?.is_empty());
        let r = router
            .oneshot(
                Request::builder()
                    .uri("/projects")
                    .method("POST")
                    .header("host", "127.0.0.1:3000")
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(Body::from("csrf=secret&name=test"))?,
            )
            .await?;
        assert_eq!(r.status(), StatusCode::SEE_OTHER);
        assert_eq!(app.store.projects()?.len(), 1);
        Ok(())
    }
}
