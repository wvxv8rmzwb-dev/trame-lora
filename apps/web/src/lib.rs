use maud::{DOCTYPE, Markup, html};
use trame_core::{
    data::Dataset,
    store::{Project, Run},
};

fn shell(title: &str, body: Markup, refresh: bool) -> String {
    html! { (DOCTYPE) html lang="fr" { head {
        meta charset="utf-8"; meta name="viewport" content="width=device-width, initial-scale=1";
        title { (title) " · Trame" }
        @if refresh { meta http-equiv="refresh" content="3"; }
        style { (maud::PreEscaped(include_str!("style.css"))) }
    } body {
        header { a.brand href="/" { "trame" span { "ATELIER LoRA" } } span.local { "LOCAL · RUST · CPU" } }
        main { (body) }
        footer { "Trame / 0.1" span { "Les données et les poids restent sur cette machine." } }
    } } }.into_string()
}
fn token(csrf: &str) -> Markup {
    html! { input type="hidden" name="csrf" value=(csrf); }
}
fn status(state: &str) -> &str {
    match state {
        "queued" => "En attente",
        "running" => "En cours",
        "succeeded" => "Terminé",
        "failed" => "Échec",
        "cancelled" => "Arrêté",
        "interrupted" => "Interrompu",
        _ => state,
    }
}
pub fn home(projects: &[Project], csrf: &str) -> String {
    shell(
        "Projets",
        html! {
            p.eyebrow { "01 / VOTRE ESPACE DE TRAVAIL" }
            h1 { "Une autre façon" br; "d’affiner un modèle." }
            p.lead { "Des exemples, un adaptateur, une expérience reproductible. Votre atelier de fine-tuning, depuis le navigateur." }
            section.grid { div.panel {
                h2 { "Créer un projet" } p.muted { "Regroupez vos données et vos entraînements." }
                form method="post" action="/projects" { (token(csrf)) label for="name" { "Nom du projet" } input id="name" name="name" required maxlength="120" placeholder="Assistant de support"; button { "Créer le projet →" } }
            } div.panel { h2 { "Vos projets" }
                @if projects.is_empty() { p.muted { "Votre premier atelier commence ici." } }
                @for p in projects { a.row href=(format!("/projects/{}",p.id)) { (p.name) span { "Ouvrir →" } } }
            } }
            aside { strong { "Commencez petit." } " Le modèle témoin vérifie le parcours technique. Qwen2.5 nécessite une installation locale des poids. L’entraînement s’exécute sur CPU." }
        },
        false,
    )
}
pub fn project(
    p: &Project,
    datasets: &[(String, Dataset)],
    runs: &[Run],
    models: &[(String, String, bool)],
    csrf: &str,
) -> String {
    shell(
        &p.name,
        html! {
            a.back href="/" { "← Projets" } p.eyebrow { "02 / DONNÉES & CONFIGURATION" } h1 { (&p.name) }
            section.grid { div.panel { h2 { "1. Importer les exemples" }
                p.muted { "JSONL · UTF-8 · 10 Mo maximum. Au moins trois groupes distincts." }
                form method="post" enctype="multipart/form-data" action=(format!("/projects/{}/datasets",p.id)) {
                    (token(csrf)) label for="file" { "Fichier d’exemples" } input id="file" name="file" type="file" accept=".jsonl,application/json" required; button { "Importer et vérifier →" }
                }
                details { summary { "Voir le format attendu" } pre { r#"{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hello world"}],"group":"salutation"}"# }
                    p { "Une conversation par ligne. Rôles system (facultatif), user et assistant alternés. La dernière réponse doit venir de l’assistant. Les groupes et questions identiques restent dans le même ensemble." }
                    a href="/example.jsonl" download="exemples.jsonl" { "Télécharger un exemple technique" }
                }
                @for (id,d) in datasets { article.dataset {
                    div.row { strong { @if d.ready() { "Données valides" } @else { "À corriger" } } code { (&id[..8]) } }
                    p { (d.train.len()) " entraînement · " (d.validation.len()) " validation · " (d.test.len()) " test" }
                    p.muted { "Découpage par groupes, graine 42. Empreinte SHA-256 : " code { (&d.sha256[..12]) } }
                    @if !d.errors.is_empty() { details open { summary { (d.errors.len()) " erreur(s)" } ul.errors { @for e in d.errors.iter().take(100) { li { "Ligne " (e.line) " : " (&e.message) } } } } }
                } }
            } div.panel { h2 { "2. Préparer l’entraînement" }
                form method="post" action=(format!("/projects/{}/runs",p.id)) { (token(csrf))
                    label for="model" { "Modèle de base" } select id="model" name="model" required {
                        @for (id,label,installed) in models { option value=(id) disabled[!*installed] { (label) @if !installed { " — non installé" } } }
                    }
                    p.muted { "Le témoin est un petit transformer aléatoire : il ne possède aucune connaissance utile. Qwen2.5 reste expérimental." }
                    label for="dataset" { "Jeu de données validé" } select id="dataset" name="dataset" required {
                        @for (id,d) in datasets.iter().filter(|(_,d)|d.ready()) { option value=(id) { (&id[..8]) " · " (d.total) " lignes" } }
                    }
                    div.fields { div { label for="epochs" { "Époques" } input id="epochs" name="epochs" type="number" min="1" max="50" value="3" required; }
                        div { label for="rank" { "Rang LoRA" } select id="rank" name="rank" { @for n in [2,4,8,16] { option value=(n) selected[n==4] { (n) } } } }
                        div { label for="learning_rate" { "Taux d’apprentissage" } input id="learning_rate" name="learning_rate" type="number" step="0.000001" min="0.000001" max="0.01" value="0.001" required; }
                        div { label for="max_tokens" { "Contexte (tokens)" } input id="max_tokens" name="max_tokens" type="number" min="32" max="2048" value="128" required; }
                        div { label for="seed" { "Graine" } input id="seed" name="seed" type="number" min="0" value="42" required; }
                    }
                    button disabled[!datasets.iter().any(|(_,d)|d.ready())] { "Lancer l’entraînement →" }
                }
                aside { "Une seule tâche à la fois. Les exemples trop longs produisent une erreur explicite. Aucun texte n’est tronqué silencieusement." }
            } }
            section.panel { h2 { "3. Historique" }
                @if runs.is_empty() { p.muted { "Les entraînements de ce projet apparaîtront ici." } }
                @for r in runs { a.row href=(format!("/runs/{}",r.id)) { span { code { (&r.id[..8]) } " / " (&r.config.model) } span.badge { (status(&r.state)) } } }
            }
        },
        false,
    )
}
pub fn run(
    r: &Run,
    evaluation: Option<&serde_json::Value>,
    comparison: Option<&serde_json::Value>,
    csrf: &str,
) -> String {
    let active = ["queued", "running"].contains(&r.state.as_str());
    shell(
        "Entraînement",
        html! {
            a.back href=(format!("/projects/{}",r.project_id)) { "← Projet" }
            p.eyebrow { "03 / ENTRAÎNEMENT" } h1 { (status(&r.state)) span.dot {} }
            p.lead { (&r.config.model) " / Adaptateur " code { (&r.id[..8]) } }
            section.panel { div.row { h2 { "Progression" } span.badge { (r.step) " / " (r.total) " étapes" } }
                progress max=(r.total.max(1)) value=(r.step) {} div.fields {
                    div.metric { span { "LOSS COURANTE" } strong { (r.loss.map(|v|format!("{v:.4}")).unwrap_or("—".into())) } }
                    div.metric { span { "ÉPOQUES" } strong { (r.config.epochs) } }
                    div.metric { span { "RANG" } strong { (r.config.rank) } }
                    div.metric { span { "GRAINE" } strong { (r.config.seed) } }
                }
                @if active { p.muted { "Actualisation automatique toutes les 3 secondes. Vous pouvez quitter cette page." }
                    form method="post" action=(format!("/runs/{}/cancel",r.id)) { (token(csrf)) button.secondary { @if r.cancel { "Arrêt demandé" } @else { "Arrêter la tâche" } } }
                }
                @if let Some(e)=&r.error { pre.error { (e) } }
            }
            @if let Some(report)=evaluation { section.panel { h2 { "Validation sur les exemples réservés" }
                p.muted { "Log-vraisemblance moyenne par conversation. Une valeur plus élevée indique une meilleure adéquation aux réponses attendues. Ce diagnostic ne mesure pas la qualité générale." }
                pre { (serde_json::to_string_pretty(report).unwrap_or_default()) }
            } }
            @if r.state=="succeeded" { section.panel { h2 { "Comparer les réponses" }
                p.muted { "Même question, génération déterministe, 64 nouveaux tokens maximum." }
                form method="post" action=(format!("/runs/{}/compare",r.id)) { (token(csrf)) label for="prompt" { "Votre question" } textarea id="prompt" name="prompt" required maxlength="8192" rows="3" placeholder="the harpy eagle" {} button { "Comparer avant / après →" } }
                @if let Some(c)=comparison { div.grid.comparison { div { h3 { "Modèle de base" } pre { (c["before"].as_str().unwrap_or("")) } } div { h3 { "Avec l’adaptateur" } pre { (c["after"].as_str().unwrap_or("")) } } } }
            } section.panel { h2 { "Exporter l’adaptateur" } p.muted { "Safetensors, configuration PEFT, empreintes de la base et rapport de validation. Les données sources et les poids de base sont exclus de l’archive." }
                a.button href=(format!("/runs/{}/export",r.id)) { "Télécharger le ZIP ↓" }
            } }
        },
        active,
    )
}
pub fn error(message: &str) -> String {
    shell(
        "Erreur",
        html! { p.eyebrow { "ACTION IMPOSSIBLE" } h1 { "Un point à corriger." } pre.error { (message) } a.button href="/" { "Revenir aux projets" } },
        false,
    )
}
