# Trame

Un petit atelier de fine-tuning LoRA depuis le navigateur, entièrement en Rust.

Choisir une base locale, importer du JSONL, corriger les erreurs, entraîner un adaptateur dans un processus séparé, comparer les réponses et exporter un ZIP rechargeable.

## Démarrer

Installer Rust stable avec les outils de compilation de la plateforme (C/C++ requis pour SQLite).

```sh
cargo build --release --bin trame
cargo run --release --bin trame -- init-tiny
cargo run --release --bin trame -- serve
```

Ouvrir http://127.0.0.1:3000. Importer `tests/fixtures/tiny.jsonl` pour tester le parcours. `TRAME_VAR` change le dossier de données ; `TRAME_PORT` change le port. Le serveur démarre son worker automatiquement. Ctrl+C arrête le serveur.

Le modèle témoin est un vrai petit transformer Qwen2 à poids aléatoires et au vocabulaire anglais limité. Il valide le fonctionnement technique ; il ne possède aucune connaissance utile. La recette Qwen2.5 0.5B Instruct nécessite des poids locaux et reste expérimentale. Entraînement CPU FP32 uniquement, sans Python ni Node.

## Données

Une conversation par ligne, UTF-8, fichier de 10 Mo maximum :

```json
{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hello world"}],"group":"salutation"}
```

Les erreurs sont indiquées par ligne. Les doublons sont refusés. Les groupes explicites et les questions identiques restent ensemble. Découpage reproductible avec graine 42, environ 80/10/10 par groupes, au moins un groupe réservé pour chaque partition. Trois groupes indépendants minimum. Les données invalides bloquent le lancement. La partition test reste réservée ; le rapport automatique utilise la validation.

## Code

- `apps/web` : interface HTML/CSS rendue en Rust avec Maud.
- `services/api` : serveur Axum, formulaires, suivi et export.
- `services/worker` : supervision, arrêt et historique des tâches.
- `packages/core` : validation JSONL et SQLite.
- `ml/training`, `ml/inference`, `ml/evaluation` : Harpia, Candle, LoRA et comparaison.
- `recipes` : configurations de départ.
- `var` : données, modèles, résultats et journaux, exclus de Git.

[Architecture et limites](docs/ARCHITECTURE.md) · [Installer une base et recharger un export](docs/MODELES.md)

## Vérifier

```sh
cargo fmt --all -- --check
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

Le modèle GitHub Actions est fourni dans `ci/rust.yml`. Pour activer la CI, le placer dans `.github/workflows/ci.yml` avec un accès GitHub autorisant les workflows. La CI n’est pas activée par défaut.

Le test `real_lora` entraîne réellement le transformer témoin, vérifie la baisse de loss, l'immutabilité des poids de base et le rechargement du Safetensors LoRA. Le format PEFT est rechargé par le moteur Rust ; son interopérabilité Python n'est pas encore vérifiée.

Atelier local mono-utilisateur, écoute sur 127.0.0.1 uniquement. Licence MIT pour le code ; les modèles conservent leurs propres licences.
