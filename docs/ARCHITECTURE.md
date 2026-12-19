# Architecture de Trame

Un espace Cargo, entièrement Rust. `apps/web` rend du HTML avec Maud ; `services/api` expose les formulaires et l’état des tâches avec Axum. Aucun environnement Python ou Node n’est nécessaire.

`packages/core` valide les données et gère SQLite (WAL). Les fichiers sont dans `TRAME_VAR` (`var/` par défaut), exclus de Git. Les imports restent immuables : source, empreinte SHA-256 et trois partitions.

Le serveur démarre un worker distinct. Un verrou fichier empêche deux workers. Une transaction SQLite réserve une seule tâche. Le worker lance chaque entraînement dans un sous-processus ; il surveille son état et son heartbeat. Une demande d’arrêt tue ce processus, attend sa terminaison et marque la tâche arrêtée. Un redémarrage classe les tâches abandonnées comme interrompues, sans reprise implicite. Limite : une heure par tâche.

États : `queued → running → succeeded | failed | cancelled | interrupted`. Une tâche en attente peut aussi être arrêtée. L’historique conserve les erreurs et la dernière loss. Les métriques et journaux complets restent dans le dossier de la tâche.

Le moteur Harpia/Candle effectue un SFT LoRA sur CPU, en FP32. Les poids de base sont gelés ; seuls les adaptateurs sont sauvegardés. La validation automatique utilise exclusivement la partition validation. La partition test reste réservée. Les modèles et fichiers proviennent de chemins locaux, sans exécuter de code distant.

Les comparaisons utilisent un autre processus, un délai de 180 secondes et un verrou partagé avec le worker afin d’éviter deux chargements simultanés. La génération est gloutonne, à paramètres identiques avant/après. Une comparaison termine avant le prochain entraînement.

L’export contient les poids LoRA Safetensors, leur configuration PEFT, les empreintes des fichiers de base, les paramètres d’entraînement et les rapports. Il ne contient ni données sources ni modèle de base. Le rechargement exige les mêmes fichiers de base.

Le serveur écoute uniquement sur 127.0.0.1. Vérification Host contre le DNS rebinding, jeton CSRF sur les formulaires, échappement HTML et CSP. Cette version est un atelier local mono-utilisateur, pas un service Internet avec authentification et quotas.

Limites : pas de GPU/QLoRA, pas de reprise de checkpoint, pas d’évaluation humaine intégrée. Le test automatisé porte sur un petit transformer Qwen2 aléatoire. La recette Qwen2.5 0.5B est expérimentale. Le format PEFT est rechargé par le moteur Rust ; l’interopérabilité avec la bibliothèque Python PEFT n’est pas encore vérifiée.
