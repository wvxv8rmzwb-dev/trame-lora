# Modèles locaux

## Témoin technique

`cargo run --bin trame -- init-tiny` crée `var/models/tiny-qwen2/` sans téléchargement. Deux couches Qwen2, poids aléatoires déterministes, contexte 128 tokens et vocabulaire anglais très limité. Utiliser `tests/fixtures/tiny.jsonl`. Ce modèle sert à vérifier l’entraînement et le rechargement, pas à produire un assistant utile.

## Qwen2.5 0.5B Instruct — expérimental

Installer les fichiers non quantifiés du dépôt [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) dans `var/models/qwen2.5-0.5b/`. Conserver une même révision pour tous les fichiers :

- `config.json`
- `model.safetensors` (ou tous les shards avec leur index)
- `tokenizer.json`
- `tokenizer_config.json`
- `generation_config.json`, si présent

Respecter la licence et les conditions du modèle. Trame ne télécharge aucun poids automatiquement. Le modèle apparaît dans le sélecteur une fois ses fichiers présents. Le moteur valide réellement leur chargement lors de la tâche ; la présence des fichiers ne garantit pas leur compatibilité.

Point de départ : rang 4, taux 0.0002, contexte 256, une époque. L’exécution CPU FP32 peut demander plusieurs Go de RAM et être lente. Aucun entraînement de cette recette complète n’est revendiqué par le test du modèle témoin.

## Recharger un export

Extraire le ZIP dans un dossier, garder le modèle de base d’origine et envoyer une question sur stdin :

```sh
echo 'hello' | cargo run --bin trame -- compare-adapter var/models/tiny-qwen2 chemin/adaptateur
```

La commande vérifie les empreintes, charge l’adaptateur puis affiche les réponses avant/après en JSON. Pour le témoin technique, utiliser son vocabulaire anglais limité.
