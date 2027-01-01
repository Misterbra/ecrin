# Écrin en français

[Accueil](../README.md) · [Feuille de route](../ROADMAP.md) · [Tâches ouvertes](https://github.com/Misterbra/ecrin/issues) · [Mesures](benchmarks.md) · [Contribuer](../CONTRIBUTING.md)

Écrin permet de choisir un modèle local et de lui poser une question. Son moteur C exécute deux petites IA sur le processeur du PC. Une autre partie du code sert à tester le partage du calcul entre processeurs. À terme, nous voulons faire fonctionner de grands modèles hors ligne dans un appareil de la taille d’un disque dur portable. L’image de présentation montre une maquette numérique.

## Où en est le projet ?

| Étape | Ce qu’on sait déjà | Prochain résultat utile |
|---|---|---|
| Choix du modèle | Sur PC, Transformers et PyTorch ont exécuté SmolLM2, Qwen2.5 puis SmolLM2. Essai réussi en direct et via le serveur de Transformers. | Refaire l’aller-retour entre deux modèles avec différents moteurs locaux. |
| Moteur C | Quatre questions par IA. Les huit suites de jetons correspondent exactement à celles de Transformers. | [Refaire les essais](models.md#verify-with-a-second-implementation) sur un ordinateur ARM64. |
| Partage du calcul | Sur PC, un ou deux programmes donnent les mêmes scores pour les huit essais sur SmolLM2 et Qwen2.5. | Mesurer les échanges et le temps de calcul sur un accélérateur physique. |
| Appareil portable | Le visuel montre le concept. | Faire fonctionner hors ligne un modèle entraîné d’au moins 70 milliards de paramètres, puis un deuxième modèle compatible. |

Pour aider avec un simple PC, lancez `python -m unittest discover -s runtime -v` à la racine du dépôt. Python 3.11 ou plus récent suffit. Le test utilise un serveur simulé. Avec deux modèles disponibles sur un serveur local, utilisez la [vérification du changement de modèle](models.md#check-model-switching). Une [première contribution](../ROADMAP.md#pick-a-first-task) peut se limiter à un résultat reproductible en français.

## Essayer le moteur C sur le PC

Avec [les fichiers locaux, les outils de compilation, NumPy et Tokenizers](models.md#run-the-c-decoder-with-real-weights), on peut passer de SmolLM2 à Qwen2.5 et revenir à SmolLM2. Remplacez les deux chemins par vos dossiers.

```sh
python engine/oss/build.py --native
python -m runtime --native petit ../smol --native autre ../qwen --check-switch petit autre
```

Le C calcule la réponse. Python ouvre les fichiers et pilote la boucle. Tokenizers convertit le texte en jetons et inversement. Le mode `--cpu` conserve Transformers comme référence pour la comparaison.

### Tester le partage sur le PC

```sh
python tools/compare_split.py ../qwen --first 0 --layers 12
```

Sur les quatre questions posées à Qwen2.5, confier 12 couches entières au deuxième programme ramène les échanges de 756 à 63 allers-retours. Les réponses restent identiques. Le deuxième programme prend en charge 69,3 Mo de poids et de mémoire de calcul de plus. Le premier en prend autant de moins. Ces [mesures](hardware.md#compare-two-cpu-processes) portent sur les échanges. Il reste à mesurer la vitesse sur un accélérateur.

Pour réduire encore les échanges, ajoutez `--prompt-batch 8` ou `--prompt-batch 16`. La valeur par défaut reste 4. Sur les quatre questions de Qwen, le mode bloc demande respectivement 63, 45 et 36 allers-retours avec des groupes de 4, 8 et 16. Les réponses et les scores restent identiques. Les données utiles gardent le même volume. Les groupes de 16 demandent 638 976 octets de mémoire de travail en plus dans chaque programme.

Pour [mesurer le délai avant le premier jeton](hardware.md#prompt-batch-size) sur votre processeur, lancez `python tools/compare_split.py ../qwen --sweep`. La commande teste les six ordres possibles et conserve les 24 mesures par taille après échauffement. Elle ne modifie aucun fichier du modèle.

## Utiliser un moteur existant

Si un serveur de discussion compatible fonctionne déjà sur votre ordinateur, indiquez son port et choisissez le nom exact d’un modèle proposé par la première commande.

```sh
python -m runtime --port 8000
echo "Bonjour" | python -m runtime --port 8000 --ask mon-modele
```

Avec [Transformers Serve 5.5.0](models.md#use-transformers-serve), ajoutez `--transformers-server` aux deux commandes. Reprenez le nom complet affiché par la première commande, y compris `@main` pour la version par défaut. Le moteur de référence en C a ses propres tests.

Pour changer de modèle, remplacez son nom. Pour changer de moteur, indiquez le port du nouveau service compatible. Vérifiez que le moteur choisi travaille hors ligne avant d’envoyer des données privées. On peut aussi [ouvrir un petit modèle local](models.md) avec Transformers et PyTorch.

La taille seule ne garantit aucune compatibilité. Chaque moteur doit comprendre le format et les calculs du modèle choisi. GPT-OSS-120B est un cas d’étude pour le partage du calcul.

## Tester le code en C sans télécharger de modèle

Il faut Python 64 bits, NumPy, Clang et, sous Windows x64, LLD. Les [versions Python de référence](../requirements.txt) correspondent au banc d’essai. Depuis la racine du dépôt, lancer

```sh
python tools/check.py
python engine/oss/layer/bench_layer.py --repeats 5
```

La première commande compile le moteur et vérifie les calculs. La seconde teste une couche aux dimensions de GPT-OSS-120B avec des poids artificiels. Le routeur choisit quatre experts parmi 128 pour chacune des deux entrées. On compare les 5 760 nombres obtenus avec une référence calculée séparément.

Un succès concerne cette couche. La vitesse de génération du modèle complet reste à mesurer.

## Participer

- Sur un PC x86-64 compatible, comparer les deux versions du calcul avec `python engine/oss/layer/compare.py --variant avx2`.
- Sur une machine ARM64 sous Linux avec NEON, essayer `python engine/oss/layer/compare.py --variant neon`.
- Avec un accélérateur, utiliser les deux exemples du [protocole de validation](../engine/oss/craft/PROTOCOL.md).
- Sans matériel spécialisé, améliorer le [placement des experts en mémoire](../engine/oss/layer/residency.py) et partager les mesures.

Le code est sous [licence Apache 2.0](../LICENSE). Les contributions et les retours sont bienvenus en français et en anglais.
