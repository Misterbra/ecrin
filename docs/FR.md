# Écrin en français

[Accueil](../README.md) · [Mesures](benchmarks.md) · [Contribuer](../CONTRIBUTING.md)

Écrin est un moteur de calcul en C. Notre objectif est de faire tourner un grand modèle localement dans un appareil de la taille d’un disque dur portable. L’image de présentation montre une maquette numérique.

## Premier essai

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
