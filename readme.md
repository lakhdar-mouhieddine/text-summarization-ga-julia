# metaATAL — résumé automatique extractif par algorithme génétique

Exercice thématique ATAL (Métaheuristiques, M1 Informatique, Nantes Université) — Lakhdar Bouguerra

## Structure

```
metaATAL/
├── config.toml          paramètres (texte choisi avec input_file)
├── data/                input.txt + les 4 textes MLSUM
├── output/              résumés et courbes horodatés + output/experiences/ (études)
├── src/
│   ├── main.jl          pipeline complet : prétraitement, fitness, croisements, mutation, GA, sorties
│   ├── experiences.jl   études des paramètres (10 runs par configuration) + optimum exact par énumération
│   └── figures_rapport.py  figures/tableaux du rapport (Python, mise en forme seulement)
└── rapport/rapport_ATAL.pdf
```

## Prérequis

Julia avec TextAnalysis, Languages, Plots (TOML, Random, LinearAlgebra, Statistics, Dates sont dans la bibliothèque standard) :

```julia
using Pkg; Pkg.add(["TextAnalysis", "Languages", "Plots"])
```

## Utilisation

Depuis le dossier `src/` :

```julia
include("main.jl")          # résume le texte de config.toml -> output/resume_<date>.txt et convergence_<date>.png
```

Pour changer de texte, modifier `input_file` dans `config.toml` (ex. `"data/texte3_HuggingFace.txt"`).

Études du rapport (depuis `src/`, dans une nouvelle session) :

```julia
include("experiences.jl")
lancer_experiences()                  # tableau 1 de l'énoncé, 4 textes x 10 runs -> output/experiences/resultats.csv
experiences_complementaires()         # generations sans arrêt anticipé + configuration retenue
optimum_exhaustif("texte1_HuggingFace.txt")   # optimum exact par énumération (2^15)
```
