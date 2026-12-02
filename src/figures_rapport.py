#!/usr/bin/env python3
# figures et tableaux du rapport a partir de output/experiences/
# lancer depuis metaATAL : python3 src/figures_rapport.py
import os, glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.path.join(ROOT, "output", "experiences")
FIG = os.path.join(ROOT, "rapport", "figures")
TAB = os.path.join(ROOT, "rapport", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

d = pd.read_csv(os.path.join(EXP, "resultats.csv"), sep=";")
d["t"] = d.texte.str[5].astype(int)
d["valeur"] = d.valeur.astype(str)
TXT = [1, 2, 3, 4]

def fmt(v):
    return {"true": "true", "false": "false", "1.0e-6": "$10^{-6}$", "0.0001": "$10^{-4}$",
            "1.0e-8": "$10^{-8}$"}.get(v, v)

# ---- tableaux des parametres GA : fitness moyenne (ecart-type) + generations + temps
def table_ga(param, valeurs, nom):
    lines = []
    for v in valeurs:
        x = d[(d.parametre == param) & (d.valeur == v)]
        cells = [fmt(v)]
        for t in TXT:
            y = x[x.t == t]
            cells.append(f"{y.fitness.mean():.4f} ({y.fitness.std():.4f})")
        cells.append(f"{x.generations.mean():.0f}")
        cells.append(f"{1000 * x.temps.mean():.0f}")
        lines.append(" & ".join(cells) + " \\\\")
    open(os.path.join(TAB, nom), "w").write("\n".join(lines) + "\n\\bottomrule\n")

table_ga("pop_size", ["20", "50", "100", "200"], "pop.tex")
table_ga("mutation_rate", ["0.01", "0.05", "0.1", "0.3"], "mut.tex")
table_ga("elite_ratio", ["0.25", "0.5", "0.75"], "elite.tex")
table_ga("crossover", ["uniform", "onepoint"], "cross.tex")
table_ga("enabled", ["true", "false"], "enabled.tex")
table_ga("patience", ["5", "15", "30"], "patience.tex")
table_ga("min_delta", ["0.0001", "1.0e-6", "1.0e-8"], "mindelta.tex")
table_ga("generations", ["50", "100", "200"], "gen.tex")

# ---- tableaux des parametres de la fitness : composantes (k/n, sim, red)
def table_fit(param, valeurs, nom):
    lines = []
    for v in valeurs:
        x = d[(d.parametre == param) & (d.valeur == v)]
        cells = [fmt(v)]
        for t in TXT:
            y = x[x.t == t]
            cells.append(f"{y.k.mean():.1f}/{y.n.iloc[0]} & {y.sim.mean():.3f} & {y.red.mean():.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    open(os.path.join(TAB, nom), "w").write("\n".join(lines) + "\n\\bottomrule\n")

table_fit("alpha", ["0.5", "1.0", "2.0"], "alpha.tex")
table_fit("beta", ["0.0", "0.5", "1.0"], "beta.tex")
table_fit("gamma", ["0.2", "0.3", "0.4"], "gamma.tex")
table_fit("use_stopwords", ["true", "false"], "stopwords.tex")

# ---- experiences complementaires
c = pd.read_csv(os.path.join(EXP, "complementaires.csv"), sep=";")
c["t"] = c.texte.str[5].astype(int)
lines = []
for exp, val, lab in [("generations_sans_arret", "50", "50 (sans arrêt)"), ("generations_sans_arret", "100", "100 (sans arrêt)"),
                      ("generations_sans_arret", "200", "200 (sans arrêt)"), ("defaut", "-", "défaut (arrêt, patience 15)"),
                      ("retenue", "-", "retenue ($\\mu$=200, patience 30)")]:
    x = c[(c.experience == exp) & (c.valeur.astype(str) == val)]
    cells = [lab]
    for t in TXT:
        y = x[x.t == t]
        cells.append(f"{y.fitness.mean():.4f} ({y.fitness.std():.4f})")
    cells.append(f"{x.generations.mean():.0f}")
    cells.append(f"{1000 * x.temps.mean():.0f}")
    lines.append(" & ".join(cells) + " \\\\")
open(os.path.join(TAB, "compl.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---- courbes de convergence moyennes (historiques completes avec la derniere valeur)
def courbe(texte, param, valeurs, ax, titre):
    for v in valeurs:
        f = os.path.join(EXP, "historiques", f"{texte}_HuggingFace__{param}={v}.csv")
        H = [list(map(float, l.split(";"))) for l in open(f) if l.strip()]
        L = max(len(h) for h in H)
        H = [h + [h[-1]] * (L - len(h)) for h in H]
        moy = [sum(h[i] for h in H) / len(H) for i in range(L)]
        ax.plot(range(1, L + 1), moy, lw=1.3, label=f"{v}")
    ax.set_title(titre, fontsize=9); ax.set_xlabel("génération"); ax.set_ylabel("meilleure fitness (moy. 10 runs)")
    ax.legend(fontsize=7)

for texte in ["texte3", "texte4"]:
    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    courbe(texte, "pop_size", ["20", "50", "100", "200"], axs[0][0], "taille de population $\\mu$")
    courbe(texte, "mutation_rate", ["0.01", "0.05", "0.1", "0.3"], axs[0][1], "taux de mutation $p_m$")
    courbe(texte, "crossover", ["uniform", "onepoint"], axs[1][0], "croisement")
    courbe(texte, "elite_ratio", ["0.25", "0.5", "0.75"], axs[1][1], "ratio d'élites")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"convergence_{texte}.pdf")); plt.close(fig)

# ---- longueur des phrases retenues (biais vers les phrases courtes)
lines = []
for t in TXT:
    S = [l.strip() for l in open(os.path.join(ROOT, "data", f"texte{t}_HuggingFace.txt")) if l.strip() and not l.startswith("#")]
    L = [len(s.split()) for s in S]
    q = sorted(L)[len(L) // 3]
    row = [f"texte{t}", f"{sum(L)/len(L):.1f}"]
    for param, v in [("crossover", "uniform"), ("use_stopwords", "false")]:
        x = d[(d.t == t) & (d.parametre == param) & (d.valeur == v)]
        sel = [L[int(i) - 1] for s in x.selection for i in s.split(",")]
        row += [f"{sum(sel)/len(sel):.1f}", f"{100*sum(v2 <= q for v2 in sel)/len(sel):.0f}\\,\\%"]
    lines.append(" & ".join(row) + " \\\\")
open(os.path.join(TAB, "longueur.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")
print("ok ->", FIG, TAB)
