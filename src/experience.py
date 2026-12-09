"""Compare les quatre stratégies sur plusieurs graines.

Usage : python3 src/experience.py            (10 graines, budget 40 simulations)
        python3 src/experience.py --rapide   (2 graines, budget 20)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simulation import BORNES, BETA_OPT, TAU_OPT, EchecSimulation, optimum_reference, simuler
from strategies import optimiser

RAPIDE = "--rapide" in sys.argv
GRAINES = range(2) if RAPIDE else range(10)
BUDGET = 20 if RAPIDE else 40
STRATEGIES = ["aleatoire", "ignorer", "penalite", "faisabilite"]
RES = Path(__file__).resolve().parents[1] / "results"
SEUIL = 0.5          # « proche de l'optimum » : à moins de 0,5 décade du meilleur résidu


def main():
    RES.mkdir(exist_ok=True)
    print("Calcul de l'optimum de référence (grille 200 x 200)…")
    y_ref, x_ref = optimum_reference(200)
    print(f"référence : {y_ref:.3f} en tau = {x_ref[0]:.3f}, beta = {x_ref[1]:.3f} "
          f"(théorie : tau* = {TAU_OPT:.3f}, beta* = {BETA_OPT:.3f})\n")
    lignes, courbes, exemple = [], [], {}
    for s in STRATEGIES:
        t0 = time.perf_counter()
        for g in GRAINES:
            hist = optimiser(s, BUDGET, g)
            vals = [v for _, v in hist]
            best, courbe, atteint = np.inf, [], None
            for i, v in enumerate(vals, 1):
                if v is not None and v < best:
                    best = v
                courbe.append(best)
                if atteint is None and best <= y_ref + SEUIL:
                    atteint = i
            courbes += [{"strategie": s, "graine": g, "evaluation": i + 1, "meilleur": c}
                        for i, c in enumerate(courbe)]
            lignes.append({"strategie": s, "graine": g, "meilleur": best, "ecart": best - y_ref,
                           "echecs": sum(v is None for v in vals),
                           "evals_pour_atteindre": atteint if atteint else np.nan,
                           "atteint": atteint is not None})
            if g == 0:
                exemple[s] = hist
        print(f"{s:12s} terminé en {time.perf_counter() - t0:6.1f} s")
    res = pd.DataFrame(lignes)
    res.to_csv(RES / "resultats.csv", index=False)
    pd.DataFrame(courbes).to_csv(RES / "courbes.csv", index=False)
    syn = res.groupby("strategie", sort=False).agg(
        ecart_median=("ecart", "median"), ecart_moyen=("ecart", "mean"),
        echecs_moyens=("echecs", "mean"), part_atteinte=("atteint", "mean"),
        evals_mediane=("evals_pour_atteindre", "median"))
    print(f"\n{len(GRAINES)} graines, budget {BUDGET} simulations "
          f"(écart = meilleur log10 résidu trouvé - référence ; 0 = optimum)\n")
    print(syn.round(3).to_string())
    syn.round(4).to_csv(RES / "synthese.csv")
    tracer(pd.DataFrame(courbes), exemple, y_ref, x_ref)


def tracer(courbes, exemple, y_ref, x_ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for s, d in courbes.groupby("strategie", sort=False):
        m = d.groupby("evaluation")["meilleur"].median() - y_ref
        a1.plot(m.index, m.values, label=s)
    a1.set_xlabel("nombre de simulations")
    a1.set_ylabel("écart à l'optimum (médiane des graines)")
    a1.set_title("Convergence")
    a1.legend()
    t = np.linspace(*BORNES[0], 120)
    b = np.linspace(*BORNES[1], 120)
    Z = np.full((len(b), len(t)), np.nan)
    for j, bb in enumerate(b):
        for i, tt in enumerate(t):
            try:
                Z[j, i] = simuler((tt, bb))
            except EchecSimulation:
                pass
    cs = a2.contourf(t, b, Z, levels=20, cmap="viridis")
    a2.contourf(t, b, np.isnan(Z).astype(float), levels=[0.5, 1.5], colors=["#d9d9d9"])
    fig.colorbar(cs, ax=a2, label="log10 résidu (zone grise : échec)")
    for s, mk in [("faisabilite", "o"), ("ignorer", "x")]:
        h = exemple[s]
        X = np.array([p for p, _ in h])
        a2.scatter(X[:, 0], X[:, 1], marker=mk, s=28, label=s,
                   c="white" if s == "faisabilite" else "red", edgecolors="black", linewidths=0.6)
    a2.plot(*x_ref, marker="*", color="gold", markersize=16, markeredgecolor="black", label="optimum")
    a2.set_xlabel("pas tau")
    a2.set_ylabel("inertie beta")
    a2.set_title("Points évalués (graine 0)")
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RES / "figures.png", dpi=120)


if __name__ == "__main__":
    main()
