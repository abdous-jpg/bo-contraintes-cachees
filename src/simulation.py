"""La « simulation coûteuse » : un solveur itératif pour Poisson 2D, qui peut diverger.

On résout A u = b, où A est la matrice du laplacien 2D (différences finies, 5 points,
grille 15 x 15, conditions de Dirichlet), normalisée pour que sa plus grande valeur
propre vaille 1. Le solveur est la méthode de la boule pesante (heavy ball, Polyak) :

    u_{k+1} = u_k - tau * (A u_k - b) + beta * (u_k - u_{k-1})

Deux paramètres à régler : le pas tau et l'inertie beta.
Objectif : log10 du résidu relatif après K = 60 itérations (plus bas = mieux).
Échec (« contrainte cachée ») : la méthode diverge. Le code ne renvoie alors aucune
valeur, comme un vrai solveur qui plante. On sait seulement que le point a échoué.

Avantage pédagogique : la théorie donne l'optimum et la frontière d'échec.
  stabilité : 0 <= beta < 1 et 0 < tau < 2 (1 + beta)   (si lambda_max = 1)
  optimum   : beta* = ((sqrt(k) - 1) / (sqrt(k) + 1))^2,  tau* = 4 / (1 + 1/sqrt(k))^2
avec k le conditionnement de A. L'optimum est tout près de la frontière d'échec.
"""
import numpy as np
import scipy.sparse as sp

N = 15            # points intérieurs par direction
K = 60            # itérations par « simulation »
BORNES = np.array([[0.1, 4.0],    # tau
                   [0.0, 0.99]])  # beta


def _matrice():
    t = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N, N))
    I = sp.identity(N)
    A = (sp.kron(I, t) + sp.kron(t, I)).tocsr()
    i = np.arange(1, N + 1)
    lam = 4 * np.sin(i * np.pi / (2 * (N + 1))) ** 2
    lmax, lmin = 2 * lam.max(), 2 * lam.min()
    return A / lmax, lmax / lmin


A, KAPPA = _matrice()
B = np.ones(N * N)
SQ = np.sqrt(KAPPA)
BETA_OPT = ((SQ - 1) / (SQ + 1)) ** 2
TAU_OPT = 4 / (1 + 1 / SQ) ** 2


class EchecSimulation(Exception):
    """Le solveur a divergé : pas de valeur à renvoyer."""


def simuler(x):
    """x = (tau, beta). Renvoie log10 du résidu relatif après K itérations, ou lève EchecSimulation."""
    tau, beta = float(x[0]), float(x[1])
    u = np.zeros_like(B)
    u_prec = u.copy()
    r0 = np.linalg.norm(B)
    for _ in range(K):
        r = A @ u - B
        u, u_prec = u - tau * r + beta * (u - u_prec), u
        nr = np.linalg.norm(r)
        if not np.isfinite(nr) or nr > 1e3 * r0:
            raise EchecSimulation
    res = np.linalg.norm(A @ u - B) / r0
    if not np.isfinite(res) or res > 1:
        raise EchecSimulation
    return np.log10(res)


def optimum_reference(n=400):
    """Meilleure valeur sur une grille fine n x n : la cible à atteindre."""
    best = (np.inf, None)
    for tau in np.linspace(*BORNES[0], n):
        for beta in np.linspace(*BORNES[1], n):
            try:
                v = simuler((tau, beta))
                if v < best[0]:
                    best = (v, (tau, beta))
            except EchecSimulation:
                pass
    return best


if __name__ == "__main__":
    print(f"conditionnement {KAPPA:.1f} ; optimum théorique tau* = {TAU_OPT:.3f}, beta* = {BETA_OPT:.3f}")
    print(f"valeur à l'optimum théorique : {simuler((TAU_OPT, BETA_OPT)):.3f}")
    rng = np.random.default_rng(0)
    pts = rng.uniform(BORNES[:, 0], BORNES[:, 1], (2000, 2))
    ok = 0
    for p in pts:
        try:
            simuler(p); ok += 1
        except EchecSimulation:
            pass
    print(f"part du domaine qui échoue : {1 - ok / len(pts):.0%}")
