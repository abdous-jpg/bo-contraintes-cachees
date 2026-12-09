"""Optimisation bayésienne face aux échecs de simulation, avec le krigeage de SMT.

Boucle commune : un plan d'expériences initial (LHS, 10 points), puis à chaque itération
on choisit le point qui maximise un critère d'acquisition, on lance la simulation,
on ajoute le résultat (valeur ou échec) aux données.

Le modèle de substitution est le krigeage de SMT (KRG), c'est-à-dire un processus gaussien.
Le critère est l'amélioration espérée (Expected Improvement, EI).

Quatre stratégies :
  aleatoire  : tirages uniformes, sans modèle. La référence à battre.
  ignorer    : le krigeage n'apprend que sur les succès ; les échecs sont oubliés.
               Risque : retourner sans cesse dans la zone qui plante.
  penalite   : un échec reçoit la pire valeur observée parmi les succès.
               Simple, mais crée une « falaise » artificielle dans le modèle.
  faisabilite: un second krigeage apprend la probabilité de succès (1 = succès, 0 = échec) ;
               on maximise EI x P(succès).
"""
import warnings

import numpy as np
from scipy.stats import norm
from smt.sampling_methods import LHS
from smt.surrogate_models import KRG

from simulation import BORNES, EchecSimulation, simuler

warnings.filterwarnings("ignore")
N_INIT, N_CANDIDATS = 10, 3000


def _vers01(x):
    return (x - BORNES[:, 0]) / (BORNES[:, 1] - BORNES[:, 0])


def _krigeage(x01, y):
    m = KRG(theta0=[1e-1], nugget=1e-6, print_global=False)
    m.set_training_values(x01, y)
    m.train()
    return m


def _ei(modele, c01, y_min):
    mu = modele.predict_values(c01).ravel()
    s = np.sqrt(np.maximum(modele.predict_variances(c01).ravel(), 1e-12))
    gain = y_min - mu
    z = gain / s
    return gain * norm.cdf(z) + s * norm.pdf(z)


def optimiser(strategie, budget, graine):
    """Renvoie la liste des évaluations : (x, valeur ou None si échec)."""
    rng = np.random.default_rng(graine)
    if strategie == "aleatoire":
        xs = rng.uniform(BORNES[:, 0], BORNES[:, 1], (budget, 2))
    else:
        xs = LHS(xlimits=BORNES, criterion="maximin", seed=graine)(N_INIT)
    hist = []
    for x in xs:
        hist.append((x, _evaluer(x)))
    while len(hist) < budget:
        hist.append(_suivant(strategie, hist, rng))
    return hist


def _evaluer(x):
    try:
        return simuler(x)
    except EchecSimulation:
        return None


def _suivant(strategie, hist, rng):
    X = np.array([h[0] for h in hist])
    ok = np.array([h[1] is not None for h in hist])
    y_ok = np.array([h[1] for h in hist if h[1] is not None])
    cand = rng.uniform(BORNES[:, 0], BORNES[:, 1], (N_CANDIDATS, 2))
    c01 = _vers01(cand)
    if ok.sum() < 3:                                   # pas assez de succès : on explore
        x = cand[0]
        return x, _evaluer(x)
    y_min = y_ok.min()
    if strategie == "ignorer":
        acq = _ei(_krigeage(_vers01(X[ok]), y_ok), c01, y_min)
    elif strategie == "penalite":
        y = np.array([h[1] if h[1] is not None else y_ok.max() for h in hist])
        acq = _ei(_krigeage(_vers01(X), y), c01, y_min)
    elif strategie == "faisabilite":
        ei = _ei(_krigeage(_vers01(X[ok]), y_ok), c01, y_min)
        p = np.clip(_krigeage(_vers01(X), ok.astype(float)).predict_values(c01).ravel(), 0, 1)
        acq = ei * p
    else:
        raise ValueError(strategie)
    x = cand[int(np.argmax(acq))]
    return x, _evaluer(x)
