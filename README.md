# Optimisation bayésienne face aux simulations qui plantent

Une simulation coûteuse ne renvoie pas toujours un résultat : un solveur peut diverger ou ne pas converger. On ne connaît pas à l'avance la zone où ça arrive. On parle de **contraintes cachées**.

Ce projet compare plusieurs façons de mener une **optimisation bayésienne** malgré ces échecs, avec le krigeage (processus gaussien) de la bibliothèque **SMT**.

## Le problème test (`src/simulation.py`)

La « simulation » résout l'équation de Poisson 2D (différences finies, grille 15 × 15) avec la méthode de la boule pesante (heavy ball) :

u<sub>k+1</sub> = u<sub>k</sub> − τ (A u<sub>k</sub> − b) + β (u<sub>k</sub> − u<sub>k−1</sub>)

- **Paramètres à régler :** le pas τ ∈ [0,1 ; 4] et l'inertie β ∈ [0 ; 0,99].
- **Objectif :** le log10 du résidu relatif après 60 itérations (plus bas = mieux).
- **Échec :** si la méthode diverge, la simulation ne renvoie rien. Environ 24 % du domaine échoue.

L'intérêt de ce cas : la théorie donne la frontière d'échec (τ < 2(1 + β)) et l'optimum (τ\* ≈ 3,32, β\* ≈ 0,67, pour un conditionnement de 103). **L'optimum est collé à la frontière d'échec**, comme souvent en pratique : les meilleurs réglages sont les plus agressifs.

## Les stratégies (`src/strategies.py`)

Toutes partent du même plan d'expériences (LHS, 10 points), puis maximisent l'amélioration espérée (EI) d'un krigeage SMT.

| stratégie | traitement des échecs |
|---|---|
| aléatoire | aucun modèle : la référence à battre |
| ignorer | le krigeage n'apprend que sur les succès ; les échecs sont oubliés |
| pénalité | un échec reçoit la pire valeur observée |
| faisabilité | un second krigeage apprend la probabilité de succès ; on maximise EI × P(succès) |

## Protocole (`src/experience.py`)

- Budget : 40 simulations par optimisation, 10 graines par stratégie.
- Référence : le meilleur point d'une grille 200 × 200.
- Mesures : écart final à la référence, nombre de simulations ratées, part des graines qui arrivent à moins de 0,5 de la référence.

```bash
pip install -r requirements.txt
make simulation    # vérifie le problème test
make rapide        # 2 graines, budget 20
make experience    # 10 graines, budget 40 (quelques minutes)
```

## Résultats

10 graines, budget de 40 simulations. Référence : log10 résidu = −5,53, en τ = 3,33, β = 0,68 (théorie : τ\* = 3,32, β\* = 0,67). « Écart » = meilleur résultat trouvé − référence (0 = optimum ; 1 = un facteur 10 sur le résidu).

| stratégie | écart médian | écart moyen | simulations ratées (sur 40) | graines à moins de 0,5 de l'optimum |
|---|---|---|---|---|
| aléatoire | 1,79 | 1,93 | 10,1 | 0 / 10 |
| ignorer | 1,65 | 1,82 | **25,2** | 0 / 10 |
| pénalité | 0,71 | 1,04 | **6,5** | 0 / 10 |
| **faisabilité** | **0,69** | **0,65** | 15,2 | **2 / 10** |

![Convergence et points évalués](results/figures.png)

### Ce que montrent ces mesures

**1. Ignorer les échecs est la pire idée.** Cette stratégie gaspille 25 simulations sur 40 dans la zone qui plante, et fait à peine mieux que le hasard. Comme le modèle ne garde aucune trace des échecs, l'amélioration espérée reste haute là-bas, et il y retourne sans cesse (croix rouges sur la figure).

**2. Il faut que le modèle « voie » les échecs.** La pénalité et la faisabilité divisent l'écart à l'optimum par plus de deux par rapport au hasard.

**3. Pénalité ou faisabilité : un compromis.** La pénalité rate le moins de simulations (6,5) : la « falaise » artificielle repousse l'optimiseur loin de la frontière. Mais l'optimum est collé à cette frontière. La faisabilité ose s'en approcher : elle rate plus de simulations (15,2), mais c'est la seule qui atteint l'optimum (2 graines sur 10) et la plus régulière (écart moyen 0,65 contre 1,04).

**4. Le bon choix dépend du coût d'un échec.** Si une simulation ratée coûte aussi cher qu'une réussie, la faisabilité gagne. Si un échec coûte très cher (calcul long avant le plantage), la pénalité, plus prudente, peut être préférable.

## Limites

- Un problème test à 2 paramètres et peu coûteux : il sert à comparer des stratégies, pas à mesurer un gain de temps réel.
- La probabilité de succès est apprise par un krigeage sur des étiquettes 0/1, une approximation simple. Un classifieur par processus gaussien serait plus rigoureux.
- 10 graines seulement : l'écart médian entre pénalité et faisabilité (0,71 contre 0,69) n'est pas significatif ; la différence se voit sur la régularité et sur l'atteinte de l'optimum.
- Le critère est maximisé sur 3 000 candidats tirés au hasard, pas par un optimiseur.

## Auteur

Salifou Abdou Sakirou, Master CHPS (Calcul Haute Performance et Simulation), Université de Perpignan Via Domitia
