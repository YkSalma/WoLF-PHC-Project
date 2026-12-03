# WoLF-PHC Implementation & Extension (INFO-F409)

Projet de groupe (trois étudiants) visant à implémenter, analyser et étendre les algorithmes de renforcement multi-agents **PHC (Policy Hill-Climbing)** et **WoLF-PHC (Win or Learn Fast Policy Hill-Climbing)**, d'après les travaux de Bowling et Veloso (IJCAI 2001).

## 🚀 Objectifs du projet
1. **Implémentation :** Développement des agents PHC et WoLF-PHC appliqués au jeu à somme nulle *Matching Pennies*.
2. **Reproduction :** Simulation de l'auto-jeu (*self-play*) et reproduction de la comparaison de stabilité de la politique (Figure 2a de l'article de référence).
3. **Extension :** Évaluation de la vitesse d'adaptation des agents suite à un changement soudain du biais d'un adversaire fixe.

## 📂 Structure du dépôt
- `project.ipynb` : Notebook du projet (environnement `MatrixGame`, agents, tests et présentation des résultats).
- `learners.py` : Logique des agents (mise à jour Q-learning, calcul de la politique moyenne, et sélection du pas selon le principe WoLF).
- `run_experiments.py` : Script principal pour exécuter les scénarios d'auto-jeu et de changement d'adversaire.
- `plot_results.py` : Génération des graphiques de trajectoire et de performance.
- `test_project.py` : Suite de tests unitaires et déterministes.
- `results/` : Dossier contenant les données sérialisées et les traces échantillonnées.

## 🛠️ Installation et Exécution
1. Cloner le dépôt et créer un environnement virtuel :
   ```bash
   python -m venv .venv
   # Sous Windows :
   .\.venv\Scripts\python -m pip install numpy matplotlib
   # Sous macOS / Linux :
   .venv/bin/python -m pip install numpy matplotlib
   ```
   Le notebook utilise aussi `gymnasium`, `pettingzoo`, `jupyter` et `ipython` (environnement `MatrixGame`) :
   ```bash
   .venv/bin/python -m pip install gymnasium pettingzoo jupyter ipython
   ```
2. Lancer les tests :
   ```bash
   python test_project.py
   ```
3. Lancer les expériences (quelques minutes ; `--quick` pour une version courte qui vérifie seulement que tout tourne) :
   ```bash
   python run_experiments.py
   ```
4. Générer les graphiques dans `results/` :
   ```bash
   python plot_results.py
   ```
5. Ouvrir `project.ipynb` et exécuter toutes les cellules. Les résultats déjà calculés dans `results/` sont réutilisés ; mettre `RUN_EXPERIMENTS = True` pour tout recalculer.

## ⚙️ Paramètres
L'article indique seulement que α et δ décroissent en 1/t et que δ_l / δ_w = 2 pour les jeux matriciels. Nos choix :
- α_t = 1 / (10 + t / 10 000)
- δ_w,t = 1 / (1 000 + t / 2), δ_l,t = 2 δ_w,t
- exploration ε = 0.05 (action uniforme)
- jeu sans état : mise à jour Q(a) ← Q(a) + α (r − Q(a)) (γ = 0)

## 📊 Résultats
| Expérience | PHC | WoLF-PHC |
|---|---|---|
| Self-play, max \|Pr(Heads) − 0.5\| sur les 100 000 dernières itérations (moyenne sur 10 graines) | 0.298 | 0.013 |
| Extension : itérations après le changement pour atteindre Pr(Tails) ≥ 0.9 (moyenne sur 20 graines) | 58 190 | 58 140 |

- **Figure 2(a)** (`results/figure2a.png`) : comme dans l'article, PHC oscille autour de l'équilibre sans converger, WoLF-PHC s'en rapproche et y reste.
- **Extension** (`results/adaptation.png`) : WoLF-PHC ne s'adapte pas plus vite que PHC. Après le changement, sa politique actuelle dépasse vite sa politique moyenne (presque entièrement Heads), il se considère comme « gagnant » et utilise le petit pas δ_w pendant plus de 99,9 % de l'adaptation.
