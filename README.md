# ElecSmart

Dashboard Streamlit qui aide les ménages belges à choisir quand lancer leurs appareils, à partir des données ouvertes du réseau Elia (charge, éolien, solaire).
Un score (60 % part renouvelable, 40 % marge du réseau) classe chaque heure, et une fenêtre glissante recommande le meilleur créneau par appareil.
Un notebook d'analyse complète le projet : nettoyage des données, exploration et évaluation chiffrée de la prévision de charge à 24 h.

Ce projet a été développé dans le cadre d'un cursus de Master 1 en Informatique.

## Fonctionnalités principales

- **Analyse du réseau en temps réel** : Connexion à l'API Open Data d'Elia pour récupérer la charge globale, la production éolienne et la production solaire.
- **Scoring écologique et financier** : Algorithme pondéré (60% énergie renouvelable, 40% charge réseau) permettant de définir un score de viabilité énergétique et d'estimer un tarif (en €/kWh).
- **Moteur de recommandation** : Utilisation d'un algorithme de fenêtre glissante (sliding window) sur les prévisions des 24 prochaines heures pour identifier les créneaux d'utilisation optimaux.
- **Gestion dynamique des appareils** : Possibilité d'ajouter des appareils personnalisés (consommation et durée) avec un stockage persistant via la gestion d'état (Session State).
- **Prévisions Machine Learning** : Intégration d'un modèle statistique ARIMA(5,1,0) pour la prévision de charge réseau à 24 heures (si les données historiques sont suffisantes).

## Notebook d'analyse

`ElecSmart_analyse.ipynb` reprend la logique du dashboard (mêmes sources Elia, même score, même ARIMA(5,1,0)) pour l'évaluer sur 4 semaines de données réelles (27/10 → 23/11/2026) :

1. **Récupération** paginée de l'API Elia (100 lignes par appel, tranches d'une semaine car l'API refuse `offset + limit > 10 000`) : 192 appels, 18 816 lignes.
2. **Nettoyage** pandas : fuseau horaire, doublons, valeurs manquantes, grille régulière de 15 min puis agrégation horaire, avec les tailles avant et après chaque étape.
3. **Exploration** : charge sur une journée et sur une semaine, relation avec l'éolien et le solaire, score ÉlecSmart par heure.
4. **Prévision** ARIMA(5,1,0) avec les dernières 24 h comme jeu de test (MAE et RMSE en MW).
5. **Baseline** : régression linéaire scikit-learn (heure, jour, éolien et solaire prévus), plus un modèle naïf « J-1 » et la prévision officielle d'Elia comme référence.
6. **Diagnostic et amélioration** : l'autocorrélation révèle des cycles de 24 h et 168 h que l'ARIMA(5,1,0) ne capte pas. On lui ajoute des termes de Fourier, sans changer son ordre.
7. **Validation glissante** sur 7 jours, tous les modèles étant réentraînés à chaque jour.

Les jeux *near-real-time* utilisés par le dashboard ne gardent qu'environ un jour de mesures. Le notebook utilise donc leurs équivalents historiques, avec les mêmes mesures : `ods001` (charge), `ods031` (éolien) et `ods209` (solaire).

**Mode secours** : à chaque exécution réussie, les données brutes sont enregistrées dans `data/*.csv`. Si l'API ne répond pas (ou avec `FORCER_CSV = True`), le notebook relit ces CSV réels. Aucune donnée n'est simulée. Le mode utilisé est affiché dans la sortie de la section 2.

### Résultats principaux

Prévision de la charge à 24 h, erreurs en MW :

| Modèle | MAE jour de test (lun. 23/11) | RMSE jour de test | MAE moyenne sur 7 jours |
|---|---:|---:|---:|
| ARIMA(5,1,0) (modèle du dashboard) | 1 968 | 2 278 | 1 230 |
| **ARIMA(5,1,0) + termes de Fourier 24 h / 168 h** | **319** | 378 | **401** |
| Régression linéaire (heure, jour, éolien, solaire) | 732 | 821 | 419 |
| Naïf : même heure la veille | 1 246 | 1 462 | 490 |
| Référence : prévision J-1 d'Elia | 335 | **374** | 229 |

- Sans saisonnalité, l'ARIMA(5,1,0) prévoit une valeur presque constante au-delà de quelques heures et fait moins bien que le modèle naïf. Lui ajouter des termes de Fourier divise son erreur par 3.
- Sur un seul jour de test, ARIMA + Fourier semble battre Elia, mais la validation sur 7 jours montre le contraire (401 contre 229 MW). Il se situe au niveau de la régression linéaire : Elia, qui utilise la météo, reste la référence.
- Le score ÉlecSmart classe bien les heures entre elles (meilleur la nuit et vers midi, pire entre 17 h et 19 h), mais avec les seuils fixes 0,35 / 0,65, aucune heure de novembre n'est « Favorable ».

## Technologies utilisées

- **Langage** : Python 3
- **Interface Web** : Streamlit
- **Manipulation de données** : Pandas, NumPy
- **Requêtes API** : Requests
- **Machine Learning** : Statsmodels (ARIMA), scikit-learn (régression de référence)
- **Visualisation (notebook)** : Matplotlib

## Installation et Exécution

1. Cloner ce dépôt localement :
   ```bash
   git clone https://github.com/Louprich667/ElecSmart-.git
   cd ElecSmart-
   ```

2. Installer les dépendances (versions testées sous Python 3.12) :
   ```bash
   pip install -r requirements.txt
   ```

3. Lancer le dashboard :
   ```bash
   streamlit run Dashboard_Consumer.py
   ```

4. Ouvrir le notebook d'analyse :
   ```bash
   jupyter notebook ElecSmart_analyse.ipynb
   ```
   ou le réexécuter entièrement en ligne de commande (environ 2 à 3 minutes, surtout pour le téléchargement) :
   ```bash
   jupyter nbconvert --to notebook --execute --inplace ElecSmart_analyse.ipynb
   ```

## Architecture des Données (API Elia)

Le dashboard s'appuie sur trois jeux de données fournis par Elia :
- `ods002` : Mesures et prévisions de la charge du réseau.
- `ods086` : Prévisions de la production éolienne.
- `ods210` : Prévisions de la production solaire (total Belgique). Il remplace `ods087`, qu'Elia a arrêté (plus aucun enregistrement).

Pour contourner la limite de 100 enregistrements imposée par l'API (notamment pour les données divisées par régions), l'application implémente un système de pagination asynchrone (offsetting) permettant de reconstituer un historique complet sur 24 heures.
