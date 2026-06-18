# ElecSmart

ElecSmart est un tableau de bord interactif conçu pour l'optimisation de la consommation énergétique domestique. L'application analyse les données du réseau électrique belge en temps réel afin de recommander les meilleurs créneaux horaires d'utilisation pour divers appareils électroménagers.

Ce projet a été développé dans le cadre d'un cursus de Master 1 en Informatique.

## Fonctionnalités principales

- **Analyse du réseau en temps réel** : Connexion à l'API Open Data d'Elia pour récupérer la charge globale, la production éolienne et la production solaire.
- **Scoring écologique et financier** : Algorithme pondéré (60% énergie renouvelable, 40% charge réseau) permettant de définir un score de viabilité énergétique et d'estimer un tarif (en €/kWh).
- **Moteur de recommandation** : Utilisation d'un algorithme de fenêtre glissante (sliding window) sur les prévisions des 24 prochaines heures pour identifier les créneaux d'utilisation optimaux.
- **Gestion dynamique des appareils** : Possibilité d'ajouter des appareils personnalisés (consommation et durée) avec un stockage persistant via la gestion d'état (Session State).
- **Prévisions Machine Learning** : Intégration d'un modèle statistique ARIMA(5,1,0) pour la prévision de charge réseau à 24 heures (si les données historiques sont suffisantes).

## Technologies utilisées

- **Langage** : Python 3
- **Interface Web** : Streamlit
- **Manipulation de données** : Pandas, NumPy
- **Requêtes API** : Requests
- **Machine Learning** : Statsmodels (ARIMA)

## Installation et Exécution

1. Cloner ce dépôt localement :
   ```bash
   git clone https://github.com/Louprich667/ElecSmart-.git
   cd ElecSmart-
   ```

2. Installer les dépendances requises :
   ```bash
   pip install streamlit pandas requests plotly numpy statsmodels
   ```

3. Lancer l'application :
   ```bash
   streamlit run Dashboard_Consumer.py
   ```

## Architecture des Données (API Elia)

Le projet s'appuie sur trois jeux de données fournis par Elia :
- `ods002` : Mesures et prévisions de la charge du réseau.
- `ods086` : Prévisions de la production éolienne.
- `ods087` : Prévisions de la production solaire.

Pour contourner la limite de 100 enregistrements imposée par l'API (notamment pour les données divisées par régions), l'application implémente un système de pagination asynchrone (offsetting) permettant de reconstituer un historique complet sur 24 heures.
