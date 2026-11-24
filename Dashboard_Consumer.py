# ================================================================================
# PROJET : ÉlecSmart - Tableau de Bord Intelligent de Recommandation Énergétique
# AUTEUR : Lourich Youssef (Master 1 Informatique)
# ================================================================================
#
# ARCHITECTURE DU SCRIPT (Sommaire avec lignes) :
#
# 1. IMPORTATIONS (Lignes 40 à 56)
#    - Chargement des librairies (Streamlit, Pandas, Requests).
#    - Import de l'IA (ARIMA) pour les prévisions.
#
# 2. CONFIGURATION ET CONSTANTES (Lignes 58 à 82)
#    - Configuration de la page Web.
#    - Constantes de prix et d'API.
#    - Dictionnaire des appareils électroménagers.
#
# 3. DESIGN CSS (Lignes 84 à 118)
#    - Code CSS injecté pour embellir l'interface (jauge d'énergie).
#
# 4. FETCHING : RÉCUPÉRATION DES DONNÉES (Lignes 120 à 196)
#    - fetch_elia : Requêtes vers l'API avec contournement de la limite des 100 résultats (Pagination).
#    - generate_simulated_data : Données de secours générées mathématiquement si l'API crashe.
#    - fetch_all_data : Fonction maître qui orchestre la récupération.
#
# 5. MOTEUR DE SCORING ET RECOMMANDATION (Lignes 198 à 253)
#    - compute_score : Le cœur algorithmique (Pondération 60% Vert / 40% Charge).
#    - estimate_price : Traduction du score en Euros.
#    - build_hourly_scores : Lissage des données au quart d'heure.
#    - find_best_slot : Algorithme de la "Fenêtre Glissante" (Sliding Window).
#
# 6. GESTION DE LA SESSION ET VARIABLES (Lignes 255 à 297)
#    - st.session_state : Mémoire du navigateur pour enregistrer les nouveaux appareils.
#    - Extraction des valeurs instantanées (Temps Réel).
#
# 7. INTERFACE WEB : MENU LATÉRAL (Lignes 299 à 330)
#    - Sidebar pour naviguer entre les pages et ajouter des appareils.
#
# 8. PAGE 1 : VUE D'ENSEMBLE (Lignes 332 à 377)
#    - Affichage des métriques instantanées et recommandations immédiates.
#
# 9. PAGE 2 : PRÉVISIONS 24H (Lignes 379 à 421)
#    - Graphique de projection de la journée et tableau des économies.
#
# 10. PAGE 3 : MODE TECHNIQUE (Lignes 423 à la fin)
#    - Monitoring de l'API Elia, transparence des calculs et modèle Machine Learning (ARIMA).
# ================================================================================

# ---------------------------------------------------------
# 1. IMPORTATIONS DES LIBRAIRIES
# ---------------------------------------------------------
import streamlit as st          # Framework pour créer l'interface web (Dashboard)
import pandas as pd             # Manipulation de données en tableaux (DataFrames)
import requests                 # Pour envoyer des requêtes HTTP aux API (Elia)
import plotly.graph_objects as go # Création de graphiques interactifs avancés
import numpy as np              # Outils mathématiques (tableaux, fonctions trigo)
import warnings                 # Pour masquer les alertes non bloquantes
from datetime import datetime, timedelta, timezone # Gestion du temps et des fuseaux horaires
import time                     # Mesure des temps de réponse (latence)

warnings.filterwarnings('ignore') # Désactive les messages d'avertissement dans la console

# Tentative d'importation du modèle ARIMA pour le Machine Learning
try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True  # Si la librairie existe, on active l'IA
except ImportError:
    ARIMA_AVAILABLE = False # Sinon, l'application fonctionne quand même en mode dégradé

# ---------------------------------------------------------
# 2. CONFIGURATION DE LA PAGE STREAMLIT
# ---------------------------------------------------------
st.set_page_config(
    page_title="ÉlecSmart",      # Nom dans l'onglet du navigateur
    page_icon="⚡",               # Icône du navigateur
    layout="wide",               # Utiliser toute la largeur de l'écran
    initial_sidebar_state="collapsed" # Menu caché par défaut pour plus d'immersion
)

# ---------------------------------------------------------
# CONSTANTES ET PARAMÈTRES GLOBAUX
# ---------------------------------------------------------
ELIA_API = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets" # URL racine de l'API Elia
PRICE_MIN = 0.20        # Prix plancher estimé de l'électricité (€/kWh)
PRICE_MAX = 0.38        # Prix plafond estimé de l'électricité (€/kWh)
LOAD_MAX_MW = 14000     # Capacité maximale théorique du réseau belge (en Mégawatts)

# Dictionnaire servant de base de données initiale pour les appareils
DEFAULT_APPLIANCES = {
    "Lave-linge": {"kwh": 2.1, "duration_h": 2, "icon": "🫧"},
    "Lave-vaisselle": {"kwh": 1.8, "duration_h": 2, "icon": "🍽️"},
    "Sèche-linge": {"kwh": 3.5, "duration_h": 1.5, "icon": "👕"},
    "Voiture EV": {"kwh": 7.4, "duration_h": 4, "icon": "🔌"},
    "Chauffe-eau": {"kwh": 4.0, "duration_h": 3, "icon": "🌡️"},
}

# ---------------------------------------------------------
# 3. INJECTION DU CODE CSS (DESIGN)
# ---------------------------------------------------------
# Ce bloc permet d'écrire du code CSS pur à l'intérieur de Python pour styliser la page
st.markdown("""
<style>
/* Cacher les éléments superflus de Streamlit pour donner un look d'Application Native */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Rendre l'affichage des gros chiffres (métriques) plus doux et propre */
div[data-testid="metric-container"] {
    background-color: transparent;
    padding: 10px 0;
}

/* Design de la barre de progression (Jauge d'énergie renouvelable) */
.mix-bar {
    border-radius: 8px; /* Bords arrondis */
    height: 12px;
    overflow: hidden;
    display: flex;
    background: var(--secondary-background-color); /* S'adapte au thème clair/sombre */
    margin-top: 8px;
}
.mix-renewable {
    background: #059669; /* Vert écologique */
    height: 100%;
    transition: width 0.5s ease; /* Animation fluide de la barre */
}
.mix-fossil {
    flex: 1; /* Le reste de la barre est pris par le fossile/nucléaire */
    height: 100%;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 4. FONCTIONS DE RÉCUPÉRATION DE DONNÉES (FETCHING)
# ---------------------------------------------------------
def fetch_elia(dataset, limit=400, extra_where=None):
    """
    Fonction chargée de contacter l'API OpenData d'Elia.
    Utilise un système de "Pagination" (offset) pour contourner la limite de 100 résultats par appel.
    `extra_where` permet d'ajouter un filtre ODSQL (ex : ne garder que le total Belgique).
    """
    start = time.time() # Chronomètre pour calculer la latence
    url = f"{ELIA_API}/{dataset}/records"

    # Sécurité : On interdit à l'API de nous renvoyer des prévisions à plus de 24h
    future = datetime.now(timezone.utc) + pd.Timedelta(hours=24)
    where_clause = f'datetime <= "{future.isoformat()}"'
    if extra_where:
        where_clause += f" and {extra_where}"

    all_results = []
    
    try:
        # Boucle de pagination : on fait 4 appels de 100 résultats pour obtenir 400 résultats
        # C'est indispensable pour les jeux de données séparés par régions.
        for offset in range(0, limit, 100):
            params = {
                "limit": 100,             # Maximum autorisé par appel
                "offset": offset,         # On décale de 100 à chaque tour de boucle
                "order_by": "datetime DESC", # On veut les dates les plus récentes
                "where": where_clause     # Filtre sur la date
            }
            resp = requests.get(url, params=params, timeout=15) # Appel HTTP
            resp.raise_for_status()       # Déclenche une erreur si le serveur a planté
            data = resp.json().get("results", [])
            
            if not data:                  # Si la page est vide, on arrête de chercher
                break
            all_results.extend(data)      # On ajoute les données récupérées à notre liste globale
            
        latency = round((time.time() - start) * 1000) # Calcul du ping en millisecondes
        
        # Transformation de la liste de données brutes en un DataFrame Pandas (Tableau Excel)
        if all_results:
            df = pd.DataFrame(all_results)
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime']) # Conversion en format Date
                return df, True, latency
                
    except Exception as e:
        print(f"Erreur API Elia {dataset}: {e}")
        
    # Si la moindre erreur survient, on renvoie un tableau vide
    return pd.DataFrame(), False, 0

def generate_simulated_data():
    """
    Fonction de secours (Fallback) si l'API d'Elia est hors-ligne.
    Génère de fausses données réalistes en utilisant des fonctions mathématiques Sinusoïdales.
    """
    now = datetime.now(timezone.utc)
    dates = pd.date_range(end=now, periods=192, freq='15min') # Crée des dates tous les 1/4h sur 48h
    hours = np.array([d.hour + d.minute / 60 for d in dates])
    
    # Simulation de la charge : Sinusoïde avec des variations aléatoires (bruit)
    load_vals = np.clip(7000 + 3500 * np.sin(np.pi * (hours - 4) / 12) + np.random.normal(0, 250, len(hours)), 4000, 14000)
    wind_vals = np.clip(1800 + 700 * np.sin(np.pi * hours / 20) + np.random.normal(0, 350, len(hours)), 0, 5000)
    solar_vals = np.clip(np.where((hours >= 6) & (hours <= 21), 2200 * np.sin(np.pi * (hours - 6) / 15) + np.random.normal(0, 120, len(hours)), 0), 0, 4000)

    load_df = pd.DataFrame({'datetime': dates, 'measured': load_vals, 'mostrecentforecast': load_vals + np.random.normal(0, 100, len(hours)), 'dayaheadforecast': load_vals + np.random.normal(0, 200, len(hours))})
    wind_df = pd.DataFrame({'datetime': dates, 'realtime': wind_vals, 'mostrecentforecast': wind_vals + np.random.normal(0, 80, len(hours))})
    solar_df = pd.DataFrame({'datetime': dates, 'realtime': solar_vals, 'mostrecentforecast': np.clip(solar_vals + np.random.normal(0, 50, len(hours)), 0, 5000)})
    return load_df, wind_df, solar_df

def fetch_all_data():
    """
    Orchestrateur : Récupère les 3 jeux de données. 
    Si l'un d'entre eux échoue, la fonction bascule tout sur le simulateur.
    """
    load_df, load_ok, load_ms = fetch_elia("ods002", 100)  # Consommation Globale
    wind_df, wind_ok, wind_ms = fetch_elia("ods086", 400)  # Éolien (400 car divisé par régions)
    # Solaire : ods087 a été arrêté par Elia (0 enregistrement) et remplacé par ods210.
    # ods210 contient des lignes par province ET des lignes de total : on ne garde que le
    # total Belgique pour ne pas compter la production plusieurs fois.
    solar_df, solar_ok, solar_ms = fetch_elia("ods210", 400, 'region = "Belgium" and gridconnectiontype = "Total"')
    if 'measured' in solar_df.columns:
        solar_df = solar_df.rename(columns={'measured': 'realtime'}) # même nom de colonne qu'ods087

    # Imputation des données manquantes : 
    # Pour le futur, les colonnes "mesurées" (temps réel) sont vides. 
    # On comble donc ces "trous" (fillna) avec la colonne des "prévisions".
    if not load_df.empty and 'measured' in load_df.columns and 'mostrecentforecast' in load_df.columns:
        load_df['measured'] = load_df['measured'].fillna(load_df['mostrecentforecast'])
    if not wind_df.empty and 'realtime' in wind_df.columns and 'mostrecentforecast' in wind_df.columns:
        wind_df['realtime'] = wind_df['realtime'].fillna(wind_df['mostrecentforecast'])
    if not solar_df.empty and 'realtime' in solar_df.columns and 'mostrecentforecast' in solar_df.columns:
        solar_df['realtime'] = solar_df['realtime'].fillna(solar_df['mostrecentforecast'])
        
    api_status = {
        "Charge réseau (ods002)": {"ok": load_ok, "ms": load_ms, "rows": len(load_df)},
        "Éolien (ods086)": {"ok": wind_ok, "ms": wind_ms, "rows": len(wind_df)},
        "Solaire (ods210)": {"ok": solar_ok, "ms": solar_ms, "rows": len(solar_df)},
    }
    
    # Si la moindre API est HS, on écrase les DataFrames par les données simulées
    if not load_ok or not wind_ok or not solar_ok:
        sim_load, sim_wind, sim_solar = generate_simulated_data()
        if not load_ok: load_df = sim_load
        if not wind_ok: wind_df = sim_wind
        if not solar_ok: solar_df = sim_solar
        
    return load_df, wind_df, solar_df, api_status

# ---------------------------------------------------------
# 5. MOTEUR DE SCORING ET DE RECOMMANDATION
# ---------------------------------------------------------
def compute_score(load, wind, solar, load_max=LOAD_MAX_MW):
    """
    Cœur de l'intelligence artificielle du projet.
    Convertit les MW de production et de consommation en une note (Score) de 0 à 1.
    """
    load = max(float(load or 0), 0)   # Sécurise la variable pour éviter les crashs (Null/Nan)
    wind = max(float(wind or 0), 0)
    solar = max(float(solar or 0), 0)
    
    renewable = wind + solar          # Production verte totale
    
    # 1. Calcul du Ratio Renouvelable (Max 1.0)
    renewable_ratio = min(renewable / max(load, 1), 1.0)
    
    # 2. Calcul du Ratio de Charge réseau (1.0 = Réseau vide, 0.0 = Réseau saturé)
    load_ratio = max(0, 1 - (load / max(load_max, 1)))
    
    # 3. Fusion pondérée : Le renouvelable pèse pour 60%, l'état du réseau pour 40%
    score = max(0, min(1, renewable_ratio * 0.6 + load_ratio * 0.4))
    
    # Détermination du label et de la couleur selon le score
    if score > 0.65:
        return score, "Favorable", "#059669", "🟢"
    elif score > 0.35:
        return score, "Moyen", "#D97706", "🟡"
    else:
        return score, "Défavorable", "#DC2626", "🔴"

def local_hour(ts):
    """ Heure belge réelle (UTC+1 en hiver, UTC+2 en été) d'un horodatage UTC """
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("Europe/Brussels").hour

def estimate_price(score):
    """ Transforme un score écologique en tarif estimé (Euro / kWh) """
    return PRICE_MAX - (PRICE_MAX - PRICE_MIN) * score

def build_hourly_scores(load_df, wind_df, solar_df):
    """
    Prend des données chaotiques (toutes les 15 mins, par régions) 
    et les moyenne (resample) pour créer un tableau clair, heure par heure.
    """
    try:
        # Groupement par date et calcul de la moyenne par Heure (resample('h').mean())
        load_h = load_df.dropna(subset=['measured']).set_index('datetime')['measured'].resample('h').mean() if not load_df.empty and 'measured' in load_df.columns else pd.Series(dtype=float)
        wind_h = wind_df.dropna(subset=['realtime']).groupby('datetime')['realtime'].sum().resample('h').mean() if not wind_df.empty and 'realtime' in wind_df.columns else pd.Series(dtype=float)
        solar_h = solar_df.dropna(subset=['realtime']).groupby('datetime')['realtime'].sum().resample('h').mean() if not solar_df.empty and 'realtime' in solar_df.columns else pd.Series(dtype=float)

        # Création d'une ligne de temps unique (Fusion des index)
        all_hours = sorted(set(load_h.index) | set(wind_h.index) | set(solar_h.index))
        load_max_val = load_h.max() if not load_h.empty else LOAD_MAX_MW
        results = []
        
        # Pour chaque heure, on extrait les valeurs et on calcule le score global
        for h in all_hours:
            l = load_h.get(h, 0) or 0
            w = wind_h.get(h, 0) or 0
            s = solar_h.get(h, 0) or 0
            sc, level, color, emoji = compute_score(l, w, s, load_max_val)
            results.append({
                'datetime': h, 'hour': h.hour, 'score': sc, 'level': level, 'color': color, 
                'load': l, 'wind': w, 'solar': s, 'price': estimate_price(sc), 
                'renewable_pct': min((w + s) / max(l, 1) * 100, 100)
            })
        return pd.DataFrame(results)
    except Exception:
        return pd.DataFrame()

def find_best_slot(scores_df, duration_h):
    """
    Algorithme de Fenêtre Glissante (Sliding Window Algorithm).
    Recherche le meilleur créneau continu (ex: 3 heures d'affilée) avec la meilleure moyenne écologique.
    """
    if scores_df.empty:
        return None, 0
    slots = max(1, int(np.ceil(duration_h))) # Ex: 2.5h devient 3 blocs de 1h
    n = len(scores_df)
    
    if n < slots: # Sécurité si pas assez de données
        return scores_df.iloc[0]['datetime'] if n > 0 else None, scores_df['score'].mean() if n > 0 else 0
        
    best_start, best_avg = 0, 0
    # On décale la fenêtre heure par heure et on calcule la moyenne du score sur cette fenêtre
    for i in range(n - slots + 1):
        avg = scores_df.iloc[i:i + slots]['score'].mean()
        if avg > best_avg:
            best_avg = avg     # On enregistre le nouveau record
            best_start = i     # On enregistre l'heure de départ
            
    return scores_df.iloc[best_start]['datetime'], best_avg

# ---------------------------------------------------------
# 6. GESTION DE LA SESSION STATE
# ---------------------------------------------------------
# 'session_state' permet de sauvegarder des données dynamiques entre chaque clic de l'utilisateur
if 'custom_appliances' not in st.session_state:
    st.session_state.custom_appliances = {}

def get_all_appliances():
    """ Fusionne les appareils par défaut et ceux rajoutés par l'utilisateur """
    merged = {}
    for name, info in DEFAULT_APPLIANCES.items():
        merged[name] = info
    for name, info in st.session_state.custom_appliances.items():
        merged[name] = info
    return merged

# ============================================================
# Lancement de l'extraction de toutes les données
# ============================================================
load_df, wind_df, solar_df, api_status = fetch_all_data()

def get_current_values():
    """ 
    Fouille dans les tableaux pour extraire uniquement la toute dernière ligne (Temps Réel).
    """
    cur_load, cur_wind, cur_solar = 0, 0, 0
    if not load_df.empty and 'measured' in load_df.columns:
        valid_load = load_df.dropna(subset=['measured'])
        if not valid_load.empty:
            cur_load = float(valid_load.sort_values('datetime', ascending=False).head(1)['measured'].iloc[0] or 0)
            
    if not wind_df.empty and 'realtime' in wind_df.columns:
        valid_wind = wind_df.dropna(subset=['realtime'])
        if not valid_wind.empty:
            latest = valid_wind.sort_values('datetime', ascending=False)
            dt = latest.iloc[0]['datetime']
            cur_wind = float(latest[latest['datetime'] == dt]['realtime'].sum())
            
    if not solar_df.empty and 'realtime' in solar_df.columns:
        valid_solar = solar_df.dropna(subset=['realtime'])
        if not valid_solar.empty:
            latest = valid_solar.sort_values('datetime', ascending=False)
            dt = latest.iloc[0]['datetime']
            cur_solar = float(latest[latest['datetime'] == dt]['realtime'].sum())
            
    return cur_load, cur_wind, cur_solar

# Assignation des variables globales pour être utilisées dans toute l'interface
cur_load, cur_wind, cur_solar = get_current_values()
cur_score, cur_level, cur_color, cur_emoji = compute_score(cur_load, cur_wind, cur_solar)
cur_price = estimate_price(cur_score)
hourly_scores = build_hourly_scores(load_df, wind_df, solar_df)


# ---------------------------------------------------------
# 7. INTERFACE STREAMLIT : BARRE LATÉRALE (SIDEBAR)
# ---------------------------------------------------------
with st.sidebar:
    st.title("⚡ ÉlecSmart")
    st.write("Optimisez votre consommation.")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Boutons radios pour la navigation entre les "pages"
    page = st.radio("Menu", ["Vue d'ensemble", "Prévisions 24h", "Mode Technique"], label_visibility="collapsed")
    
    st.markdown("---")
    
    # Formulaire d'ajout d'appareil personnalisé (dans un menu déroulant "expander")
    with st.expander("Gérer mes appareils"):
        new_name = st.text_input("Nom", placeholder="Ex: Four")
        new_kwh = st.number_input("Conso. (kWh)", 0.1, 50.0, 2.0)
        new_dur = st.number_input("Durée (h)", 0.5, 12.0, 1.5, step=0.5)
        
        if st.button("Ajouter", use_container_width=True):
            if new_name.strip():
                # Enregistrement dans la mémoire de session
                st.session_state.custom_appliances[new_name.strip()] = {"kwh": new_kwh, "duration_h": new_dur, "icon": "📦"}
                st.rerun() # Rafraîchit l'interface pour afficher le nouvel appareil

        # Boucle d'affichage et de suppression des appareils ajoutés
        if st.session_state.custom_appliances:
            st.write("Vos ajouts :")
            for name in list(st.session_state.custom_appliances.keys()):
                col1, col2 = st.columns([4, 1])
                col1.caption(f"{name}")
                if col2.button("×", key=f"del_{name}"):
                    del st.session_state.custom_appliances[name]
                    st.rerun()

    st.markdown("---")
    
    # Témoin lumineux pour savoir si on est connecté à Elia ou en Simulation locale
    all_ok = all(s["ok"] for s in api_status.values())
    st.caption(f"Status API : {'Connecté ✅' if all_ok else 'Hors-ligne (Simulé) 🟡'}")


# ---------------------------------------------------------
# 8. INTERFACE : PAGE 1 (VUE D'ENSEMBLE)
# ---------------------------------------------------------
if page == "Vue d'ensemble":
    st.header("Aperçu du réseau")
    st.markdown("Basé sur les données en temps réel du réseau électrique belge.")
    st.markdown("<br>", unsafe_allow_html=True)

    # 3 Colonnes pour les Indicateurs (Kpis)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Statut actuel", f"{cur_emoji} {cur_level}") # Ex: 🟢 Favorable
        
    with col2:
        st.metric("Prix estimé", f"{cur_price:.2f} €/kWh")
        
    with col3:
        # Calcul du pourcentage Renouvelable affiché dans la Jauge CSS Custom
        renewable_pct = min((cur_wind + cur_solar) / max(cur_load, 1) * 100, 100)
        st.metric("Énergie renouvelable", f"{renewable_pct:.0f} %")
        st.markdown(f'<div class="mix-bar"><div class="mix-renewable" style="width:{renewable_pct:.0f}%"></div><div class="mix-fossil"></div></div>', unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.subheader("Vos appareils", anchor=False)
    st.write("Recommandations d'utilisation selon la charge actuelle du réseau.")

    # Affichage des encarts pour chaque appareil sous forme de Grille
    all_appliances = get_all_appliances()
    best_score_overall = hourly_scores['score'].max() if not hourly_scores.empty else cur_score
    best_price = estimate_price(best_score_overall)

    cols = st.columns(3)
    for i, (name, info) in enumerate(all_appliances.items()):
        # Utilise le modulo (% 3) pour répartir les boites sur 3 colonnes à l'infini
        with cols[i % 3].container(border=True):
            st.markdown(f"**{info['icon']} {name}**")
            
            # Calcul du coût "Maintenant" vs "Meilleure heure"
            kwh = info['kwh']
            cost_now = kwh * cur_price
            cost_best = kwh * best_price
            
            # Appel à l'algorithme "Fenêtre glissante" pour trouver le moment parfait
            best_dt, _ = find_best_slot(hourly_scores, info['duration_h'])
            best_hour = local_hour(best_dt) if best_dt is not None else "--" # heure belge (gère été/hiver)
            
            st.write(f"Coût immédiat : **{cost_now:.2f} €**")
            st.caption(f"Idéal vers {best_hour}h ({cost_best:.2f} €)")


# ---------------------------------------------------------
# 9. INTERFACE : PAGE 2 (PRÉVISIONS 24H)
# ---------------------------------------------------------
elif page == "Prévisions 24h":
    st.header("Évolution sur 24 heures")
    st.write("Planifiez votre consommation pour profiter des heures les plus favorables.")
    st.markdown("<br>", unsafe_allow_html=True)

    if hourly_scores.empty:
        st.info("Données insuffisantes pour générer les prévisions.")
    else:
        # Graphique des aires natif de Streamlit (Plus performant que Plotly)
        chart_data = hourly_scores[['datetime', 'score']].copy()
        chart_data.set_index('datetime', inplace=True)
        idx = pd.DatetimeIndex(chart_data.index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        chart_data.index = idx.tz_convert("Europe/Brussels").tz_localize(None) # Heure belge (été/hiver)
        
        st.area_chart(chart_data['score'], color="#059669")
        st.caption("Plus le score est proche de 1, plus la période est favorable (prix bas, énergie verte).")
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("Détail des recommandations", anchor=False)
        
        # Tableau détaillé des recommandations (Bout-en-bout algorithmique)
        all_appliances = get_all_appliances()
        recs = []
        for name, info in all_appliances.items():
            best_dt, best_avg = find_best_slot(hourly_scores, info['duration_h'])
            best_price_slot = estimate_price(best_avg)
            worst_avg = hourly_scores['score'].min()
            saving = info['kwh'] * (estimate_price(worst_avg) - best_price_slot) # Calcul du gain en Euros
            
            if best_dt is not None:
                h = local_hour(best_dt)
                end_h = (h + int(np.ceil(info['duration_h']))) % 24
                recs.append({
                    "Appareil": name, 
                    "Plage recommandée": f"{h:02d}h00 - {end_h:02d}h00", 
                    "Coût estimé": f"{info['kwh'] * best_price_slot:.2f} €", 
                    "Économie vs pire créneau": f"{saving:.2f} €"
                })
        
        # Génération du tableau interactif
        if recs:
            st.dataframe(pd.DataFrame(recs), use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# 10. INTERFACE : PAGE 3 (MODE TECHNIQUE & MACHINE LEARNING)
# ---------------------------------------------------------
elif page == "Mode Technique":
    st.header("Données brutes et Algorithmes")
    st.write("Transparence sur la provenance des données et les calculs de prévision.")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    
    with col1:
        # Monitoring de la santé des APIs (idéal pour déboguer)
        st.subheader("Statut des APIs Elia", anchor=False)
        status_df = pd.DataFrame([
            {"Dataset": k, "Statut": "✅ OK" if v["ok"] else "❌ Échec", "Latence (ms)": v["ms"], "Lignes récupérées": v["rows"]}
            for k, v in api_status.items()
        ])
        st.dataframe(status_df, hide_index=True, use_container_width=True)

    with col2:
        # Affichage du pseudo-code de la formule de scoring
        st.subheader("Algorithme de Scoring", anchor=False)
        with st.container(border=True):
            st.code(f"""# Valeurs instantanées
charge_reseau = {cur_load:,.0f} MW
production_renouvelable = {cur_wind + cur_solar:,.0f} MW

# Calculs Mathématiques
ratio_renouvelable = min(production / charge, 1.0)
ratio_charge = max(0, 1 - (charge / {LOAD_MAX_MW}))

# Score final pondéré (0 à 1)
score = (ratio_renouvelable * 0.6) + (ratio_charge * 0.4)
      = {cur_score:.4f}
""", language="python")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Modèle de prévision ARIMA", anchor=False)
    
    # Exécution du modèle de Machine Learning ARIMA si la librairie statsmodels est présente
    if ARIMA_AVAILABLE and not load_df.empty and 'measured' in load_df.columns:
        with st.spinner("Entraînement du modèle en cours..."): # Animation de chargement
            try:
                # Préparation des données (série temporelle)
                load_hourly = load_df.set_index('datetime')['measured'].sort_index().resample('h').mean().dropna()
                
                # Le modèle nécessite au minimum 48 heures de données pour détecter un pattern
                if len(load_hourly) >= 48:
                    train, test = load_hourly[:-24], load_hourly[-24:] # Découpage: Passé vs Futur
                    
                    # Entraînement du modèle statistique ARIMA(5,1,0)
                    model = ARIMA(train, order=(5, 1, 0))
                    fit = model.fit()
                    
                    # Génération de 24 heures de prévisions
                    forecast = fit.get_forecast(steps=24)
                    pred = forecast.predicted_mean
                    
                    # Calcul de la précision de l'IA (Moyenne Absolue des Erreurs en Pourcentage - MAPE)
                    mape = np.mean(np.abs((test.values[:len(pred)] - pred.values[:len(test)]) / test.values[:len(pred)])) * 100
                    
                    st.success(f"Modèle ARIMA(5,1,0) entraîné avec succès. Marge d'erreur moyenne absolue (MAPE) : {mape:.2f}%")
                    
                    # Traçage du graphique comparatif : Vérité Terrain VS Prévision IA
                    chart_data = pd.DataFrame({
                        "Historique récent": train[-24:],
                        "Valeurs réelles (Test)": test,
                        "Prévision ARIMA": pred
                    })
                    st.line_chart(chart_data)
                else:
                    st.warning("Pas assez de données horaires pour entraîner le modèle (minimum 48 heures requises).")
            except Exception as e:
                st.error(f"Erreur lors de l'entraînement du modèle : {e}")
    else:
        st.info("La bibliothèque statsmodels n'est pas installée, l'entraînement ARIMA est ignoré.")
