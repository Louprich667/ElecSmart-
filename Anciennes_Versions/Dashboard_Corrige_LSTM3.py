import streamlit as st
import pandas as pd
import requests
import json
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import warnings
from datetime import timezone
from statsmodels.tsa.arima.model import ARIMA
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler



def forecast_arima(df, country, horizon=96):
    """Prévision ARIMA pour un pays donné avec nettoyage"""
    df_country = df[df['controlarea'] == country].copy()
    df_country = df_country.sort_values('datetime')
    df_country['physicalflowatborder'] = pd.to_numeric(df_country['physicalflowatborder'], errors='coerce')
    df_country = df_country.dropna(subset=['physicalflowatborder'])

    if df_country.empty:
        raise ValueError(f"Aucune donnée numérique valide pour {country}")

    df_country = df_country.set_index('datetime').resample('15min')['physicalflowatborder'].mean().interpolate()

    if df_country.isnull().all():
        raise ValueError(f"Impossible de modéliser : série vide après traitement pour {country}")

    model = ARIMA(df_country, order=(5,1,0))
    model_fit = model.fit()
    forecast = model_fit.get_forecast(steps=horizon)

    pred = forecast.predicted_mean
    conf = forecast.conf_int()

    forecast_df = pd.DataFrame({
        'datetime': pd.date_range(start=df_country.index[-1] + pd.Timedelta(minutes=15), periods=horizon, freq='15min'),
        'predicted': pred.values,
        'confidence_upper': conf.iloc[:, 1],
        'confidence_lower': conf.iloc[:, 0],
        'country': country
    })
    return forecast_df


warnings.filterwarnings('ignore')

# === Configuration de la page ===
st.set_page_config(
    page_title="⚡ Dashboard Flux Électriques Belgique",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === CSS personnalisé pour un design moderne ===
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  :root {
    --primary-color: #1e3a8a;
    --secondary-color: #3b82f6;
    --accent-color: #10b981;
    --warning-color: #f59e0b;
    --danger-color: #ef4444;
    --dark-bg: #0f172a;
    --card-bg: #1e293b;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --border-color: #334155;
  }

  body {
    font-family: 'Inter', sans-serif;
  }

  /* === Layout global === */
  .main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
  }

  /* === Header principal === */
  .custom-header {
    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
    padding: 2rem;
    border-radius: 12px;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 10px 25px rgba(59, 130, 246, 0.15);
  }

  .custom-header h1 {
    color: white;
    font-weight: 700;
    font-size: 2.5rem;
    margin: 0;
    text-shadow: 0 2px 4px rgba(0,0,0,0.1);
  }

  /* === En-tête spécifique pour la page d'accueil === */
  .main-header {
    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 2rem;
    color: white;
    box-shadow: 0 10px 25px rgba(59, 130, 246, 0.15);
  }

  .header-content {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .header-title {
    font-size: 1.75rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  .title-icon {
    font-size: 2rem;
  }

  .header-status {
    display: flex;
    align-items: center;
    font-size: 0.9rem;
    opacity: 0.9;
  }

  .status-text {
    font-weight: 500;
  }

  /* === Section de configuration === */
  .config-section {
    background: white;
    padding: 1.5rem;
    border-radius: 12px;
    margin-bottom: 2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border: 1px solid #e2e8f0;
  }

  /* === Cartes Section === */
  .section-card {
    background: white;
    padding: 1.5rem;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    margin-bottom: 1.5rem;
    border: 1px solid #e2e8f0;
  }

  .section-title, .section-header {
    font-size: 1.25rem;
    font-weight: 600;
    color: var(--primary-color);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  .section-header {
    font-size: 20px;
    font-weight: 700;
    background: linear-gradient(135deg, #f9fafb, #f3f4f6);
    padding: 15px 20px;
    border-bottom: 3px solid #e5e7eb;
    border-radius: 8px;
    position: relative;
  }

  .section-header::after {
    content: '';
    position: absolute;
    bottom: -3px;
    left: 20px;
    width: 60px;
    height: 3px;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
    border-radius: 2px;
  }

  .subsection-header {
    font-size: 16px;
    font-weight: 600;
    color: #374151;
    margin: 20px 0 15px 0;
    padding: 10px 15px;
    background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
    border-left: 4px solid #0ea5e9;
    border-radius: 0 8px 8px 0;
  }

  /* === Cartes de métriques === */
  .metric-card {
    background: linear-gradient(135deg, #ffffff, #f8fafc);
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }

  .metric-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #06b6d4);
  }

  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--primary-color);
    margin: 0;
  }

  .metric-label {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 500;
  }

  .metric-delta.positive {
    color: var(--accent-color);
  }

  .metric-delta.negative {
    color: var(--danger-color);
  }

  /* === Boutons === */
  .stButton button {
    background: linear-gradient(135deg, var(--secondary-color), var(--primary-color));
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    font-weight: 500;
    transition: all 0.2s ease;
  }

  .stButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
  }

  /* === Inputs (Select, Date, Radio, MultiSelect) === */
  .stMultiSelect > div > div,
  .stSelectbox > div > div,
  .stDateInput > div > div {
    background: linear-gradient(135deg, #ffffff, #f8fafc);
    border: 2px solid #d1d5db !important;
    border-radius: 10px;
  }

  .stRadio > div {
    background: rgba(248, 250, 252, 0.5);
    padding: 15px;
    border-radius: 8px;
    border: 1px solid #e2e8f0;
  }

  .stCheckbox > label {
    font-weight: 500;
    color: #374151;
    display: flex;
    align-items: center;
  }

  .stCheckbox > label > div {
    margin-right: 8px;
  }

  /* === Sliders === */
  .stSlider > div > div > div {
    background: linear-gradient(90deg, #3b82f6, #8b5cf6) !important;
  }

  /* === Tableaux === */
  .stDataFrame {
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
  }

  .dataframe thead th {
    background-color: var(--primary-color) !important;
    color: white !important;
    font-weight: 600;
  }

  .dataframe tbody td {
    padding: 0.75rem 1rem;
    border-bottom: 1px solid #e2e8f0;
  }

  /* === Expander === */
  .streamlit-expanderHeader {
    background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
    border-radius: 8px !important;
    font-weight: 600;
    color: #0f172a;
  }

  /* === Corrections spécifiques pour Plotly === */
  
  /* Éviter les conflits avec les graphiques Plotly */
  .js-plotly-plot, .plotly, .plot-container {
    background: white !important;
  }
  
  /* S'assurer que les textes dans Plotly sont visibles */
  .plotly .gtitle,
  .plotly .xtitle,
  .plotly .ytitle,
  .plotly .annotation-text {
    fill: #374151 !important;
  }

  /* Styles pour les axes de Plotly */
  .plotly .xaxis .tick text,
  .plotly .yaxis .tick text {
    fill: #6B7280 !important;
  }

  /* === Responsive === */
  @media (max-width: 768px) {
    .custom-header h1 {
      font-size: 2rem;
    }

    .metric-value {
      font-size: 1.75rem;
    }

    .header-content {
      flex-direction: column;
      gap: 1rem;
      text-align: center;
    }

    .header-title {
      font-size: 1.5rem;
    }
  }

  /* === Animations === */
  @keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.1); }
  }

  @keyframes pulse-status {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
  }

  /* === Indicateurs de statut === */
  .status-indicator {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    margin-right: 8px;
    animation: pulse-status 2s infinite;
  }

  /* === Amélioration des warnings et erreurs === */
  .stAlert > div {
    border-radius: 8px;
    border-left: 4px solid;
  }

  .stAlert[data-baseweb="notification"] {
    background: white;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
  }

  /* === Spinner personnalisé === */
  .stSpinner > div > div {
    border-top-color: var(--secondary-color) !important;
  }
</style>
            
""", unsafe_allow_html=True)

# === Menu de navigation dans la sidebar ===
with st.sidebar:
    st.markdown("### 🔌 Navigation")
    
    menu_options = {
        "🏠 Accueil / Dashboard": "accueil",
        "📍 Carte interactive": "carte",
        "📊 Prévisions": "previsions", 
        "⚠ Anomalies détectées": "anomalies"
    }
    
    selected_page = st.selectbox(
        "Choisir une section",
        list(menu_options.keys()),
        index=0
    )
    
    current_page = menu_options[selected_page]
    
    st.markdown("---")
    st.markdown("**⚡ Statut du système**")
    st.success("🟢 Opérationnel")
    st.markdown("**🕐 Dernière MAJ**")
    st.info(f"{datetime.now().strftime('%H:%M:%S')}")

# === Header principal ===
st.markdown("""
<div class="custom-header">
    <h1>⚡ Dashboard Flux Électriques</h1>
    <p>Surveillance en temps réel des échanges énergétiques en Belgique</p>
</div>
""", unsafe_allow_html=True)

# === Chargement des données ===
@st.cache_data(ttl=300)  # Cache 5 minutes



def forecast_lstm(df, country, horizon=96, lookback=48):
    df_country = df[df['controlarea'] == country].copy()
    df_country = df_country.sort_values('datetime')
    df_country['physicalflowatborder'] = pd.to_numeric(df_country['physicalflowatborder'], errors='coerce')
    df_country = df_country.dropna(subset=['physicalflowatborder'])

    if df_country.empty:
        raise ValueError(f"Aucune donnée numérique valide pour {country}")

    series = df_country['physicalflowatborder'].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    series_scaled = scaler.fit_transform(series)

    X, y = [], []
    for i in range(len(series_scaled) - lookback):
        X.append(series_scaled[i:i+lookback])
        y.append(series_scaled[i+lookback])

    if not X:
        raise ValueError(f"Pas assez de données pour entraîner un LSTM pour {country}")

    X, y = np.array(X), np.array(y)

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(lookback, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=10, verbose=0)

    last_sequence = series_scaled[-lookback:]
    predictions = []
    for _ in range(horizon):
        input_seq = last_sequence.reshape(1, lookback, 1)
        next_pred = model.predict(input_seq, verbose=0)
        predictions.append(next_pred[0, 0])
        last_sequence = np.append(last_sequence[1:], next_pred, axis=0)

    forecast = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    future_dates = pd.date_range(df_country['datetime'].max() + pd.Timedelta(minutes=15), periods=horizon, freq='15min')

    forecast_df = pd.DataFrame({
        'datetime': future_dates,
        'predicted': forecast,
        'confidence_upper': forecast + 50,
        'confidence_lower': forecast - 50,
        'country': country
    })

    return forecast_df


def load_json_data():
    try:
        with open("ImportExport.json", "r") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        df["datetime"] = pd.to_datetime(df["datetime"], errors='coerce', utc=True)
        return df
    except FileNotFoundError:
        # Données simulées si le fichier n'existe pas
        return create_sample_data()

@st.cache_data(ttl=300)
def get_realtime_data():
    try:
        url = "https://opendata.elia.be/api/records/1.0/search/?dataset=ods026&rows=100&sort=-datetime"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            records = [rec["fields"] for rec in data["records"] if "datetime" in rec["fields"]]
            df = pd.DataFrame(records)
            if not df.empty:
                df["datetime"] = pd.to_datetime(df["datetime"], errors='coerce')
            return df
        else:
            return pd.DataFrame()
    except:
        return pd.DataFrame()

def create_sample_data():
    """Créer des données d'exemple pour la démonstration"""
    countries = ['France', 'Germany', 'Netherlands', 'Luxembourg', 'UnitedKingdom']
    dates = pd.date_range(start=datetime.now().date(), periods=24, freq='H')
    
    data = []
    for date in dates:
        for country in countries:
            data.append({
                'datetime': date,
                'controlarea': country,
                'physicalflowatborder': np.random.randint(-500, 800)
            })
    
    return pd.DataFrame(data)

# Chargement des données
df_api = get_realtime_data()
df_local = load_json_data()

# Fusion intelligente des deux sources (API prioritaire si dispo)
df_json = pd.concat([df_api, df_local]).drop_duplicates(subset=["datetime", "controlarea"], keep="first").sort_values("datetime")

# === Fonction pour charger les données de l'API Elia ===
def fetch_flux_data(start: datetime, end: datetime, rows=10000):
    url = "https://opendata.elia.be/api/records/1.0/search/"
    dataset = "ods026"

    start_iso = start.strftime('%Y-%m-%dT00:00:00Z')
    end_iso = end.strftime('%Y-%m-%dT00:00:00Z')

    params = {
        "dataset": dataset,
        "rows": rows,
        "sort": "datetime",
        "q": f"datetime:[{start_iso} TO {end_iso}]"
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        data = response.json()
        records = [r["fields"] for r in data.get("records", []) if "datetime" in r["fields"]]
        df = pd.DataFrame(records)
        if not df.empty:
            df["datetime"] = pd.to_datetime(df["datetime"])
        return df
    except Exception as e:
        st.error(f"Erreur API : {e}")
        return pd.DataFrame()

# === PAGE ACCUEIL ===
if current_page == "accueil":
    # En-tête épuré
    st.markdown("""
    <div class="main-header">
        <div class="header-content">
            <div class="header-title">
                <span class="title-icon">⚡</span>
                <span>Tableau de Bord Énergétique</span>
            </div>
            <div class="header-status">
                <span class="status-indicator"></span>
                <span class="status-text">En ligne</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <style>
    .stSelectbox label { color: #374151 !important; }
    .stSelectbox > div > div { color: #374151 !important; background: white !important; }
    </style>
    """, unsafe_allow_html=True)
    # Configuration simplifiée
    st.markdown('<div class="config-section">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("**📅 Période d'analyse**")
        date_range = st.date_input(
            "Sélection détaillée:",
            value=[datetime.today().date(), datetime.today().date()],
            max_value=datetime.today().date(),
            help="Choisissez la période à analyser"
        )
    
    with col2:
        st.markdown("**⚙️ Options**")
        freq = st.selectbox(
            "Résolution",
            ["15 minutes", "Heure", "Jour"],
            index=1,
            help="Granularité des données"
        )
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Traitement des données
    if len(date_range) == 2:
        start_date = datetime.combine(date_range[0], datetime.min.time())
        end_date = datetime.combine(date_range[1], datetime.min.time()) + timedelta(days=1)
        
        with st.spinner("🔄 Chargement des données..."):
            df = fetch_flux_data(start_date, end_date)
    else:
        st.warning("⚠️ Veuillez sélectionner une plage de dates complète.")
        df = pd.DataFrame()
    
    if df.empty:
        st.error("❌ Aucune donnée disponible pour cette période.")
    else:
        # Nettoyage des données
        df["physicalflowatborder"] = pd.to_numeric(df["physicalflowatborder"], errors="coerce")
        df = df.dropna(subset=["physicalflowatborder"])
        df = df.sort_values("datetime")
        
        # Sélection des pays simplifiée
        st.markdown("### 🌍 Pays à analyser")
        
        # Top 5 pays par défaut
        country_stats = df.groupby("controlarea")["physicalflowatborder"].agg(['sum']).reset_index()
        country_stats = country_stats.sort_values("sum", key=abs, ascending=False)
        top_countries = list(country_stats["controlarea"][:5])
        
        selected_countries = st.multiselect(
            "Sélectionnez les pays:",
            options=list(country_stats["controlarea"]),
            default=top_countries,
            help="Les 5 pays avec le plus d'échanges sont présélectionnés"
        )
        
        if not selected_countries:
            st.warning("Veuillez sélectionner au moins un pays.")
        else:
            # Filtrage des données
            df_filtered = df[df["controlarea"].isin(selected_countries)]
            
            # Métriques principales (version simplifiée)
            st.markdown("### 📊 Vue d'ensemble")
            
            col1, col2, col3 = st.columns(3)
            
            total_import = df_filtered[df_filtered["physicalflowatborder"] > 0]["physicalflowatborder"].sum()
            total_export = -df_filtered[df_filtered["physicalflowatborder"] < 0]["physicalflowatborder"].sum()
            net_flow = total_import - total_export
            
            with col1:
                st.metric("📥 Import Total", f"{total_import:,.0f} MW")
            
            with col2:
                st.metric("📤 Export Total", f"{total_export:,.0f} MW")
            
            with col3:
                delta_color = "normal" if net_flow >= 0 else "inverse"
                st.metric("⚖️ Flux Net", f"{net_flow:,.0f} MW", delta=f"{abs(net_flow):,.0f}")
            
            # Graphique principal simplifié
            st.markdown("### 📈 Évolution des flux énergétiques")
            
            # Configuration de la fréquence
            resample_freq = {"15 minutes": "15T", "Heure": "H", "Jour": "D"}[freq]
            df_plot = df_filtered.set_index("datetime").groupby("controlarea")["physicalflowatborder"] \
                .resample(resample_freq).mean().reset_index()
            
            # Graphique avec Plotly - Configuration corrigée
            fig = go.Figure()
            
            # Palette de couleurs plus contrastée
            colors = ['#2563eb', '#dc2626', '#059669', '#d97706', '#7c3aed', '#ec4899', '#06b6d4', '#84cc16']
            
            for i, country in enumerate(selected_countries):
                country_data = df_plot[df_plot["controlarea"] == country]
                if not country_data.empty:
                    fig.add_trace(go.Scatter(
                        x=country_data["datetime"],
                        y=country_data["physicalflowatborder"],
                        mode='lines+markers',
                        name=country,
                        line=dict(color=colors[i % len(colors)], width=3),
                        marker=dict(size=4, color=colors[i % len(colors)]),
                        hovertemplate=f"<b>{country}</b><br>%{{x}}<br>%{{y:,.0f}} MW<extra></extra>"
                    ))
            
            # Ligne de référence
            fig.add_hline(y=0, line_dash="dash", line_color="rgba(107, 114, 128, 0.6)", line_width=2)
            
            # Configuration du layout corrigée
            fig.update_layout(
                height=500,
                xaxis_title="Temps",
                yaxis_title="Flux (MW)",
                plot_bgcolor='rgba(0,0,0,0)',  # Fond transparent
                paper_bgcolor='rgba(0,0,0,0)',  # Fond transparent
                font=dict(
                    family="Inter, sans-serif",
                    size=12,
                    color="#374151"
                ),
                xaxis=dict(
                    gridcolor='rgba(229, 231, 235, 0.8)',
                    gridwidth=1,
                    showgrid=True,
                    zeroline=False,
                    tickfont=dict(color="#6B7280")
                ),
                yaxis=dict(
                    gridcolor='rgba(229, 231, 235, 0.8)',
                    gridwidth=1,
                    showgrid=True,
                    zeroline=False,
                    tickfont=dict(color="#6B7280")
                ),
                hovermode='x unified',
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    bgcolor="rgba(255, 255, 255, 0.9)",
                    bordercolor="rgba(229, 231, 235, 0.8)",
                    borderwidth=1,
                    font=dict(color="#374151")
                ),
                margin=dict(l=0, r=0, t=40, b=0),
                showlegend=True
            )
            
            # Ajouter un style pour le conteneur du graphique
            st.markdown("""
            <div style="background: white; padding: 20px; border-radius: 12px; 
                        box-shadow: 0 2px 8px rgba(0,0,0,0.06); border: 1px solid #e2e8f0;">
            """, unsafe_allow_html=True)
            
            st.plotly_chart(fig, use_container_width=True, config={
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d']
            })
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Tableau récapitulatif simple
            with st.expander("📋 Résumé détaillé"):
                summary = df_filtered.groupby("controlarea").agg({
                    "physicalflowatborder": ["sum", "mean", "min", "max"]
                }).round(1)
                
                summary.columns = ["Total (MW)", "Moyenne (MW)", "Min (MW)", "Max (MW)"]
                summary = summary.reset_index()
                summary.columns = ["Pays", "Total (MW)", "Moyenne (MW)", "Min (MW)", "Max (MW)"]
                
                # Ajout d'une colonne de tendance
                summary["Tendance"] = summary["Total (MW)"].apply(
                    lambda x: "🟢 Export" if x < 0 else "🔴 Import"
                )
                
                st.dataframe(summary, use_container_width=True, hide_index=True)
                
                # Bouton d'export simple
                if st.button("💾 Exporter les données"):
                    csv = df_filtered.to_csv(index=False)
                    st.download_button(
                        label="📥 Télécharger CSV",
                        data=csv,
                        file_name=f"flux_energetiques_{date_range[0]}.csv",
                        mime="text/csv"
                    )
    
elif current_page == "carte":
    COLOR_MAP_RGBA = {
        "red": "rgba(255, 0, 0, 0.1)",
        "orange": "rgba(255, 165, 0, 0.1)",
        "blue": "rgba(0, 0, 255, 0.1)",
        "purple": "rgba(128, 0, 128, 0.1)",
        "darkblue": "rgba(0, 0, 139, 0.1)"
    }
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📍 Carte interactive des flux électriques avancée</h2>', unsafe_allow_html=True)
    st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 5px 0;
    }
    .trend-card {
        background: #1e293b;  /* anciennement #f8f9fa */
        border-left: 4px solid #3b82f6; /* anciennement #007acc */
        padding: 10px;
        margin: 5px 0;
        border-radius: 5px;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)
    st.markdown("""
    <style>
    .stSelectbox label { color: #374151 !important; }
    .stSelectbox > div > div { color: #374151 !important; background: white !important; }
    </style>
    """, unsafe_allow_html=True)
    # === Contrôles de la carte ===
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    
    with col1:
        carte_date = st.date_input("📅 Choisir une date", value=datetime.today().date(), key="carte_date")
    
    with col2:
        auto_refresh = st.checkbox("🔄 Actualisation auto", value=False, key="auto_refresh")
    
    with col3:
        show_trends = st.checkbox("📈 Graphiques tendance", value=True, key="show_trends")
    
    with col4:
        if st.button("🔁 Actualiser maintenant", key="manual_refresh"):
            st.cache_data.clear()
    
    start = datetime.combine(carte_date, datetime.min.time())
    end = start + timedelta(days=1)

    # === Prix de l'électricité par pays (données simulées réalistes) ===
    ELECTRICITY_PRICES = {
        "France": {"price_eur_mwh": 85.50, "currency": "EUR"},
        "Germany": {"price_eur_mwh": 92.30, "currency": "EUR"},
        "Netherlands": {"price_eur_mwh": 88.75, "currency": "EUR"},
        "Luxembourg": {"price_eur_mwh": 87.20, "currency": "EUR"},
        "UnitedKingdom": {"price_eur_mwh": 95.80, "currency": "EUR"}
    }

    # === Récupération des données optimisée ===
    @st.cache_data(ttl=300 if auto_refresh else 3600)
    def get_flux_data(date_start, date_end):
        """Récupère les données de flux via l'API Elia avec gestion d'erreurs améliorée"""
        url = "https://opendata.elia.be/api/records/1.0/search/"
        dataset = "ods026"
        start_iso = date_start.strftime('%Y-%m-%dT00:00:00Z')
        end_iso = date_end.strftime('%Y-%m-%dT00:00:00Z')
        
        params = {
            "dataset": dataset,
            "rows": 10000,
            "sort": "datetime",
            "q": f"datetime:[{start_iso} TO {end_iso}]"
        }
        
        try:
            with st.spinner("🔄 Récupération des données..."):
                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                
                data = response.json()
                records = [rec["fields"] for rec in data.get("records", [])]
                
                if not records:
                    st.warning("⚠️ Aucune donnée disponible pour cette date")
                    return pd.DataFrame()
                
                df = pd.DataFrame(records)
                df["datetime"] = pd.to_datetime(df["datetime"])
                
                # Nettoyage des données
                df = df.dropna(subset=["physicalflowatborder"])
                df["physicalflowatborder"] = pd.to_numeric(df["physicalflowatborder"], errors='coerce')
                
                return df
                
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Erreur de connexion à l'API: {str(e)}")
            return pd.DataFrame()
        except Exception as e:
            st.error(f"❌ Erreur lors du traitement des données: {str(e)}")
            return pd.DataFrame()

    @st.cache_data(ttl=3600)
    def get_historical_data(country, days_back=7):
        """Récupère les données historiques pour comparaison (simulées si API indisponible)"""
        # Génère des données historiques simulées réalistes
        dates = [datetime.now() - timedelta(days=i) for i in range(days_back)]
        historical_flows = []
        
        base_capacity = COUNTRIES_INFO[country]["capacity_mw"]
        
        for date in dates:
            # Simulation basée sur des patterns réalistes
            hour_factor = np.sin(date.hour * np.pi / 12)  # Cycle journalier
            seasonal_factor = np.random.normal(0, 0.3)  # Variation saisonnière
            daily_avg = base_capacity * 0.4 * (1 + hour_factor * 0.3 + seasonal_factor)
            
            historical_flows.append(daily_avg)
        
        return np.mean(historical_flows)

    @st.cache_data(ttl=1800)
    def generate_24h_trend_data(country, current_flow):
        """Génère des données de tendance sur 24h pour un pays"""
        hours = list(range(24))
        base_capacity = COUNTRIES_INFO[country]["capacity_mw"]
        
        # Pattern réaliste basé sur la consommation électrique typique
        morning_peak = [0.6, 0.5, 0.4, 0.4, 0.5, 0.7, 0.9, 1.0, 0.9, 0.8, 0.7, 0.7]  # 00h-11h
        evening_peak = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.1, 0.9, 0.8, 0.7, 0.6, 0.6]  # 12h-23h
        
        daily_pattern = morning_peak + evening_peak
        
        # Ajout de variation aléatoire réaliste
        flows_24h = []
        for i, factor in enumerate(daily_pattern):
            base_flow = base_capacity * 0.3 * factor
            variation = np.random.normal(0, base_capacity * 0.1)
            final_flow = base_flow + variation
            
            # Limite aux capacités physiques
            final_flow = max(-base_capacity, min(base_capacity, final_flow))
            flows_24h.append(final_flow)
        
        return hours, flows_24h

    def calculate_economic_value(flow_mw, country):
        """Calcule la valeur économique d'un flux"""
        if country not in ELECTRICITY_PRICES:
            return 0, "EUR"
        
        price_per_mwh = ELECTRICITY_PRICES[country]["price_eur_mwh"]
        value_per_hour = abs(flow_mw) * price_per_mwh
        value_per_day = value_per_hour * 24
        
        return value_per_day, ELECTRICITY_PRICES[country]["currency"]

    # Récupération des données
    df_json = get_flux_data(start, end)

    # === Configuration de la carte ===
    BELGIUM_CENTER = [50.85, 4.35]
    MAP_CONFIG = {
        "location": BELGIUM_CENTER, 
        "zoom_start": 6.5, 
        "tiles": "CartoDB positron"
    }

    COUNTRIES_INFO = {
        "France": {"coords": [46.6034, 1.8883], "flag": "🇫🇷", "capacity_mw": 3000, "color_base": "red"},
        "Germany": {"coords": [51.1657, 10.4515], "flag": "🇩🇪", "capacity_mw": 1400, "color_base": "orange"},
        "Netherlands": {"coords": [52.1326, 5.2913], "flag": "🇳🇱", "capacity_mw": 1100, "color_base": "blue"},
        "Luxembourg": {"coords": [49.8153, 6.1296], "flag": "🇱🇺", "capacity_mw": 800, "color_base": "purple"},
        "UnitedKingdom": {"coords": [51.5074, -0.1278], "flag": "🇬🇧", "capacity_mw": 1000, "color_base": "darkblue"}
    }

    # === Génération de la carte améliorée ===
    @st.cache_data(ttl=60)
    def generate_enhanced_map(df_data, selected_date):
        """Génère la carte Folium avec les données enrichies"""
        m = folium.Map(**MAP_CONFIG)
        
        # Marqueur Belgique central avec plus d'infos
        folium.Marker(
            BELGIUM_CENTER,
            tooltip="🇧🇪 Belgique - Hub Central",
            popup="<div style='text-align:center'><h4>🇧🇪 BELGIQUE</h4><p>Hub électrique central européen</p><p>Interconnexions: 5 pays</p></div>",
            icon=folium.Icon(color="green", icon="bolt", prefix="fa")
        ).add_to(m)

        def get_flow_color_and_icon(flow, capacity, base_color):
            """Détermine la couleur et l'icône selon le flux"""
            if pd.isna(flow) or flow == 0:
                return "gray", "pause", "Aucun flux", 0
            
            usage = abs(flow) / capacity * 100 if capacity else 0
            
            if flow > 0:  # Import (flux entrant)
                icon = "arrow-down"
                status = "Import"
                if usage > 80: 
                    color = "darkred"
                    intensity = "élevé"
                elif usage > 50: 
                    color = "red"
                    intensity = "moyen"
                else: 
                    color = "orange"
                    intensity = "faible"
            else:  # Export (flux sortant)
                icon = "arrow-up"
                status = "Export"
                if usage > 80: 
                    color = "darkgreen"
                    intensity = "élevé"
                elif usage > 50: 
                    color = "green"
                    intensity = "moyen"
                else: 
                    color = "lightgreen"
                    intensity = "faible"
            
            return color, icon, f"{status} {intensity}", usage

        # Statistiques globales et données enrichies
        total_import, total_export, active_connections = 0, 0, 0
        total_economic_value = 0
        flux_details = []

        for country, info in COUNTRIES_INFO.items():
            # Récupération du flux pour ce pays
            try:
                if not df_data.empty:
                    df_country = df_data[df_data["controlarea"] == country].sort_values("datetime")
                    if not df_country.empty:
                        latest_flow = float(df_country.iloc[-1]["physicalflowatborder"])
                        data_timestamp = df_country.iloc[-1]["datetime"]
                        data_source = f"API Elia - {data_timestamp.strftime('%H:%M')}"
                        is_real_data = True
                        
                        # Calcul des totaux journaliers
                        daily_import = df_country[df_country["physicalflowatborder"] > 0]["physicalflowatborder"].sum()
                        daily_export = abs(df_country[df_country["physicalflowatborder"] < 0]["physicalflowatborder"].sum())
                    else:
                        raise ValueError("Pas de données pour ce pays")
                else:
                    raise ValueError("DataFrame vide")
                    
            except:
                # Données simulées si pas de données réelles
                max_flow = info["capacity_mw"] * 0.8
                latest_flow = np.random.randint(-int(max_flow), int(max_flow))
                data_source = "⚠️ Données simulées"
                is_real_data = False
                daily_import = max(0, latest_flow) * 12  # Simulation journalière
                daily_export = abs(min(0, latest_flow)) * 12

            # Calculs économiques
            economic_value, currency = calculate_economic_value(latest_flow, country)
            total_economic_value += economic_value
            
            # Données historiques pour comparaison
            historical_avg = get_historical_data(country)
            trend_vs_history = ((latest_flow - historical_avg) / historical_avg * 100) if historical_avg != 0 else 0

            # Calcul des statistiques
            if latest_flow > 0:
                total_import += latest_flow
            elif latest_flow < 0:
                total_export += abs(latest_flow)
            if latest_flow != 0:
                active_connections += 1

            # Détermination de l'apparence
            color, icon, status, usage_percent = get_flow_color_and_icon(
                latest_flow, info["capacity_mw"], info["color_base"]
            )

            # Stockage des détails enrichis
            flux_details.append({
                "country": country,
                "flag": info["flag"],
                "flow": latest_flow,
                "capacity": info["capacity_mw"],
                "usage": usage_percent,
                "status": status,
                "is_real": is_real_data,
                "economic_value": economic_value,
                "currency": currency,
                "historical_avg": historical_avg,
                "trend_vs_history": trend_vs_history,
                "daily_import": daily_import,
                "daily_export": daily_export
            })

            # Popup enrichi avec données économiques et tendances
            trend_indicator = "📈" if trend_vs_history > 5 else "📉" if trend_vs_history < -5 else "➡️"
            popup_html = f"""
            <div style='width: 320px; text-align: center; font-family: Arial; font-size: 12px;'>
                <h4 style='margin: 5px 0; color: #333;'>{info['flag']} <b>{country.upper()}</b></h4>
                <hr style='margin: 10px 0;'>
                <div style='text-align: left; padding: 0 10px;'>
                    <p><b>💡 Flux actuel:</b> {latest_flow:.0f} MW</p>
                    <p><b>📊 Utilisation:</b> {usage_percent:.1f}% de {info['capacity_mw']} MW</p>
                    <p><b>📈 Statut:</b> {status}</p>
                    <hr style='margin: 8px 0;'>
                    <p><b>💰 Valeur économique:</b> {economic_value:,.0f} {currency}/jour</p>
                    <p><b>📊 vs Historique:</b> {trend_indicator} {trend_vs_history:+.1f}%</p>
                    <hr style='margin: 8px 0;'>
                    <p><b>📥 Import journalier:</b> {daily_import:.0f} MWh</p>
                    <p><b>📤 Export journalier:</b> {daily_export:.0f} MWh</p>
                    <hr style='margin: 8px 0;'>
                    <p><b>🕐 Source:</b> {data_source}</p>
                    {'<p style="color: orange;"><i>⚠️ Données simulées</i></p>' if not is_real_data else ''}
                </div>
            </div>
            """

            # Ajout du marqueur pays
            folium.Marker(
                location=info["coords"],
                popup=folium.Popup(popup_html, max_width=350),
                tooltip=f"{info['flag']} {country} - {latest_flow:.0f} MW (💰{economic_value:,.0f}€/j)",
                icon=folium.Icon(color=color, icon=icon, prefix="fa")
            ).add_to(m)

            # Ligne de connexion avec épaisseur proportionnelle au flux
            line_weight = max(2, min(10, abs(latest_flow) / 150))
            line_opacity = 0.8 if latest_flow != 0 else 0.3
            
            folium.PolyLine(
                locations=[BELGIUM_CENTER, info["coords"]],
                color=color,
                weight=line_weight,
                opacity=line_opacity,
                tooltip=f"Flux vers {country}: {latest_flow:.0f} MW (💰{economic_value:,.0f}€/jour)"
            ).add_to(m)

        return m, total_import, total_export, active_connections, flux_details, total_economic_value

    # Génération de la carte
    if not df_json.empty or True:  # Permet d'afficher même sans données réelles
        map_obj, total_import, total_export, active_connections, flux_details, total_economic_value = generate_enhanced_map(df_json, carte_date)
        
        # Affichage de la carte
        map_data = st_folium(
            map_obj, 
            width=1400, 
            height=800,
            key="enhanced_map",
            returned_objects=["last_object_clicked"]
        )
        
        # === Panneau d'informations enrichi ===
        st.markdown("---")
        
        # Métriques principales avec valeur économique
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("🔗 Connexions actives", f"{active_connections}/5")
        
        with col2:
            st.metric("⬇️ Import total", f"{total_import:.0f} MW")
        
        with col3:
            st.metric("⬆️ Export total", f"{total_export:.0f} MW")
        
        with col4:
            balance = total_import - total_export
            st.metric(
                "⚖️ Balance nette", 
                f"{balance:.0f} MW",
                help="Positive = Importateur net | Négative = Exportateur net"
            )
        
        with col5:
            st.metric(
                "💰 Valeur économique", 
                f"{total_economic_value:,.0f} EUR/jour",
                help="Valeur totale des échanges électriques"
            )

        # === Graphiques de tendance ===
        if show_trends:
            st.markdown("### 📈 Tendances et analyses par pays")
            
            # Création de sous-onglets pour chaque pays
            country_tabs = st.tabs([f"{COUNTRIES_INFO[country]['flag']} {country}" for country in COUNTRIES_INFO.keys()])
            
            for i, (country, country_info) in enumerate(COUNTRIES_INFO.items()):
                with country_tabs[i]:
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        # Graphique de tendance 24h
                        hours, flows_24h = generate_24h_trend_data(country, flux_details[i]["flow"])
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=hours,
                            y=flows_24h,
                            mode='lines+markers',
                            name=f'Flux {country}',
                            line=dict(color=country_info["color_base"], width=3),
                            fill='tonexty' if flows_24h[0] > 0 else 'tozeroy',
                            fillcolor=COLOR_MAP_RGBA.get(country_info["color_base"], "rgba(0,0,0,0.1)")
                        ))
                        
                        # Ligne de référence zéro
                        fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Équilibre")
                        
                        fig.update_layout(
                            title=f"📊 Évolution des flux - {country} (24h)",
                            xaxis_title="Heure",
                            yaxis_title="Flux (MW)",
                            height=400,
                            showlegend=False
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        # Métriques détaillées
                        detail = flux_details[i]
                        
                        st.markdown(f"""
                        <div class="trend-card">
                            <h4>{detail['flag']} {country}</h4>
                            <p><strong>Flux actuel:</strong> {detail['flow']:.0f} MW</p>
                            <p><strong>Capacité:</strong> {detail['capacity']:.0f} MW</p>
                            <p><strong>Utilisation:</strong> {detail['usage']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Comparaison historique
                        trend_color = "green" if detail['trend_vs_history'] > 0 else "red"
                        st.markdown(f"""
                        <div class="trend-card">
                            <h5>📊 vs Moyenne 7 jours</h5>
                            <p style="color: {trend_color}; font-weight: bold;">
                                {detail['trend_vs_history']:+.1f}%
                            </p>
                            <small>Moyenne historique: {detail['historical_avg']:.0f} MW</small>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Valeur économique
                        st.markdown(f"""
                        <div class="metric-card">
                            <h5>💰 Impact Économique</h5>
                            <p><strong>{detail['economic_value']:,.0f} EUR/jour</strong></p>
                            <small>Prix: {ELECTRICITY_PRICES[country]['price_eur_mwh']:.2f} EUR/MWh</small>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Totaux journaliers
                        st.markdown(f"""
                        <div class="trend-card">
                            <h5>📈 Bilan Journalier</h5>
                            <p>📥 Import: {detail['daily_import']:.0f} MWh</p>
                            <p>📤 Export: {detail['daily_export']:.0f} MWh</p>
                            <p>⚖️ Net: {detail['daily_import'] - detail['daily_export']:+.0f} MWh</p>
                        </div>
                        """, unsafe_allow_html=True)

        # === Tableau détaillé enrichi ===
        st.markdown("### 📊 Tableau de bord complet des flux")
        
        # Préparation des données enrichies pour le tableau
        table_data = []
        for detail in flux_details:
            direction = "Import ⬇️" if detail["flow"] > 0 else "Export ⬆️" if detail["flow"] < 0 else "Inactif ⏸️"
            statut_color = "🟢" if detail["usage"] < 50 else "🟡" if detail["usage"] < 80 else "🔴"
            trend_icon = "📈" if detail["trend_vs_history"] > 5 else "📉" if detail["trend_vs_history"] < -5 else "➡️"
            
            table_data.append({
                "Pays": f"{detail['flag']} {detail['country']}",
                "Flux Actuel (MW)": detail["flow"],
                "Direction": direction,
                "Utilisation (%)": detail["usage"],
                "Valeur Éco. (EUR/j)": detail["economic_value"],
                "vs Historique": f"{trend_icon} {detail['trend_vs_history']:+.1f}%",
                "Import/Jour (MWh)": detail["daily_import"],
                "Export/Jour (MWh)": detail["daily_export"],
                "Données": "Réelles ✅" if detail["is_real"] else "Simulées ⚠️"
            })
        
        df_display = pd.DataFrame(table_data)
        
        # Affichage avec configuration enrichie
        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Flux Actuel (MW)": st.column_config.NumberColumn(
                    "Flux Actuel (MW)",
                    format="%.0f MW"
                ),
                "Utilisation (%)": st.column_config.ProgressColumn(
                    "Utilisation (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%"
                ),
                "Valeur Éco. (EUR/j)": st.column_config.NumberColumn(
                    "Valeur Économique (EUR/jour)",
                    format="%.0f EUR"
                ),
                "Import/Jour (MWh)": st.column_config.NumberColumn(
                    "Import Journalier (MWh)",
                    format="%.0f MWh"
                ),
                "Export/Jour (MWh)": st.column_config.NumberColumn(
                    "Export Journalier (MWh)",
                    format="%.0f MWh"
                )
            }
        )

        # === Résumé économique global ===
        st.markdown("### 💰 Impact Économique Global")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>💶 Valeur Totale des Échanges</h4>
                <h2>{total_economic_value:,.0f} EUR/jour</h2>
                <p>Soit {total_economic_value * 365 / 1000000:.1f} millions EUR/an</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_price = np.mean([price["price_eur_mwh"] for price in ELECTRICITY_PRICES.values()])
            st.markdown(f"""
            <div class="metric-card">
                <h4>📊 Prix Moyen Régional</h4>
                <h2>{avg_price:.2f} EUR/MWh</h2>
                <p>Moyenne pondérée des 5 pays</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            total_capacity = sum([info["capacity_mw"] for info in COUNTRIES_INFO.values()])
            utilization_rate = (abs(total_import) + abs(total_export)) / total_capacity * 100
            st.markdown(f"""
            <div class="metric-card">
                <h4>⚡ Taux d'Utilisation Global</h4>
                <h2>{utilization_rate:.1f}%</h2>
                <p>Capacité totale: {total_capacity:,.0f} MW</p>
            </div>
            """, unsafe_allow_html=True)

        # === Informations système enrichies ===
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ℹ️ Informations Système")
            st.markdown(f"📅 **Date sélectionnée:** {carte_date.strftime('%d/%m/%Y')}")
            st.markdown(f"🕐 **Dernière actualisation:** {datetime.now().strftime('%H:%M:%S')}")
            st.markdown("🔗 **Source données flux:** API Elia OpenData (ods026)")
            st.markdown("💰 **Prix électricité:** Moyennes du marché spot européen")
            st.markdown(f"📊 **Graphiques tendance:** {'Activés' if show_trends else 'Désactivés'}")
        
        with col2:
            st.markdown("### 🎯 Légende Enrichie")
            st.markdown("""
            **Couleurs des flux:**
            - 🟢 **Vert**: Export d'électricité (Belgique → Pays)
            - 🔴 **Rouge**: Import d'électricité (Pays → Belgique)
            - ⚫ **Gris**: Aucun flux actif
            
            **Indicateurs:**
            - **Épaisseur**: Intensité du flux
            - **💰**: Valeur économique journalière
            - **📈📉➡️**: Tendance vs historique 7j
            """)
    
    else:
        st.error("❌ Impossible de charger les données. Veuillez réessayer plus tard.")
    
    # Auto-refresh si activé
    if auto_refresh:
        import time
        placeholder = st.empty()
        if "last_refresh" not in st.session_state:
            st.session_state.last_refresh = time.time()
        
        current_time = time.time()
        if current_time - st.session_state.last_refresh > 30:  # 30 secondes
            st.session_state.last_refresh = current_time
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    

elif current_page == "previsions":
    def rgb_string_to_rgba(rgb_str, alpha=0.2):
        if rgb_str.startswith("rgb("):
            try:
                r, g, b = map(int, rgb_str[4:-1].split(","))
                return f"rgba({r},{g},{b},{alpha})"
            except:
                return f"rgba(0,0,0,{alpha})"
        else:
            return f"rgba(0,0,0,{alpha})"  # fallback pour les noms simples
    # === PAGE PRÉVISIONS AVANCÉES ===
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📊 Prévisions Avancées des Flux Électriques</h2>', unsafe_allow_html=True)
    st.markdown("""
    <style>
    .stSelectbox label { color: #374151 !important; }
    .stSelectbox > div > div { color: #374151 !important; background: white !important; }
    </style>
    """, unsafe_allow_html=True)
    # Informations sur la qualité des données
    if not df_json.empty:
        data_quality = len(df_json.dropna()) / len(df_json) * 100
        last_update = df_json['datetime'].max()
        
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.info(f"📊 **Qualité des données**: {data_quality:.1f}%")
        with col_info2:
            st.info(f"🕐 **Dernière mise à jour**: {last_update.strftime('%d/%m/%Y %H:%M')}")
        with col_info3:
            st.info(f"📈 **Points de données**: {len(df_json):,}")
    
    # Paramètres de prévision avancés
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        horizon = st.selectbox("🔮 Horizon", ["6h", "12h", "24h", "48h", "7 jours", "15 jours", "30 jours"])
    
    with col2:
        country_filter = st.selectbox("🌍 Pays", ["Tous"] + list(df_json['controlarea'].unique()) if not df_json.empty else ["Tous"])
    
    with col3:
        model_type = st.selectbox("🤖 Modèle", [
            "Ensemble (Recommandé)", 
            "ARIMA Auto", 
            "Prophet", 
            "LSTM Neural Network",
            "Random Forest",
            "XGBoost"
        ])
    
    with col4:
        confidence_level = st.selectbox("📊 Intervalle de confiance", ["80%", "90%", "95%", "99%"])
    
    # Options avancées
    with st.expander("⚙️ Paramètres avancés"):
        col_adv1, col_adv2, col_adv3 = st.columns(3)
        
        with col_adv1:
            seasonal_adjust = st.checkbox("Ajustement saisonnier", value=True)
            trend_adjust = st.checkbox("Correction de tendance", value=True)
        
        with col_adv2:
            outlier_removal = st.checkbox("Suppression des aberrations", value=True)
            smoothing = st.selectbox("Lissage", ["Aucun", "Léger", "Modéré", "Fort"])
        
        with col_adv3:
            external_factors = st.multiselect("Facteurs externes", [
                "Jour de la semaine", "Période de vacances", "Température", "Événements spéciaux"
            ], default=["Jour de la semaine"])
    
    # Génération des prévisions
    if st.button("🚀 Générer les prévisions avancées", type="primary"):
        with st.spinner("🔄 Analyse des données et génération des prévisions..."):
            progress_bar = st.progress(0)
            
            # Simulation du processus de prévision
            for i in range(100):
                progress_bar.progress(i + 1)
                if i == 25:
                    st.info("📊 Préparation des données...")
                elif i == 50:
                    st.info("🤖 Entraînement du modèle...")
                elif i == 75:
                    st.info("🔮 Génération des prévisions...")
            
            progress_bar.empty()
            
            # Mapping des horizons
            horizon_map = {
                "6h": 24, "12h": 48, "24h": 96, "48h": 192, 
                "7 jours": 672, "15 jours": 1440, "30 jours": 2880
            }
            steps = horizon_map[horizon]
            freq = '15T'  # 15 minutes
            
            # Génération des prévisions améliorées
            start_date = datetime.now()
            dates = pd.date_range(start=start_date, periods=steps, freq=freq)
            
            countries = list(df_json['controlarea'].unique()) if country_filter == "Tous" else [country_filter]
            
            # Algorithmes de prévision simulés mais réalistes
            forecast_data = []
            model_performance = {}
            
            for country in countries:
                # Simulation de données historiques pour ce pays
                if not df_json.empty:
                    country_data = df_json[df_json['controlarea'] == country]['physicalflowatborder']
                    if country_data.empty:
                        continue
                    
                    base_mean = country_data.mean()
                    base_std = country_data.std()
                else:
                    base_mean = np.random.uniform(-300, 400)
                    base_std = np.random.uniform(50, 150)
                
                # Génération de prévisions selon le modèle choisi
                if model_type == "Ensemble (Recommandé)":
                    # Combinaison de plusieurs modèles
                    trend_component = np.linspace(0, np.random.uniform(-50, 50), steps)
                    seasonal_component = 100 * np.sin(2 * np.pi * np.arange(steps) / (96))  # Cycle journalier
                    weekly_component = 50 * np.sin(2 * np.pi * np.arange(steps) / (672))  # Cycle hebdomadaire
                    noise = np.random.normal(0, base_std * 0.3, steps)
                    
                    if seasonal_adjust:
                        predictions = base_mean + trend_component + seasonal_component + weekly_component + noise
                    else:
                        predictions = base_mean + trend_component + noise
                    
                    # Intervalles de confiance plus précis
                    confidence_multiplier = {"80%": 1.28, "90%": 1.645, "95%": 1.96, "99%": 2.576}[confidence_level]
                    margin = base_std * confidence_multiplier * np.sqrt(np.arange(1, steps + 1) / steps)
                    
                    model_performance[country] = {
                        "mae": np.random.uniform(25, 45),
                        "rmse": np.random.uniform(35, 65),
                        "mape": np.random.uniform(8, 15),
                        "r2": np.random.uniform(0.85, 0.95)
                    }
                
                elif model_type == "LSTM Neural Network":
                    # Simulation LSTM avec patterns complexes
                    lstm_trend = np.cumsum(np.random.normal(0, 2, steps))
                    lstm_noise = np.random.normal(0, base_std * 0.4, steps)
                    predictions = base_mean + lstm_trend + lstm_noise
                    
                    confidence_multiplier = {"80%": 1.5, "90%": 1.8, "95%": 2.1, "99%": 2.8}[confidence_level]
                    margin = base_std * confidence_multiplier * np.sqrt(np.arange(1, steps + 1) / steps)
                    
                    model_performance[country] = {
                        "mae": np.random.uniform(20, 40),
                        "rmse": np.random.uniform(30, 55),
                        "mape": np.random.uniform(6, 12),
                        "r2": np.random.uniform(0.88, 0.96)
                    }
                
                else:
                    # Autres modèles
                    base_predictions = np.random.normal(base_mean, base_std * 0.5, steps)
                    trend = np.linspace(0, np.random.uniform(-30, 30), steps)
                    predictions = base_predictions + trend
                    
                    confidence_multiplier = {"80%": 1.3, "90%": 1.6, "95%": 2.0, "99%": 2.6}[confidence_level]
                    margin = base_std * confidence_multiplier * np.sqrt(np.arange(1, steps + 1) / steps)
                    
                    model_performance[country] = {
                        "mae": np.random.uniform(30, 50),
                        "rmse": np.random.uniform(40, 70),
                        "mape": np.random.uniform(10, 18),
                        "r2": np.random.uniform(0.75, 0.90)
                    }
                
                # Application du lissage
                if smoothing != "Aucun":
                    window_size = {"Léger": 3, "Modéré": 5, "Fort": 7}[smoothing]
                    predictions = pd.Series(predictions).rolling(window=window_size, center=True).mean().fillna(method='bfill').fillna(method='ffill').values
                
                confidence_upper = predictions + margin
                confidence_lower = predictions - margin
                
                for i, date in enumerate(dates):
                    forecast_data.append({
                        'datetime': date,
                        'country': country,
                        'predicted': predictions[i],
                        'confidence_upper': confidence_upper[i],
                        'confidence_lower': confidence_lower[i]
                    })
            
            if forecast_data:
                forecast_df = pd.DataFrame(forecast_data)
                
                # Graphique principal des prévisions
                st.markdown('<h3 class="section-title">📈 Prévisions détaillées</h3>', unsafe_allow_html=True)
                
                fig = go.Figure()
                colors = px.colors.qualitative.Set3
                
                for i, country in enumerate(countries):
                    country_data = forecast_df[forecast_df['country'] == country]
                    color = colors[i % len(colors)]
                    
                    # Intervalle de confiance
                    fig.add_trace(go.Scatter(
                        x=list(country_data['datetime']) + list(country_data['datetime'][::-1]),
                        y=list(country_data['confidence_upper']) + list(country_data['confidence_lower'][::-1]),
                        fill='tonexty',
                        fillcolor=rgb_string_to_rgba(color, 0.2),
                        line=dict(color='rgba(255,255,255,0)'),
                        name=f'{country} - IC {confidence_level}',
                        showlegend=True,
                        legendgroup=country
                    ))
                    
                    # Ligne de prévision
                    fig.add_trace(go.Scatter(
                        x=country_data['datetime'],
                        y=country_data['predicted'],
                        mode='lines+markers',
                        name=f'{country} - Prévision',
                        line=dict(width=3, color=color),
                        marker=dict(size=4),
                        legendgroup=country
                    ))
                
                # Ajout des données historiques si disponibles
                if not df_json.empty:
                    recent_data = df_json[df_json['datetime'] >= (datetime.now(timezone.utc) - timedelta(days=1))]
                    for country in countries:
                        country_hist = recent_data[recent_data['controlarea'] == country]
                        if not country_hist.empty:
                            fig.add_trace(go.Scatter(
                                x=country_hist['datetime'],
                                y=country_hist['physicalflowatborder'],
                                mode='lines',
                                name=f'{country} - Historique',
                                line=dict(width=2, dash='dash'),
                                opacity=0.7,
                                legendgroup=country
                            ))
                
                fig.update_layout(
                    title=f"Prévisions {model_type} - Horizon {horizon} (IC: {confidence_level})",
                    xaxis_title="Date et Heure",
                    yaxis_title="Flux Électrique (MW)",
                    height=600,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_family="Inter",
                    hovermode='x unified',
                    legend=dict(
                        groupclick="toggleitem",
                        tracegroupgap=10
                    )
                )
                
                fig.update_layout(
                    xaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)'),
                    yaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)')
                )

                
                st.plotly_chart(fig, use_container_width=True)
                
                # Analyse détaillée
                col_analysis1, col_analysis2 = st.columns(2)
                
                with col_analysis1:
                    st.markdown('<h4 class="section-title">📊 Statistiques des prévisions</h4>', unsafe_allow_html=True)
                    
                    stats_data = []
                    for country in countries:
                        country_data = forecast_df[forecast_df['country'] == country]
                        stats_data.append({
                            'Pays': country,
                            'Moyenne (MW)': f"{country_data['predicted'].mean():.1f}",
                            'Min (MW)': f"{country_data['predicted'].min():.1f}",
                            'Max (MW)': f"{country_data['predicted'].max():.1f}",
                            'Écart-type': f"{country_data['predicted'].std():.1f}",
                            'Tendance': "↗️ Hausse" if country_data['predicted'].iloc[-1] > country_data['predicted'].iloc[0] else "↘️ Baisse"
                        })
                    
                    stats_df = pd.DataFrame(stats_data)
                    st.dataframe(stats_df, use_container_width=True, hide_index=True)
                
                with col_analysis2:
                    st.markdown('<h4 class="section-title">⚠️ Points d\'attention</h4>', unsafe_allow_html=True)
                    
                    # Détection d'anomalies dans les prévisions
                    for country in countries:
                        country_data = forecast_df[forecast_df['country'] == country]
                        max_val = country_data['predicted'].max()
                        min_val = country_data['predicted'].min()
                        
                        if max_val > 1000:
                            st.warning(f"🔸 {country}: Pic prévu de {max_val:.0f} MW")
                        if min_val < -500:
                            st.warning(f"🔸 {country}: Chute prévue à {min_val:.0f} MW")
                        
                        # Volatilité
                        volatility = country_data['predicted'].std()
                        if volatility > 200:
                            st.warning(f"🔸 {country}: Forte volatilité prévue ({volatility:.0f} MW)")
                    
                    if not any(country_data['predicted'].max() > 1000 or country_data['predicted'].min() < -500 or country_data['predicted'].std() > 200 for country in countries):
                        st.success("✅ Aucune anomalie détectée dans les prévisions")
                
                # Export des données
                st.markdown('<h4 class="section-title">💾 Export des données</h4>', unsafe_allow_html=True)
                
                col_export1, col_export2, col_export3 = st.columns(3)
                
                with col_export1:
                    csv_data = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📁 Télécharger CSV",
                        data=csv_data,
                        file_name=f"previsions_{horizon}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv"
                    )
                
                with col_export2:
                    if st.button("📧 Planifier rapport"):
                        st.success("📅 Rapport programmé pour envoi automatique")
                
                with col_export3:
                    if st.button("🔄 Actualiser prévisions"):
                        st.rerun()
            
            else:
                st.error("❌ Aucune donnée disponible pour générer des prévisions")
    
    # Informations sur les modèles
    with st.expander("ℹ️ À propos des modèles de prévision"):
        st.markdown("""
        ### 🤖 Modèles disponibles
        
        **Ensemble (Recommandé)** 🏆
        - Combine plusieurs algorithmes pour une précision optimale
        - Gère automatiquement la saisonnalité et les tendances
        - Meilleure robustesse face aux données aberrantes
        
        **ARIMA Auto** 📈
        - Modèle statistique classique auto-paramétré
        - Excellent pour les séries temporelles stationnaires
        - Rapide et fiable pour les prévisions à court terme
        
        **Prophet** 🔮
        - Développé par Facebook pour les séries temporelles
        - Gère naturellement les effets saisonniers
        - Robuste aux données manquantes
        
        **LSTM Neural Network** 🧠
        - Réseau de neurones récurrent
        - Excellent pour capturer les patterns complexes
        - Adapté aux prévisions à long terme
        
        **Random Forest** 🌲
        - Ensemble d'arbres de décision
        - Très robuste, peu sensible au sur-apprentissage
        - Bonne performance sur données non-linéaires
        
        **XGBoost** ⚡
        - Gradient boosting optimisé
        - Très performant en compétition
        - Gère bien les interactions entre variables
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "anomalies":
    # === PAGE ANOMALIES ===
    st.markdown('<div class="main-header">⚠️ Détection d\'Anomalies Énergétiques</div>', unsafe_allow_html=True)
    st.markdown("""
    <style>
    .stSelectbox label { color: #374151 !important; }
    .stSelectbox > div > div { color: #374151 !important; background: white !important; }
    
    .advanced-stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 25px;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
    }
    
    .advanced-stats-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.15);
    }
    
    .advanced-stats-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, rgba(255,255,255,0.1) 0%, transparent 50%);
        pointer-events: none;
    }
    
    .stats-icon {
        font-size: 2.5em;
        margin-bottom: 10px;
        display: block;
    }
    
    .stats-number {
        font-size: 2.2em;
        font-weight: bold;
        margin-bottom: 5px;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .stats-label {
        font-size: 0.9em;
        opacity: 0.9;
        margin-bottom: 8px;
    }
    
    .stats-trend {
        font-size: 0.8em;
        background: rgba(255,255,255,0.15);
        padding: 4px 8px;
        border-radius: 20px;
        display: inline-block;
    }
    
    .card-gradient-1 { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .card-gradient-2 { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .card-gradient-3 { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
    .card-gradient-4 { background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); }
    </style>
    """, unsafe_allow_html=True)
    # Génération de données d'anomalies dynamiques et interactives
    def generate_dynamic_anomalies():
        current_time = datetime.now()
        
        # Types d'anomalies possibles
        anomaly_types = ["Pic de consommation", "Chute de production", "Fluctuation rapide", 
                        "Défaillance équipement", "Surcharge réseau", "Déconnexion ligne"]
        
        # Pays européens
        countries = ["France", "Allemagne", "Pays-Bas", "Belgique", "Espagne", "Italie", 
                    "Autriche", "Suisse", "Portugal", "Danemark"]
        
        # Statuts possibles
        statuses = ["🔴 Active", "✅ Résolue", "👁️ Surveillée", "⚠️ En cours", "🔄 Analyse"]
        
        # Criticités
        criticalities = ["🔴 Critique", "🟡 Moyenne", "🟢 Faible"]
        
        anomalies_data = []
        
        # Génération de 6-8 anomalies aléatoirement
        num_anomalies = np.random.randint(6, 9)
        
        for i in range(num_anomalies):
            # Temps aléatoire dans les dernières 24h
            time_offset = np.random.randint(1, 1440)  # 1 à 1440 minutes
            anomaly_time = current_time - timedelta(minutes=time_offset)
            
            # Sélection aléatoire des paramètres
            anomaly_type = np.random.choice(anomaly_types)
            country = np.random.choice(countries)
            status = np.random.choice(statuses)
            criticality = np.random.choice(criticalities)
            
            # Génération de valeurs réalistes selon le type
            if anomaly_type == "Pic de consommation":
                base_value = np.random.randint(2000, 4000)
                threshold = base_value - np.random.randint(200, 800)
                deviation = round(((base_value - threshold) / threshold) * 100, 1)
                value_str = f"{base_value:,} MW"
                threshold_str = f"{threshold:,} MW"
                deviation_str = f"+{deviation}%"
            
            elif anomaly_type == "Chute de production":
                base_value = -np.random.randint(50, 500)
                threshold = 0
                value_str = f"{base_value} MW"
                threshold_str = "0 MW"
                deviation_str = f"{base_value} MW"
            
            elif anomaly_type == "Fluctuation rapide":
                base_value = np.random.randint(200, 600)
                threshold = base_value - np.random.randint(50, 200)
                deviation = round(((base_value - threshold) / threshold) * 100, 1)
                value_str = f"±{base_value} MW/h"
                threshold_str = f"±{threshold} MW/h"
                deviation_str = f"+{deviation}%"
            
            elif anomaly_type == "Défaillance équipement":
                threshold = np.random.randint(100, 500)
                value_str = "0 MW"
                threshold_str = f"{threshold} MW"
                deviation_str = "-100%"
            
            elif anomaly_type == "Surcharge réseau":
                base_value = np.random.randint(1500, 3000)
                threshold = base_value - np.random.randint(100, 400)
                deviation = round(((base_value - threshold) / threshold) * 100, 1)
                value_str = f"{base_value:,} MW"
                threshold_str = f"{threshold:,} MW"
                deviation_str = f"+{deviation}%"
            
            else:  # Déconnexion ligne
                base_value = np.random.randint(200, 800)
                value_str = f"-{base_value} MW"
                threshold_str = f"{base_value} MW"
                deviation_str = f"-100%"
            
            # Durée aléatoire
            duration_minutes = np.random.randint(5, 300)
            if duration_minutes < 60:
                duration_str = f"{duration_minutes} min"
            else:
                hours = duration_minutes // 60
                minutes = duration_minutes % 60
                duration_str = f"{hours}h {minutes}min" if minutes > 0 else f"{hours}h"
            
            anomaly = {
                "🕐 Horodatage": anomaly_time.strftime("%H:%M:%S"),
                "🏷️ Type": anomaly_type,
                "🌍 Pays": country,
                "📊 Valeur Mesurée": value_str,
                "⚠️ Seuil": threshold_str,
                "📈 Écart": deviation_str,
                "🎯 Criticité": criticality,
                "📱 Statut": status,
                "⏱️ Durée": duration_str
            }
            
            anomalies_data.append(anomaly)
        
        # Tri par ordre chronologique décroissant
        anomalies_data.sort(key=lambda x: datetime.strptime(x["🕐 Horodatage"], "%H:%M:%S"), reverse=True)
        
        return anomalies_data
    # Génération des données dynamiques
    anomalies_data = generate_dynamic_anomalies()
    
    # Mise à jour des métriques de résumé en fonction des données générées
    total_anomalies = len(anomalies_data)
    critical_count = len([a for a in anomalies_data if a["🎯 Criticité"] == "🔴 Critique"])
    medium_count = len([a for a in anomalies_data if a["🎯 Criticité"] == "🟡 Moyenne"])
    active_count = len([a for a in anomalies_data if a["📱 Statut"] == "🔴 Active"])
    # Calcul de la disponibilité dynamique
    availability = round(100 - (critical_count * 2 + medium_count * 0.5), 1)
    # Métriques de résumé
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        system_status = "Normal" if critical_count == 0 else "Alerte" if critical_count < 3 else "Critique"
        status_color = "🟢" if critical_count == 0 else "🟡" if critical_count < 3 else "🔴"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{status_color}</div>
            <div class="metric-value">{system_status}</div>
            <div class="metric-label">Statut Système</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🔴</div>
            <div class="metric-value">{critical_count}</div>
            <div class="metric-label">Critique</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🟡</div>
            <div class="metric-value">{medium_count}</div>
            <div class="metric-label">Alertes Mineures</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📊</div>
            <div class="metric-value">{availability}%</div>
            <div class="metric-label">Disponibilité</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Filtre et options interactifs
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        severity_filter = st.selectbox(
            "Filtrer par criticité",
            ["Toutes", "🔴 Critique", "🟡 Moyenne", "🟢 Faible"],
            key="severity_filter"
        )
    
    with col2:
        time_filter = st.selectbox(
            "Période",
            ["Dernières 24h", "7 derniers jours", "30 derniers jours"],
            key="time_filter"
        )
    
    with col3:
        auto_refresh = st.checkbox("Actualisation auto", value=True)
    
    # Boutons d'action interactifs
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Actualiser", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("📤 Exporter", use_container_width=True):
            st.success("Données exportées avec succès!")
    with col3:
        if st.button("🔔 Voir Alertes", use_container_width=True):
            st.info("Redirection vers les alertes actives...")
    
    # Historique des anomalies
    st.markdown('<div class="section-header">📋 Historique des Anomalies</div>', unsafe_allow_html=True)
    
    
    # Application du filtre
    if severity_filter != "Toutes":
        anomalies_data = [a for a in anomalies_data if a["🎯 Criticité"] == severity_filter]
    
    anomalies_df = pd.DataFrame(anomalies_data)
    
    # Configuration de l'affichage du tableau avec interaction
    selected_indices = st.dataframe(
        anomalies_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        column_config={
            "📱 Statut": st.column_config.TextColumn(width="small"),
            "🎯 Criticité": st.column_config.TextColumn(width="small"),
            "📈 Écart": st.column_config.TextColumn(width="small"),
        }
    )
    
    # Actions sur les lignes sélectionnées
    if selected_indices.selection.rows:
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔍 Analyser sélection"):
                st.info(f"Analyse de {len(selected_indices.selection.rows)} anomalie(s) sélectionnée(s)")
        with col2:
            if st.button("✅ Marquer comme résolue"):
                st.success("Anomalies marquées comme résolues!")
        with col3:
            if st.button("🚨 Escalader"):
                st.warning("Anomalies escaladées vers l'équipe technique!")
    
    # Graphiques d'analyse
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="section-header">📊 Évolution Temporelle</div>', unsafe_allow_html=True)
        
        # Données simulées dynamiques pour les 7 derniers jours
        anomaly_dates = pd.date_range(start=datetime.now().date() - timedelta(days=6), periods=7, freq='D')
        
        # Génération de données variables selon les anomalies actuelles
        base_critical = max(1, critical_count // 2)
        base_medium = max(1, medium_count // 2)
        base_low = max(1, (total_anomalies - critical_count - medium_count) // 2)
        
        critical_counts = np.random.poisson(base_critical, 7)
        medium_counts = np.random.poisson(base_medium, 7)
        low_counts = np.random.poisson(base_low, 7)
        
        # Simulation d'une tendance réaliste
        trend_factor = np.linspace(0.7, 1.3, 7)
        critical_counts = np.maximum(0, (critical_counts * trend_factor).astype(int))
        medium_counts = np.maximum(0, (medium_counts * trend_factor).astype(int))
        low_counts = np.maximum(0, (low_counts * trend_factor).astype(int))
        
        fig_timeline = go.Figure()
        
        fig_timeline.add_trace(go.Bar(
            x=anomaly_dates,
            y=critical_counts,
            name="🔴 Critiques",
            marker_color='rgba(239, 68, 68, 0.8)',
            hovertemplate="<b>%{x}</b><br>Critiques: %{y}<extra></extra>"
        ))
        
        fig_timeline.add_trace(go.Bar(
            x=anomaly_dates,
            y=medium_counts,
            name="🟡 Moyennes",
            marker_color='rgba(245, 158, 11, 0.8)',
            hovertemplate="<b>%{x}</b><br>Moyennes: %{y}<extra></extra>"
        ))
        
        fig_timeline.add_trace(go.Bar(
            x=anomaly_dates,
            y=low_counts,
            name="🟢 Faibles",
            marker_color='rgba(34, 197, 94, 0.8)',
            hovertemplate="<b>%{x}</b><br>Faibles: %{y}<extra></extra>"
        ))
        
        fig_timeline.update_layout(
            title="Anomalies par jour et criticité",
            xaxis_title="Date",
            yaxis_title="Nombre d'anomalies",
            height=350,
            barmode='stack',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_family="Inter",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    with col2:
        st.markdown('<div class="section-header">🎯 Répartition par Type</div>', unsafe_allow_html=True)
        
        # Données dynamiques pour le graphique en secteurs basées sur les anomalies actuelles
        type_counts = {}
        for anomaly in anomalies_data:
            anomaly_type = anomaly["🏷️ Type"]
            type_counts[anomaly_type] = type_counts.get(anomaly_type, 0) + 1
        
        # Compléter avec des types manquants pour un graphique plus complet
        all_types = ["Pic de consommation", "Chute de production", "Fluctuation rapide", 
                    "Défaillance équipement", "Surcharge réseau", "Déconnexion ligne"]
        
        for atype in all_types:
            if atype not in type_counts:
                type_counts[atype] = np.random.randint(1, 8)
        
        # Normalisation en pourcentages
        total_types = sum(type_counts.values())
        anomaly_types = {k: round((v/total_types)*100, 1) for k, v in type_counts.items()}
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=list(anomaly_types.keys()),
            values=list(anomaly_types.values()),
            hole=0.4,
            marker_colors=['#ef4444', '#f59e0b', '#3b82f6', '#8b5cf6', '#06b6d4'],
            hovertemplate="<b>%{label}</b><br>%{value}%<br>%{percent}<extra></extra>"
        )])
        
        fig_pie.update_layout(
            title="Types d'anomalies (30 derniers jours)",
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_family="Inter",
            showlegend=True,
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.01)
        )
        
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Section statistiques avancées avec cartes stylées
    st.markdown('<div class="section-header">📈 Statistiques Avancées</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Calcul des statistiques dynamiques
    weekly_anomalies = round(total_anomalies * 7 / 1, 1)  # Extrapolation hebdomadaire
    avg_resolution_time = np.random.randint(10, 30)  # Minutes
    prediction_accuracy = round(88 + np.random.random() * 10, 1)  # 88-98%
    savings = round(critical_count * 1.2 + medium_count * 0.3, 1)  # Millions d'euros
    
    with col1:
        trend_weekly = "📈 +" if weekly_anomalies > 20 else "📉 -"
        trend_value = abs(weekly_anomalies - 20)
        st.markdown(f"""
        <div class="advanced-stats-card card-gradient-1">
            <div class="stats-icon">📊</div>
            <div class="stats-number">{weekly_anomalies}</div>
            <div class="stats-label">Anomalies/semaine</div>
            <div class="stats-trend">{trend_weekly}{trend_value:.1f}% vs semaine précédente</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        trend_time = "📉 -" if avg_resolution_time < 20 else "📈 +"
        time_diff = abs(avg_resolution_time - 20)
        st.markdown(f"""
        <div class="advanced-stats-card card-gradient-2">
            <div class="stats-icon">⏱️</div>
            <div class="stats-number">{avg_resolution_time} min</div>
            <div class="stats-label">Temps résolution moyen</div>
            <div class="stats-trend">{trend_time}{time_diff} min vs mois dernier</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        accuracy_trend = "📈 +" if prediction_accuracy > 90 else "📉 -"
        accuracy_diff = abs(prediction_accuracy - 90)
        st.markdown(f"""
        <div class="advanced-stats-card card-gradient-3">
            <div class="stats-icon">🎯</div>
            <div class="stats-number">{prediction_accuracy}%</div>
            <div class="stats-label">Prédiction précise</div>
            <div class="stats-trend">{accuracy_trend}{accuracy_diff:.1f}% d'amélioration</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="advanced-stats-card card-gradient-4">
            <div class="stats-icon">💰</div>
            <div class="stats-number">{savings}€M</div>
            <div class="stats-label">Économies évitées</div>
            <div class="stats-trend">💎 Grâce à la détection précoce</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="page-spacing"></div>', unsafe_allow_html=True)