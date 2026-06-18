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
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Variables CSS */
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
    
    /* Style global */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* Header personnalisé */
    .custom-header {
        background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.15);
    }
    
    .custom-header h1 {
        color: white;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .custom-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 400;
    }
    
    /* Navigation sidebar */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, var(--dark-bg) 0%, var(--card-bg) 100%);
    }
    
    /* Style des métriques */
    .metric-card {
        background: var(--card-bg);  /* foncé */
        color: var(--text-primary);  /* texte blanc */
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        border-left: 4px solid var(--secondary-color);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--primary-color);
        margin: 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
    }
    
    .metric-delta {
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    
    .metric-delta.positive {
        color: var(--accent-color);
    }
    
    .metric-delta.negative {
        color: var(--danger-color);
    }
    
    /* Cards pour sections */
    .section-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 1.5rem;
        border: 1px solid #e2e8f0;
    }
    
    .section-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--primary-color);
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Status indicators */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .status-normal {
        background-color: rgba(16, 185, 129, 0.1);
        color: var(--accent-color);
        border: 1px solid rgba(16, 185, 129, 0.2);
    }
    
    .status-warning {
        background-color: rgba(245, 158, 11, 0.1);
        color: var(--warning-color);
        border: 1px solid rgba(245, 158, 11, 0.2);
    }
    
    .status-critical {
        background-color: rgba(239, 68, 68, 0.1);
        color: var(--danger-color);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }
    
    /* Tables */
    .dataframe {
        border: none !important;
        border-radius: 8px;
        overflow: hidden;
        font-family: 'Inter', sans-serif;
    }
    
    .dataframe thead th {
        background-color: var(--primary-color) !important;
        color: white !important;
        font-weight: 600;
        padding: 1rem !important;
        border: none !important;
    }
    
    .dataframe tbody td {
        padding: 0.75rem 1rem !important;
        border-bottom: 1px solid #e2e8f0 !important;
    }
    
    /* Boutons */
    .stButton button {
        background: linear-gradient(135deg, var(--secondary-color) 0%, var(--primary-color) 100%);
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
    
    /* Animation pour les alertes */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    
    .alert-pulse {
        animation: pulse 2s infinite;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .custom-header h1 {
            font-size: 2rem;
        }
        
        .metric-value {
            font-size: 2rem;
        }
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
        "⚠ Anomalies détectées": "anomalies",
        "📈 Analyse & Tendances": "analyse",
        "🧠 Recommandations IA": "recommendations"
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
df_json = load_json_data()
df_api = get_realtime_data()

# === Navigation par pages ===
if current_page == "accueil":
    # === PAGE ACCUEIL / DASHBOARD ===
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    if not df_json.empty:
        latest_date = df_json['datetime'].max().date()
        daily_df = df_json[df_json['datetime'].dt.date == latest_date]
        
        total_import = daily_df[daily_df['physicalflowatborder'] > 0]['physicalflowatborder'].sum()
        total_export = abs(daily_df[daily_df['physicalflowatborder'] < 0]['physicalflowatborder'].sum())
        net_flow = total_import - total_export
        active_connections = len(daily_df['controlarea'].unique())
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-label">Import Total</p>
                <h2 class="metric-value">{total_import:,.0f}</h2>
                <p class="metric-delta positive">MW</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-label">Export Total</p>
                <h2 class="metric-value">{total_export:,.0f}</h2>
                <p class="metric-delta negative">MW</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-label">Flux Net</p>
                <h2 class="metric-value">{net_flow:,.0f}</h2>
                <p class="metric-delta {'positive' if net_flow > 0 else 'negative'}">MW</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-label">Connexions Actives</p>
                <h2 class="metric-value">{active_connections}</h2>
                <p class="metric-delta">pays</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Graphiques principaux
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">📈 Évolution des flux aujourd\'hui</h3>', unsafe_allow_html=True)
        
        if not df_json.empty and not daily_df.empty:
            daily_df['heure'] = daily_df['datetime'].dt.hour
            flux_hourly = daily_df.groupby(['heure', 'controlarea'])['physicalflowatborder'].sum().reset_index()
            
            fig = px.line(flux_hourly, x='heure', y='physicalflowatborder', 
                         color='controlarea', title="", markers=True,
                         color_discrete_sequence=px.colors.qualitative.Set3)
            
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_family="Inter",
                xaxis_title="Heure",
                yaxis_title="Flux (MW)",
                legend_title="Pays",
                height=400
            )
            
            fig.update_layout(
                xaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)'),
                yaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)')
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucune donnée disponible pour aujourd'hui")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">🔄 Résumé des flux</h3>', unsafe_allow_html=True)
        
        if not df_json.empty and not daily_df.empty:
            summary = daily_df.groupby('controlarea')['physicalflowatborder'].sum().reset_index()
            summary.columns = ["Pays", "Flux (MW)"]
            summary['Status'] = summary['Flux (MW)'].apply(
                lambda x: '🟢 Export' if x < 0 else '🔴 Import'
            )
            summary['Flux (MW)'] = summary['Flux (MW)'].apply(lambda x: f"{x:,.0f}")
            
            st.dataframe(summary, use_container_width=True, hide_index=True)
        else:
            st.info("Aucune donnée disponible")
        
        st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "carte":
    # === PAGE CARTE INTERACTIVE ===
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📍 Carte interactive des flux électriques</h2>', unsafe_allow_html=True)
    
    map_center = [50.85, 4.35]
    m = folium.Map(location=map_center, zoom_start=7, tiles='OpenStreetMap')
    
    borders = {
        "France": [50.1, 4.0],
        "Germany": [50.75, 6.0], 
        "Netherlands": [51.37, 5.95],
        "Luxembourg": [49.55, 5.9],
        "UnitedKingdom": [51.0, 2.6]
    }
    
    # Ajouter la Belgique
    folium.Marker(
        map_center, 
        tooltip="🇧🇪 Belgique - Hub Central",
        popup="Centre de distribution électrique",
        icon=folium.Icon(color="green", icon="bolt", prefix='fa')
    ).add_to(m)
    
    # Ajouter les pays voisins avec des données simulées
    for dest, coords in borders.items():
        if not df_json.empty:
            country_data = df_json[df_json['controlarea'] == dest]
            if not country_data.empty:
                latest_flow = country_data.iloc[-1]['physicalflowatborder']
                color = "red" if latest_flow > 0 else "blue"
                icon = "arrow-down" if latest_flow > 0 else "arrow-up"
                status = "Import" if latest_flow > 0 else "Export"
                
                folium.Marker(
                    coords,
                    tooltip=f"🔌 {dest} - {status}: {abs(latest_flow):.0f} MW",
                    popup=f"<b>{dest}</b><br>Flux: {latest_flow:.0f} MW<br>Type: {status}",
                    icon=folium.Icon(color=color, icon=icon, prefix='fa')
                ).add_to(m)
    
    # Afficher la carte
    map_data = st_folium(m, width=1000, height=600)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Informations détaillées
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">ℹ️ Informations détaillées</h3>', unsafe_allow_html=True)
        
        st.markdown("""
        **Légende de la carte :**
        - 🟢 **Belgique** : Hub central de distribution
        - 🔴 **Import** : Flux entrant vers la Belgique
        - 🔵 **Export** : Flux sortant de la Belgique
        
        **Navigation :**
        - Cliquez sur les marqueurs pour plus d'infos
        - Utilisez la molette pour zoomer
        - Glissez pour déplacer la vue
        """)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-title">📊 Capacités des interconnexions</h3>', unsafe_allow_html=True)
        
        # Données simulées des capacités
        capacities = pd.DataFrame({
            'Pays': ['France', 'Allemagne', 'Pays-Bas', 'Luxembourg', 'Royaume-Uni'],
            'Capacité Max (MW)': [3000, 1400, 1100, 800, 1000],
            'Utilisation (%)': [75, 45, 60, 30, 85]
        })
        
        st.dataframe(capacities, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "previsions":
    # === PAGE PRÉVISIONS ===
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📊 Prévisions des flux électriques</h2>', unsafe_allow_html=True)
    
    # Paramètres de prévision
    col1, col2, col3 = st.columns(3)
    
    with col1:
        horizon = st.selectbox("Horizon de prévision", ["24h", "48h", "7 jours", "30 jours"])
    
    with col2:
        country_filter = st.selectbox("Pays", ["Tous"] + list(df_json['controlarea'].unique()) if not df_json.empty else ["Tous"])
    
    with col3:
        model_type = st.selectbox("Modèle", ["ARIMA", "Machine Learning", "Réseau Neuronal"])
    
    # Génération de prévisions simulées
    if st.button("🔮 Générer les prévisions"):
        st.markdown('<h3 class="section-title">📈 Résultats des prévisions</h3>', unsafe_allow_html=True)
        
        # Créer des données de prévision simulées
        hours = 24 if horizon == "24h" else 48 if horizon == "48h" else 168 if horizon == "7 jours" else 720
        dates = pd.date_range(start=datetime.now(), periods=hours, freq='H')
        
        # Simulation de données de prévision
        forecast_data = []
        countries = ['France', 'Germany', 'Netherlands'] if country_filter == "Tous" else [country_filter]
        
        for country in countries:
            base_value = np.random.randint(-200, 300)
            noise = np.random.normal(0, 50, hours)
            trend = np.linspace(0, np.random.randint(-100, 100), hours)
            
            values = base_value + noise + trend
            confidence_upper = values + np.random.uniform(20, 80, hours)
            confidence_lower = values - np.random.uniform(20, 80, hours)
            
            for i, date in enumerate(dates):
                forecast_data.append({
                    'datetime': date,
                    'country': country,
                    'predicted': values[i],
                    'confidence_upper': confidence_upper[i],
                    'confidence_lower': confidence_lower[i]
                })
        
        forecast_df = pd.DataFrame(forecast_data)
        
        # Graphique des prévisions
        fig = go.Figure()
        
        for country in countries:
            country_data = forecast_df[forecast_df['country'] == country]
            
            # Ligne de prévision
            fig.add_trace(go.Scatter(
                x=country_data['datetime'],
                y=country_data['predicted'],
                mode='lines',
                name=f'{country} - Prévision',
                line=dict(width=3)
            ))
            
            # Intervalle de confiance
            fig.add_trace(go.Scatter(
                x=list(country_data['datetime']) + list(country_data['datetime'][::-1]),
                y=list(country_data['confidence_upper']) + list(country_data['confidence_lower'][::-1]),
                fill='tonexty',
                fillcolor=f'rgba(0,100,80,0.1)',
                line=dict(color='rgba(255,255,255,0)'),
                name=f'{country} - Intervalle de confiance',
                showlegend=False
            ))
        
        fig.update_layout(
            title=f"Prévisions des flux électriques - {horizon}",
            xaxis_title="Date/Heure",
            yaxis_title="Flux prévu (MW)",
            height=500,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_family="Inter"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Métriques de qualité du modèle
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Précision", "94.2%", "2.1%")
        
        with col2:
            st.metric("Erreur moyenne", "45 MW", "-12 MW")
        
        with col3:
            st.metric("R² Score", "0.89", "0.05")
        
        with col4:
            st.metric("Fiabilité", "Élevée", "")
    
    st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "anomalies":
    # === PAGE ANOMALIES ===
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">⚠ Détection d\'anomalies</h2>', unsafe_allow_html=True)
    
    # Statut général
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="status-indicator status-normal">
            🟢 Système Normal
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="status-indicator status-warning">
            🟡 2 Alertes Mineures
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="status-indicator status-critical alert-pulse">
            🔴 1 Alerte Critique
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    # Liste des anomalies
    st.markdown('<h3 class="section-title">🚨 Anomalies détectées</h3>', unsafe_allow_html=True)
    
    anomalies_data = [
        {
            "Timestamp": datetime.now() - timedelta(minutes=15),
            "Type": "Pic de consommation",
            "Pays": "France",
            "Valeur": "2,847 MW",
            "Seuil": "2,500 MW", 
            "Criticité": "🔴 Critique",
            "Status": "Active"
        },
        {
            "Timestamp": datetime.now() - timedelta(hours=2),
            "Type": "Chute de production",
            "Pays": "Allemagne", 
            "Valeur": "-156 MW",
            "Seuil": "0 MW",
            "Criticité": "🟡 Moyenne",
            "Status": "Résolue"
        },
        {
            "Timestamp": datetime.now() - timedelta(hours=6),
            "Type": "Fluctuation rapide",
            "Pays": "Pays-Bas",
            "Valeur": "±340 MW/h",
            "Seuil": "±200 MW/h",
            "Criticité": "🟡 Moyenne", 
            "Status": "Surveillée"
        }
    ]
    
    anomalies_df = pd.DataFrame(anomalies_data)
    st.dataframe(anomalies_df, use_container_width=True, hide_index=True)
    
    # Graphique des anomalies dans le temps
    st.markdown('<h3 class="section-title">📊 Évolution temporelle des anomalies</h3>', unsafe_allow_html=True)
    
    # Simulation de données d'anomalies
    anomaly_dates = pd.date_range(start=datetime.now().date(), periods=7, freq='D')
    anomaly_counts = np.random.poisson(3, 7)  # Distribution de Poisson pour les anomalies
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=anomaly_dates,
        y=anomaly_counts,
        name="Nombre d'anomalies",
        marker_color='rgba(239, 68, 68, 0.7)'
    ))
    
    fig.update_layout(
        title="Nombre d'anomalies détectées par jour (7 derniers jours)",
        xaxis_title="Date",
        yaxis_title="Nombre d'anomalies",
        height=300,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_family="Inter"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

elif current_page == "analyse":
    # === PAGE ANALYSE & TENDANCES ===
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📈 Analyse & Tendances</h2>', unsafe_allow_html=True)
    
    # Sélection de la période d'analyse
    col1, col2 = st.columns(2)
    
    with col1:
        date_range = st.date_input(
            "Période d'analyse",
            value=[datetime.now().date() - timedelta(days=30), datetime.now().date()],
            max_value=datetime.now().date()
        )
    
    with col2:
        analysis_type = st.selectbox(
            "Type d'analyse",
            ["Tendances générales", "Analyse saisonnière", "Corrélations", "Patterns horaires"]
        )
    
    if analysis_type == "Tendances générales":
        st.markdown("### 📊 Évolution des flux par pays – 30 derniers jours")

    # Simulation des données
    dates = pd.date_range(end=datetime.now().date(), periods=30, freq='D')
    trend_data = pd.DataFrame({
        "Date": np.repeat(dates, 5),
        "Pays": np.tile(["France", "Germany", "Netherlands", "Luxembourg", "UnitedKingdom"], 30),
        "Flux (MW)": np.random.normal(loc=200, scale=300, size=150).round(1)
    })

    trend_summary = trend_data.groupby(["Date", "Pays"])["Flux (MW)"].sum().reset_index()

    fig = px.line(trend_summary, x="Date", y="Flux (MW)", color="Pays", markers=True)

    fig.update_layout(
        title="📉 Tendances des flux journaliers par pays (30 derniers jours)",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)')
    )

    st.plotly_chart(fig, use_container_width=True)