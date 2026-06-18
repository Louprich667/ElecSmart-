import json
import pandas as pd
import folium
import webbrowser

# === CHARGEMENT DES DONNÉES ===
data_file = 'ImportExport.json'
with open(data_file, 'r') as f:
    data = json.load(f)

# Préparer les données
df = pd.DataFrame(data)
df['datetime'] = pd.to_datetime(df['datetime'], utc=True, errors='coerce')
df['date'] = df['datetime'].dt.strftime('%Y-%m-%d')
df['hour'] = df['datetime'].dt.strftime('%H')
df['minute'] = df['datetime'].dt.strftime('%M')

# Saisir la date, l'heure et les minutes via le terminal
print(" Veuillez entrer la date au format YYYY-MM-DD :")
date_input = input().strip()
print(" Veuillez entrer l'heure (0-23) :")
hour_input = input().strip().zfill(2)
print(" Veuillez entrer les minutes (00, 15, 30, 45) :")
minute_input = input().strip().zfill(2)

# Filtrer les données
filtered = df[(df['date'] == date_input) &
              (df['hour'] == hour_input) &
              (df['minute'] == minute_input)]

if filtered.empty:
    print(" Aucune donnée trouvée pour ce créneau.")
else:
    print(f" {len(filtered)} flux trouvés :\n")
    print(filtered[['date', 'hour', 'minute', 'controlarea', 'physicalflowatborder']])

    # Créer la carte
    m = folium.Map(location=[50.8503, 4.3517], zoom_start=7)

    # Ajouter un marqueur pour la Belgique
    folium.Marker(
        location=[50.8503, 4.3517],
        popup="Belgium",
        icon=folium.Icon(color="green", icon="flag")
    ).add_to(m)

    # Coordonnées précises des points frontaliers (proches du tracé réel)
    borders_precise = {
        'France': [50.1, 4.0],
        'Germany': [50.75, 6.0],
        'Netherlands': [51.37, 5.95],
        'Luxembourg': [49.55, 5.9],
        'UnitedKingdom': [51.0, 2.6]
    }

    # Ajouter les flux sous forme de marqueurs très proches des frontières
    for _, row in filtered.iterrows():
        dest = borders_precise.get(row['controlarea'])
        if dest:
            color = 'blue' if row['physicalflowatborder'] > 0 else 'red'
            folium.Marker(
                location=dest,
                popup=(f"Belgium {'⇐' if row['physicalflowatborder'] > 0 else '⇒'} {row['controlarea']}: "
                       f"{abs(row['physicalflowatborder']):.1f} MW"),
                icon=folium.Icon(color=color, icon='arrow-down' if row['physicalflowatborder'] > 0 else 'arrow-up')
            ).add_to(m)

    # Sauvegarder et ouvrir la carte
    output_file = 'map.html'
    m.save(output_file)
    print(f"✅ Carte sauvegardée sous {output_file}.")
    webbrowser.open(output_file)
