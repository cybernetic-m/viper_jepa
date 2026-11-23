import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 1. Dati
sr_actor = [92.0, 22.0, 78.0, 82.0, 64.0, 74.0, 90.0, 92.0, 92.0, 90.0]
sr_refiner = [96.0, 12.0, 76.0, 74.0, 94.0, 70.0, 94.0, 90.0, 72.0, 100.0]
sr_ara = [98.0, 16.0, 82.0, 86.0, 94.0, 58.0, 100.0, 86.0, 80.0, 100.0]

# 2. Creazione di un DataFrame Pandas (necessario per Seaborn)
data = {
    'Success Rate (%)': sr_actor + sr_refiner + sr_ara,
    'Strategy': ['Actor (Baseline)']*10 + ['Refiner']*10 + ['ARA']*10
}
df = pd.DataFrame(data)

# 3. Configurazione Stile Accademico
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
sns.set_theme(style="whitegrid", rc={"font.family":"serif"})

fig, ax = plt.subplots(figsize=(8, 6))

# Colori
palette = {'Actor (Baseline)': '#4c72b0', 'Refiner': '#dd8452', 'ARA': '#55a868'}

# 4. Creazione del Boxplot (aggiornato senza warning)
sns.boxplot(
    data=df, x='Strategy', y='Success Rate (%)', 
    hue='Strategy', palette=palette, ax=ax, legend=False, # <-- MODIFICA QUI
    showmeans=True, 
    meanprops={"marker":"^", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":10},
    boxprops=dict(alpha=0.4), 
    showfliers=False 
)

# 5. Sovrapposizione dei punti singoli (Stripplot aggiornato senza warning)
sns.stripplot(
    data=df, x='Strategy', y='Success Rate (%)', 
    hue='Strategy', palette=palette, ax=ax, legend=False, # <-- MODIFICA QUI
    size=8, linewidth=1, edgecolor='black', alpha=0.8, jitter=0.15
)

# 6. Personalizzazione assi
ax.set_xlabel('Inference Strategy', fontweight='bold', fontsize=14)
ax.set_ylabel('Success Rate (%) across 10 Tasks', fontweight='bold', fontsize=14)
ax.set_ylim([0, 110])

# Aggiungiamo una riga personalizzata nella legenda per spiegare il triangolino della media
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='^', color='w', label='Mean Value',
                          markerfacecolor='white', markeredgecolor='black', markersize=10)]
ax.legend(handles=legend_elements, loc='lower right', frameon=True, facecolor='white', edgecolor='black')

# 7. Salvataggio vettoriale o in alta risoluzione
plt.tight_layout()
plt.savefig('libero_goal_stability_boxplot.png', dpi=300, bbox_inches='tight')

print("Grafico salvato con successo come 'libero_goal_stability_boxplot.png'")