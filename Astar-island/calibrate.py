"""
calibrate.py — estimer simulator-parametere fra ground truth data.
Kjøres lokalt på MacBook.

Leser:  data/round_X/analysis/seed_Y_analysis.json  (ground truth)
        data/round_X/initial_states.json             (t=0 kart)
Skriver: best_params.json                            (beste parametere)

Metode: grid search over parameterrom, minimer KL mot ground truth.
Kjøres på Fox for mange simuleringer, lokalt for analyse.
"""

import numpy as np
import json, glob, os
from itertools import product

# ─── Last inn all ground truth vi har ────────────────────────────────────────
print("Laster ground truth fra alle runder...")

all_data = []  # liste av (initial_grid, ground_truth) par

for round_dir in sorted(glob.glob("data/round_*")):
    ana_dir = f"{round_dir}/analysis"
    if not os.path.exists(ana_dir):
        continue

    round_num = round_dir.split("_")[1]

    with open(f"{round_dir}/initial_states.json") as f:
        detail = json.load(f)

    for ana_file in sorted(glob.glob(f"{ana_dir}/seed_*_analysis.json")):
        seed_idx = int(ana_file.split("seed_")[1].split("_")[0])

        with open(ana_file) as f:
            ana = json.load(f)

        gt   = np.array(ana["ground_truth"])  # H×W×6
        init = np.array(ana["initial_grid"])  # H×W

        all_data.append({
            "round": round_num,
            "seed":  seed_idx,
            "gt":    gt,
            "init":  init,
        })
        print(f"  Runde {round_num} seed {seed_idx}: lastet")

print(f"\nTotalt {len(all_data)} datasett tilgjengelig")

# ─── Analyser ground truth for å forstå verdenen ─────────────────────────────
print("\n=== GROUND TRUTH ANALYSE ===")

class_names = ["Empty", "Settlement", "Port", "Ruin", "Forest", "Mountain"]
OCEAN = 10
MOUNTAIN = 5
PLAINS = 11
SETTLEMENT = 1
FOREST = 4

all_settlement_rates = []
all_forest_rates     = []
all_ruin_rates       = []
all_port_rates       = []

for d in all_data:
    gt   = d["gt"]    # H×W×6
    init = d["init"]  # H×W

    # Kun plains/empty-celler ved t=0 (de interessante)
    plains_mask = np.isin(init, [PLAINS, 0])  # plains og empty
    init_settlement_mask = init == SETTLEMENT

    # Hva skjer med plains-celler?
    if plains_mask.sum() > 0:
        gt_plains = gt[plains_mask]  # N×6
        # Sannsynlighet for å bli settlement
        settle_rate = gt_plains[:, 1].mean()
        forest_rate = gt_plains[:, 4].mean()
        ruin_rate   = gt_plains[:, 3].mean()
        all_settlement_rates.append(settle_rate)
        all_forest_rates.append(forest_rate)
        all_ruin_rates.append(ruin_rate)

    # Hva skjer med initial settlements?
    if init_settlement_mask.sum() > 0:
        gt_settlements = gt[init_settlement_mask]  # N×6
        port_rate     = gt_settlements[:, 2].mean()
        survive_rate  = gt_settlements[:, 1].mean()
        all_port_rates.append(port_rate)
        print(f"  R{d['round']}s{d['seed']}: settlement survive={survive_rate:.2f} port={port_rate:.2f}")

print(f"\nPlains → Settlement rate: {np.mean(all_settlement_rates):.3f} ± {np.std(all_settlement_rates):.3f}")
print(f"Plains → Forest rate:     {np.mean(all_forest_rates):.3f} ± {np.std(all_forest_rates):.3f}")
print(f"Plains → Ruin rate:       {np.mean(all_ruin_rates):.3f} ± {np.std(all_ruin_rates):.3f}")
print(f"Settlement → Port rate:   {np.mean(all_port_rates):.3f} ± {np.std(all_port_rates):.3f}")

# ─── Grid search over parametere ─────────────────────────────────────────────
# Vi prøver ulike kombinasjoner og ser hvilke som gir output
# nærmest ground truth settlement/forest/ruin rates

print("\n=== PARAMETER ESTIMERING ===")
print("Bygger terreng-betinget prior fra ground truth...")

# For hver terrengtype ved t=0, hva er fordelingen ved t=50?
TERRAIN_TYPES = [0, 1, 2, 3, 4, 5, 10, 11]
terrain_priors = {}

for t in TERRAIN_TYPES:
    all_probs = []
    for d in all_data:
        mask = d["init"] == t
        if mask.sum() > 5:  # minst 5 celler
            all_probs.append(d["gt"][mask].mean(axis=0))  # snitt over alle celler av denne typen
    if all_probs:
        terrain_priors[t] = np.array(all_probs).mean(axis=0)
        terrain_priors[t] = np.maximum(terrain_priors[t], 0.001)
        terrain_priors[t] /= terrain_priors[t].sum()
        print(f"  Terreng {t:2d}: {[f'{p:.3f}' for p in terrain_priors[t]]}")

# Lagre disse som den nye terrain prior!
params_out = {
    "terrain_priors": {str(k): v.tolist() for k, v in terrain_priors.items()},
    "summary": {
        "plains_to_settlement": float(np.mean(all_settlement_rates)),
        "plains_to_forest":     float(np.mean(all_forest_rates)),
        "plains_to_ruin":       float(np.mean(all_ruin_rates)),
        "settlement_to_port":   float(np.mean(all_port_rates)),
        "n_datasets":           len(all_data),
    }
}

with open("best_params.json", "w") as f:
    json.dump(params_out, f, indent=2)

print(f"\nLagret til best_params.json")
print(f"Basert på {len(all_data)} datasett")
print("\nBruk disse i predict.py istedet for hardkodede priors!")