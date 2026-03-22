"""
predict.py — lager predictions basert på lagret data og submitter.
Kjøres lokalt på MacBook etter collect.py.

Strategi nå (Fase 1):
  - For observerte celler: bruk empirisk fordeling fra alle runs vi har sett
  - For uobserverte celler: bruk terrain-type prior
  - Alltid: epsilon floor 0.001, renormalisering

Senere (Fase 2):
  - Erstatt terrain prior med output fra simulator på Fox HPC
"""

import json, os, glob
import numpy as np
import requests
from datetime import datetime

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"


session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

# Klasse-mapping fra terrain-kode til class-index
# Class: 0=Empty/Ocean/Plains, 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain
TERRAIN_TO_CLASS = {
    0: 0,   # Empty
    1: 1,   # Settlement
    2: 2,   # Port
    3: 3,   # Ruin
    4: 4,   # Forest
    5: 5,   # Mountain
    10: 0,  # Ocean → Empty class
    11: 0,  # Plains → Empty class
}

# Prior per terrengtype ved t=0
# Disse er grove estimater — vil forbedres med data over runder
# Format: [p_empty, p_settlement, p_port, p_ruin, p_forest, p_mountain]
TERRAIN_PRIOR = {
    0:  [0.85, 0.05, 0.02, 0.05, 0.02, 0.01],  # Empty plains
    1:  [0.05, 0.55, 0.12, 0.22, 0.04, 0.02],  # Settlement
    2:  [0.05, 0.12, 0.58, 0.15, 0.05, 0.05],  # Port
    3:  [0.12, 0.18, 0.05, 0.52, 0.10, 0.03],  # Ruin
    4:  [0.08, 0.06, 0.02, 0.06, 0.75, 0.03],  # Forest
    5:  [0.01, 0.01, 0.01, 0.01, 0.01, 0.95],  # Mountain — nesten aldri endring
    10: [0.97, 0.005,0.005,0.005,0.005,0.01],  # Ocean — nesten aldri endring
    11: [0.72, 0.12, 0.04, 0.06, 0.05, 0.01],  # Plains — kan bli settlement
}

EPSILON = 0.001  # minimum sannsynlighet, hindrer KL=inf

def find_latest_round_dir():
    dirs = sorted(glob.glob("data/round_*"), key=lambda x: int(x.split("_")[1]))
    if not dirs:
        print("Finner ingen data/-mappe! Kjør collect.py først.")
        return None
    return dirs[-1]

def load_observations(base_dir, seed_index, H, W):
    """
    Les alle lagrede queries for denne seeden.
    Returner en (H, W, 6) array med antall observasjoner per klasse.
    """
    counts = np.zeros((H, W, 6), dtype=np.float32)
    query_files = glob.glob(f"{base_dir}/queries/s{seed_index}_*.json")

    for fpath in query_files:
        with open(fpath) as f:
            q = json.load(f)

        vp  = q["viewport"]
        obs = q["grid"]  # liste av lister, viewport_h × viewport_w

        for ly, row in enumerate(obs):
            for lx, cell_type in enumerate(row):
                gx = vp["x"] + lx
                gy = vp["y"] + ly
                if 0 <= gx < W and 0 <= gy < H:
                    cls = TERRAIN_TO_CLASS.get(int(cell_type), 0)
                    counts[gy, gx, cls] += 1

    return counts

def make_prediction(base_dir, seed_index, H, W, initial_grid):
    """
    Bygg en H×W×6 probability tensor.
    Celler vi har sett: bruk empirisk fordeling (Dirichlet posterior)
    Celler vi ikke har sett: bruk terrain prior
    """
    counts = load_observations(base_dir, seed_index, H, W)
    pred   = np.zeros((H, W, 6), dtype=np.float32)

    n_observed   = 0
    n_unobserved = 0

    for y in range(H):
        for x in range(W):
            total_obs = counts[y, x].sum()

            if total_obs > 0:
                # Dirichlet posterior med Jeffreys prior (alpha=0.5)
                # posterior mean = (counts + 0.5) / (total + 6*0.5)
                alpha = 0.5
                pred[y, x] = (counts[y, x] + alpha) / (total_obs + 6 * alpha)
                n_observed += 1
            else:
                # Ingen observasjon — bruk terrain prior fra t=0
                t = int(initial_grid[y][x])
                pred[y, x] = TERRAIN_PRIOR.get(t, [1/6]*6)
                n_unobserved += 1

    print(f"  Seed {seed_index}: {n_observed} observerte, {n_unobserved} uobserverte celler")

    # Epsilon floor: aldri 0 på noen klasse
    pred = np.maximum(pred, EPSILON)
    pred /= pred.sum(axis=-1, keepdims=True)

    return pred

def submit(round_id, seed_index, pred, base_dir, version=1):
    import time
    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id":   round_id,
        "seed_index": seed_index,
        "prediction": pred.tolist(),
    })
    result = resp.json()

    # Lagre submission
    fpath = f"{base_dir}/submissions/s{seed_index}_v{version}.json"
    os.makedirs(f"{base_dir}/submissions", exist_ok=True)
    with open(fpath, "w") as f:
        json.dump({
            "status":     result,
            "seed_index": seed_index,
            "version":    version,
            "timestamp":  datetime.utcnow().isoformat(),
            "prediction": pred.tolist(),
        }, f, indent=2)

    print(f"  Seed {seed_index}: {resp.status_code} {result.get('status','???')}")
    time.sleep(0.6)
    return result

if __name__ == "__main__":
    base_dir = find_latest_round_dir()
    if not base_dir:
        exit()

    with open(f"{base_dir}/meta.json") as f:
        meta = json.load(f)
    with open(f"{base_dir}/initial_states.json") as f:
        detail = json.load(f)

    round_id = meta["id"]
    H, W     = meta["map_height"], meta["map_width"]
    seeds    = detail["seeds_count"]

    print(f"Runde #{meta['round_number']} | Lager predictions for {seeds} seeds...")

    for seed_idx in range(seeds):
        init_grid = detail["initial_states"][seed_idx]["grid"]
        pred      = make_prediction(base_dir, seed_idx, H, W, init_grid)

        # Sanity check
        assert pred.shape == (H, W, 6)
        assert abs(pred.sum(axis=-1) - 1.0).max() < 0.002

        submit(round_id, seed_idx, pred, base_dir, version=1)

    print(f"\nFerdig! Sjekk app.ainm.no for scores.")