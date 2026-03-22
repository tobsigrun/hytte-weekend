"""
predict_calibrated.py — bruker data-drevne priors fra calibrate.py
istedet for hardkodede verdier. Kombinerer:
  1. Kalibrerte terrain priors (fra ground truth runde 5+6)
  2. Direkte observasjoner fra simulate-queries
  3. Simulator-output hvis tilgjengelig (sim_output/)

Kjøres på MacBook etter calibrate.py og collect.py.
"""

import numpy as np
import json, os, glob, requests, time

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"


session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

EPSILON = 0.001

# ─── Last inn kalibrerte priors ───────────────────────────────────────────────
if os.path.exists("best_params.json"):
    with open("best_params.json") as f:
        params = json.load(f)
    TERRAIN_PRIOR = {int(k): np.array(v) for k, v in params["terrain_priors"].items()}
    print(f"Bruker kalibrerte priors basert på {params['summary']['n_datasets']} datasett")
    print(f"  Plains → Settlement: {params['summary']['plains_to_settlement']:.3f}")
    print(f"  Plains → Forest:     {params['summary']['plains_to_forest']:.3f}")
else:
    print("ADVARSEL: best_params.json ikke funnet! Kjør calibrate.py først.")
    TERRAIN_PRIOR = {
        0:  [0.85, 0.05, 0.02, 0.05, 0.02, 0.01],
        1:  [0.05, 0.55, 0.12, 0.22, 0.04, 0.02],
        4:  [0.08, 0.06, 0.02, 0.06, 0.75, 0.03],
        5:  [0.01, 0.01, 0.01, 0.01, 0.01, 0.95],
        10: [0.97, 0.005,0.005,0.005,0.005,0.01],
        11: [0.72, 0.12, 0.04, 0.06, 0.05, 0.01],
    }
    TERRAIN_PRIOR = {k: np.array(v) for k, v in TERRAIN_PRIOR.items()}

TERRAIN_TO_CLASS = {0:0,1:1,2:2,3:3,4:4,5:5,10:0,11:0}

def find_latest_round_dir():
    dirs = sorted(glob.glob("data/round_*"), key=lambda x: int(x.split("_")[1]))
    return dirs[-1] if dirs else None

def load_observations(base_dir, seed_index, H, W):
    """Les alle queries for denne seeden, returner counts H×W×6."""
    counts = np.zeros((H, W, 6), dtype=np.float32)
    for fpath in glob.glob(f"{base_dir}/queries/s{seed_index}_*.json"):
        with open(fpath) as f:
            q = json.load(f)
        vp = q["viewport"]
        for ly, row in enumerate(q["grid"]):
            for lx, cell in enumerate(row):
                gx, gy = vp["x"]+lx, vp["y"]+ly
                if 0 <= gx < W and 0 <= gy < H:
                    counts[gy, gx, TERRAIN_TO_CLASS.get(int(cell), 0)] += 1
    return counts

base_dir = find_latest_round_dir()
with open(f"{base_dir}/meta.json") as f: meta = json.load(f)
with open(f"{base_dir}/initial_states.json") as f: detail = json.load(f)

round_id = meta["id"]
H, W     = meta["map_height"], meta["map_width"]
seeds    = detail["seeds_count"]
round_num = meta["round_number"]

print(f"\nRunde #{round_num}")

for seed_idx in range(seeds):
    init_grid = np.array(detail["initial_states"][seed_idx]["grid"])
    counts    = load_observations(base_dir, seed_idx, H, W)

    # Sjekk om vi har simulator-output
    sim_path = f"{base_dir}/sim_output/seed_{seed_idx}_pred.npy"
    has_sim  = os.path.exists(sim_path)
    if has_sim:
        sim_pred = np.load(sim_path)
        print(f"  Seed {seed_idx}: bruker simulator-output")
    else:
        print(f"  Seed {seed_idx}: bruker kalibrerte priors (ingen sim-output)")

    pred = np.zeros((H, W, 6), dtype=np.float32)

    for y in range(H):
        for x in range(W):
            n_obs = counts[y, x].sum()
            t     = int(init_grid[y, x])

            if n_obs > 0:
                # Har observasjoner — Dirichlet posterior
                alpha    = 0.5
                obs_pred = (counts[y, x] + alpha) / (n_obs + 6 * alpha)

                if has_sim:
                    # Vekt: 70% observasjon, 30% simulator
                    pred[y, x] = 0.7 * obs_pred + 0.3 * sim_pred[y, x]
                else:
                    pred[y, x] = obs_pred

            elif has_sim:
                # Ingen observasjon men har simulator
                prior = TERRAIN_PRIOR.get(t, np.ones(6)/6)
                # Vekt: 60% simulator, 40% kalibrert prior
                pred[y, x] = 0.6 * sim_pred[y, x] + 0.4 * prior

            else:
                # Kun kalibrert prior
                pred[y, x] = TERRAIN_PRIOR.get(t, np.ones(6)/6)

    pred = np.maximum(pred, EPSILON)
    pred /= pred.sum(axis=-1, keepdims=True)

    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id": round_id, "seed_index": seed_idx,
        "prediction": pred.tolist(),
    })
    print(f"    → {resp.status_code} {resp.json().get('status','???')}")
    time.sleep(0.6)

print("\nFerdig!")