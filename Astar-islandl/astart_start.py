import requests
import numpy as np
import json
import os
import time

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

# ── Runde + cache ─────────────────────────────────────────────────────────────
rounds = session.get(f"{BASE}/astar-island/rounds").json()
active = next((r for r in rounds if r["status"] == "active"), None)
if not active:
    print("Ingen aktiv runde!"); exit()

round_id = active["id"]
W, H     = active["map_width"], active["map_height"]
print(f"Runde #{active['round_number']} | stenger: {active['closes_at']}")

CACHE_DIR   = f"cache_round{active['round_number']}"
DETAIL_FILE = f"{CACHE_DIR}/detail.json"
os.makedirs(CACHE_DIR, exist_ok=True)

if os.path.exists(DETAIL_FILE):
    with open(DETAIL_FILE) as f: detail = json.load(f)
else:
    detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
    with open(DETAIL_FILE, "w") as f: json.dump(detail, f)

seeds = detail["seeds_count"]
budget = session.get(f"{BASE}/astar-island/budget").json()
print(f"Budsjett: {budget['queries_used']}/{budget['queries_max']}")

# ── Viewport-grid som dekker hele 40x40 ──────────────────────────────────────
# 15x15 vinduer: x = 0,15,25  y = 0,15,25  (litt overlap på kanten)
VPS = [(x, y) for y in [0, 15, 25] for x in [0, 15, 25]]
print(f"Viewports per seed: {len(VPS)} → total queries: {len(VPS)*seeds}")

# ── Simulate med caching ──────────────────────────────────────────────────────
def simulate(seed_index, vx, vy):
    fname = f"{CACHE_DIR}/sim_s{seed_index}_{vx}_{vy}.json"
    if os.path.exists(fname):
        with open(fname) as f: return json.load(f)
    r = session.post(f"{BASE}/astar-island/simulate", json={
        "round_id": round_id, "seed_index": seed_index,
        "viewport_x": vx, "viewport_y": vy, "viewport_w": 15, "viewport_h": 15,
    }).json()
    if "grid" not in r:
        print(f"  FEIL seed={seed_index} ({vx},{vy}): {r}"); return None
    with open(fname, "w") as f: json.dump(r, f)
    print(f"  seed={seed_index} ({vx:2d},{vy:2d}) | settlements={len(r['settlements'])} | {r['queries_used']}/{r['queries_max']}")
    time.sleep(0.25)  # rate limit buffer
    return r

# ── Samle alle observasjoner ──────────────────────────────────────────────────
# obs_counts[seed][y][x][class] = antall ganger vi så denne klassen
obs_counts = np.zeros((seeds, H, W, 6))

TERRAIN_CLASS = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5,
    10: 0, 11: 0  # ocean og plains → class 0
}

print("\nKjører alle viewports...")
for seed_idx in range(seeds):
    print(f"\n--- Seed {seed_idx} ---")
    for vx, vy in VPS:
        r = simulate(seed_idx, vx, vy)
        if r is None: continue
        obs_grid = r["grid"]
        vp = r["viewport"]
        for ly, row in enumerate(obs_grid):
            for lx, cell in enumerate(row):
                gx = vp["x"] + lx
                gy = vp["y"] + ly
                if gx < W and gy < H:
                    cls = TERRAIN_CLASS.get(cell, 0)
                    obs_counts[seed_idx, gy, gx, cls] += 1

# ── Bygg predikasjoner ────────────────────────────────────────────────────────
TERRAIN_PRIOR = {
    0:  [0.90, 0.03, 0.02, 0.03, 0.01, 0.01],
    1:  [0.05, 0.60, 0.10, 0.20, 0.03, 0.02],
    2:  [0.05, 0.10, 0.60, 0.15, 0.05, 0.05],
    3:  [0.10, 0.15, 0.05, 0.55, 0.10, 0.05],
    4:  [0.10, 0.05, 0.02, 0.08, 0.73, 0.02],
    5:  [0.01, 0.01, 0.01, 0.01, 0.01, 0.95],
    10: [0.97, 0.005, 0.005, 0.005, 0.005, 0.01],
    11: [0.75, 0.10, 0.03, 0.05, 0.06, 0.01],
}

print("\nSubmitter predikasjoner...")
for seed_idx in range(seeds):
    init_grid = np.array(detail["initial_states"][seed_idx]["grid"])
    pred = np.zeros((H, W, 6))

    for y in range(H):
        for x in range(W):
            if obs_counts[seed_idx, y, x].sum() > 0:
                # Vi har observert denne cellen — bruk observasjonen direkte
                pred[y, x] = obs_counts[seed_idx, y, x]
            else:
                # Ikke observert — bruk terrain prior
                t = int(init_grid[y, x])
                pred[y, x] = TERRAIN_PRIOR.get(t, [1/6]*6)

    # Floor + renormalize
    pred = np.maximum(pred, 0.01)
    pred /= pred.sum(axis=-1, keepdims=True)

    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id": round_id, "seed_index": seed_idx,
        "prediction": pred.tolist(),
    })
    print(f"  Seed {seed_idx}: {resp.status_code} {resp.json().get('status','???')}")
    time.sleep(0.6)

print("\nFerdig!")