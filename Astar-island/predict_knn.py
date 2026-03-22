"""
predict_knn.py — KNN-basert prediksjon.

Ide: for hver celle i t=0, beregn en feature-vektor basert på
naboskap (terreng, settlements, skog, hav osv). Finn de mest
like cellene fra historiske runder (runde 5+6) og bruk deres
ground truth fordeling som predikasjon.

Jo mer lik en celle er historiske celler, jo bedre predikasjon.
"""

import numpy as np
import json, os, glob, requests, time
from scipy.spatial.distance import cdist

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

EPSILON = 0.001
TERRAIN_TO_CLASS = {0:0,1:1,2:2,3:3,4:4,5:5,10:0,11:0}

# ─── Feature-ekstraksjon for én celle ─────────────────────────────────────────
OCEAN=10; PLAINS=11; SETTLEMENT=1; PORT=2; FOREST=4; MOUNTAIN=5; RUIN=3

def extract_features(grid, y, x):
    """
    Lag en feature-vektor for celle (y,x) basert på t=0 kart.
    Features:
      - Terrengtype (one-hot, 8 typer)
      - Antall naboer av hver type i radius 1 (4 naboer)
      - Antall naboer av hver type i radius 2 (12 naboer)
      - Avstand til nærmeste ocean (normalisert)
      - Avstand til nærmeste settlement (normalisert)
      - Avstand til nærmeste skog (normalisert)
    """
    H, W = grid.shape
    t = int(grid[y, x])

    # One-hot terrengtype
    terrain_types = [0, 1, 2, 3, 4, 5, 10, 11]
    one_hot = np.zeros(len(terrain_types))
    if t in terrain_types:
        one_hot[terrain_types.index(t)] = 1.0

    # Tell naboer i radius 1 og 2
    def count_in_radius(r, cell_types):
        count = 0
        for dy in range(-r, r+1):
            for dx in range(-r, r+1):
                if dy == 0 and dx == 0: continue
                if abs(dy) > r or abs(dx) > r: continue
                ny, nx = y+dy, x+dx
                if 0 <= ny < H and 0 <= nx < W:
                    if grid[ny, nx] in cell_types:
                        count += 1
        return count

    r1_settlement = count_in_radius(1, [SETTLEMENT, PORT])
    r1_forest     = count_in_radius(1, [FOREST])
    r1_ocean      = count_in_radius(1, [OCEAN])
    r1_mountain   = count_in_radius(1, [MOUNTAIN])
    r1_plains     = count_in_radius(1, [PLAINS, 0])

    r2_settlement = count_in_radius(2, [SETTLEMENT, PORT])
    r2_forest     = count_in_radius(2, [FOREST])
    r2_ocean      = count_in_radius(2, [OCEAN])

    r3_settlement = count_in_radius(3, [SETTLEMENT, PORT])

    # Avstand til nærmeste ocean, settlement, skog
    def min_dist(cell_types):
        best = 999
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                ny, nx = y+dy, x+dx
                if 0 <= ny < H and 0 <= nx < W:
                    if grid[ny, nx] in cell_types:
                        best = min(best, abs(dy)+abs(dx))
        return min(best, 10) / 10.0  # normaliser til 0-1

    dist_ocean      = min_dist([OCEAN])
    dist_settlement = min_dist([SETTLEMENT, PORT])
    dist_forest     = min_dist([FOREST])

    feats = np.array([
        *one_hot,
        r1_settlement/4, r1_forest/4, r1_ocean/4, r1_mountain/4, r1_plains/4,
        r2_settlement/12, r2_forest/12, r2_ocean/12,
        r3_settlement/24,
        dist_ocean, dist_settlement, dist_forest,
    ], dtype=np.float32)

    return feats

# ─── Bygg historisk database fra runde 5+6 ────────────────────────────────────
print("Bygger historisk feature-database...")

hist_features = []  # N × F
hist_gt       = []  # N × 6
hist_mask     = []  # hvilke celler er "interessante" (ikke statiske)

for round_dir in sorted(glob.glob("data/round_*")):
    ana_dir = f"{round_dir}/analysis"
    if not os.path.exists(ana_dir):
        continue

    with open(f"{round_dir}/initial_states.json") as f:
        detail = json.load(f)

    for ana_file in sorted(glob.glob(f"{ana_dir}/seed_*_analysis.json")):
        seed_idx = int(ana_file.split("seed_")[1].split("_")[0])
        with open(ana_file) as f:
            ana = json.load(f)

        gt   = np.array(ana["ground_truth"])
        init = np.array(ana["initial_grid"])
        H, W = init.shape

        # Kun ikke-statiske celler (ikke ocean, ikke mountain)
        for y in range(H):
            for x in range(W):
                t = int(init[y, x])
                if t in [OCEAN, MOUNTAIN]:
                    continue  # hopp over statiske
                feats = extract_features(init, y, x)
                hist_features.append(feats)
                hist_gt.append(gt[y, x])

print(f"  {len(hist_features)} historiske celler lastet")

hist_features = np.array(hist_features)  # N × F
hist_gt       = np.array(hist_gt)        # N × 6

# ─── Prediker for aktiv runde ─────────────────────────────────────────────────
def find_latest_round_dir():
    dirs = sorted(glob.glob("data/round_*"), key=lambda x: int(x.split("_")[1]))
    return dirs[-1] if dirs else None

base_dir = find_latest_round_dir()
with open(f"{base_dir}/meta.json") as f: meta = json.load(f)
with open(f"{base_dir}/initial_states.json") as f: detail = json.load(f)

round_id  = meta["id"]
H, W      = meta["map_height"], meta["map_width"]
seeds     = detail["seeds_count"]
round_num = meta["round_number"]

# Last kalibrerte priors som fallback
if os.path.exists("best_params.json"):
    with open("best_params.json") as f:
        bp = json.load(f)
    TERRAIN_PRIOR = {int(k): np.array(v) for k, v in bp["terrain_priors"].items()}
else:
    TERRAIN_PRIOR = {}

print(f"\nRunde #{round_num} | KNN-predikasjon...")

for seed_idx in range(seeds):
    init_grid = np.array(detail["initial_states"][seed_idx]["grid"])
    pred      = np.zeros((H, W, 6), dtype=np.float32)

    # Beregn features for alle ikke-statiske celler
    query_feats = []
    query_cells = []

    for y in range(H):
        for x in range(W):
            t = int(init_grid[y, x])
            if t in [OCEAN, MOUNTAIN]:
                # Statisk — bruk hard prior
                if t == OCEAN:
                    pred[y, x] = [0.995, 0.001, 0.001, 0.001, 0.001, 0.001]
                else:
                    pred[y, x] = [0.001, 0.001, 0.001, 0.001, 0.001, 0.995]
            else:
                feats = extract_features(init_grid, y, x)
                query_feats.append(feats)
                query_cells.append((y, x))

    print(f"  Seed {seed_idx}: {len(query_cells)} dynamiske celler, beregner KNN...")

    # KNN — finn K nærmeste naboer i historisk database
    query_feats = np.array(query_feats)
    K = min(10, len(hist_features))

    # Beregn distanser i batches for å spare minne
    BATCH = 500
    for i in range(0, len(query_cells), BATCH):
        batch_feats = query_feats[i:i+BATCH]
        dists = cdist(batch_feats, hist_features, metric="euclidean")  # batch × N

        for j, (y, x) in enumerate(query_cells[i:i+BATCH]):
            # Finn K nærmeste
            knn_idx     = np.argsort(dists[j])[:K]
            knn_dists   = dists[j][knn_idx]
            knn_gt      = hist_gt[knn_idx]  # K × 6

            # Vektet snitt (nærmere = mer vekt)
            weights = 1.0 / (knn_dists + 1e-6)
            weights /= weights.sum()
            pred[y, x] = (weights[:, None] * knn_gt).sum(axis=0)

    # Kombiner med observasjoner hvis tilgjengelig
    obs_counts = np.zeros((H, W, 6), dtype=np.float32)
    for fpath in glob.glob(f"{base_dir}/queries/s{seed_idx}_*.json"):
        with open(fpath) as f:
            q = json.load(f)
        vp = q["viewport"]
        for ly, row in enumerate(q["grid"]):
            for lx, cell in enumerate(row):
                gx, gy = vp["x"]+lx, vp["y"]+ly
                if 0 <= gx < W and 0 <= gy < H:
                    obs_counts[gy, gx, TERRAIN_TO_CLASS.get(int(cell), 0)] += 1

    # For observerte celler: kombiner KNN med observasjon
    for y in range(H):
        for x in range(W):
            n_obs = obs_counts[y, x].sum()
            if n_obs > 0:
                alpha    = 0.5
                obs_pred = (obs_counts[y, x] + alpha) / (n_obs + 6*alpha)
                # 60% observasjon, 40% KNN
                pred[y, x] = 0.6 * obs_pred + 0.4 * pred[y, x]

    # Floor + renormalisering
    pred = np.maximum(pred, EPSILON)
    pred /= pred.sum(axis=-1, keepdims=True)

    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id": round_id, "seed_index": seed_idx,
        "prediction": pred.tolist(),
    })
    print(f"    → {resp.status_code} {resp.json().get('status','???')}")
    time.sleep(0.6)

print("\nFerdig!")