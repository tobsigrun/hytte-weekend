"""
collect.py — smart query-strategi:
  - 9 queries: full coverage av seed 0 (se hele kartet én gang)
  - 41 queries: same interessante soner på alle 5 seeds (estimer fordeling)

Interessante soner = der det er settlements og kystlinje ved t=0
fordi det er der dynamikken er høyest.
"""

import requests, json, os, time
import numpy as np
from datetime import datetime

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"


session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

OCEAN = 10
MOUNTAIN = 5
SETTLEMENT = 1
PORT = 2
FOREST = 4
PLAINS = 11

def get_active_round():
    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    if not active:
        print("Ingen aktiv runde!")
        for r in rounds:
            print(f"  Runde {r['round_number']}: {r['status']}")
    return active

def setup_dirs(round_num):
    base = f"data/round_{round_num}"
    os.makedirs(f"{base}/queries", exist_ok=True)
    os.makedirs(f"{base}/submissions", exist_ok=True)
    return base

def save_initial_states(round_id, base_dir):
    fpath = f"{base_dir}/initial_states.json"
    if os.path.exists(fpath):
        print("  [cache] initial_states allerede lagret")
        with open(fpath) as f:
            return json.load(f)
    print("  [API] Henter initial states (gratis)...")
    detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
    with open(fpath, "w") as f:
        json.dump(detail, f, indent=2)
    print(f"  Lagret → {fpath}")
    return detail

def save_budget(base_dir):
    budget = session.get(f"{BASE}/astar-island/budget").json()
    with open(f"{base_dir}/budget.json", "w") as f:
        json.dump({**budget, "timestamp": datetime.utcnow().isoformat()}, f, indent=2)
    return budget

def simulate(round_id, seed_index, vx, vy, base_dir, vw=15, vh=15):
    pattern = f"s{seed_index}_x{vx}_y{vy}"
    existing = [f for f in os.listdir(f"{base_dir}/queries") if f.startswith(pattern)]
    run_num = len(existing)

    fpath = f"{base_dir}/queries/{pattern}_run{run_num}.json"
    print(f"  [API] seed={seed_index} ({vx:2d},{vy:2d}) run={run_num} → koster 1 query")

    r = session.post(f"{BASE}/astar-island/simulate", json={
        "round_id": round_id, "seed_index": seed_index,
        "viewport_x": vx, "viewport_y": vy,
        "viewport_w": vw, "viewport_h": vh,
    }).json()

    if "grid" not in r:
        print(f"  FEIL: {r}")
        return None

    r["_meta"] = {
        "seed_index": seed_index, "vx": vx, "vy": vy,
        "run_num": run_num, "timestamp": datetime.utcnow().isoformat(),
    }
    with open(fpath, "w") as f:
        json.dump(r, f, indent=2)
    print(f"  Lagret → {fpath} | queries: {r['queries_used']}/{r['queries_max']}")
    time.sleep(0.25)
    return r

# ─── Finn interessante viewports basert på initial state ──────────────────────
def find_interesting_viewports(grid, H, W, n=5):
    """
    Finn de N mest interessante 15x15 viewport-posisjonene.
    Score basert på antall settlements + kystlinje-celler i viewporten.
    """
    grid = np.array(grid)
    best = []

    for vy in [0, 13, 25]:
        for vx in [0, 13, 25]:
            # Hent viewport-region
            y_end = min(vy + 15, H)
            x_end = min(vx + 15, W)
            region = grid[vy:y_end, vx:x_end]

            # Score: settlements teller 3x, plains nær ocean teller 1x
            settlement_score = (np.isin(region, [SETTLEMENT, PORT])).sum() * 3
            plains_score     = (np.isin(region, [PLAINS, 0])).sum()
            ocean_adjacent   = 0

            # Sjekk hvor mange plains-celler er nær ocean
            for y in range(vy, y_end):
                for x in range(vx, x_end):
                    if grid[y, x] in [PLAINS, 0, SETTLEMENT]:
                        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                            ny, nx = y+dy, x+dx
                            if 0 <= ny < H and 0 <= nx < W:
                                if grid[ny, nx] == OCEAN:
                                    ocean_adjacent += 1
                                    break

            score = settlement_score + plains_score * 0.5 + ocean_adjacent * 2
            best.append((score, vx, vy))

    # Sorter etter score, returner topp N
    best.sort(reverse=True)
    return [(vx, vy) for _, vx, vy in best[:n]]

# ─── Full coverage viewports ──────────────────────────────────────────────────
COVERAGE_VPS = [(x, y) for y in [0, 13, 25] for x in [0, 13, 25]]

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    active = get_active_round()
    if not active:
        exit()

    round_id  = active["id"]
    round_num = active["round_number"]
    W = active["map_width"]
    H = active["map_height"]
    print(f"\nRunde #{round_num} | {W}x{H} | stenger: {active['closes_at']}")

    base_dir = setup_dirs(round_num)

    with open(f"{base_dir}/meta.json", "w") as f:
        json.dump({**active, "collected_at": datetime.utcnow().isoformat()}, f, indent=2)

    detail = save_initial_states(round_id, base_dir)
    seeds  = detail["seeds_count"]

    budget = save_budget(base_dir)
    print(f"Budsjett: {budget['queries_used']}/{budget['queries_max']}")

    # ── FASE 1: Full coverage på seed 0 (9 queries) ───────────────────────────
    print(f"\n--- FASE 1: Full coverage seed 0 (9 queries) ---")
    for vx, vy in COVERAGE_VPS:
        simulate(round_id, 0, vx, vy, base_dir)

    # ── Finn interessante viewports basert på seed 0 observasjoner ────────────
    # Les hva vi så i seed 0 og finn de mest dynamiske sonene
    seed0_grid = np.array(detail["initial_states"][0]["grid"])
    interesting_vps = find_interesting_viewports(seed0_grid, H, W, n=5)
    print(f"\nInteressante viewports: {interesting_vps}")

    # ── FASE 2: Sample interessante soner på alle 5 seeds (41 queries) ────────
    # 41 queries / 5 seeds = 8 viewports per seed (avrundet)
    budget_left = 50 - 9  # 41 queries igjen
    per_seed    = budget_left // seeds  # 8 queries per seed

    print(f"\n--- FASE 2: Deep sampling {per_seed} viewports × {seeds} seeds ---")
    print(f"Fokuserer på {len(interesting_vps)} interessante soner")

    for seed_idx in range(seeds):
        print(f"\n--- Seed {seed_idx} ---")
        queries_this_seed = 0

        # Sykler gjennom interessante viewports
        vp_cycle = interesting_vps * 10  # nok til å fylle budsjettet
        for vx, vy in vp_cycle:
            if queries_this_seed >= per_seed:
                break
            simulate(round_id, seed_idx, vx, vy, base_dir)
            queries_this_seed += 1

    budget = save_budget(base_dir)
    print(f"\nFerdig! Queries brukt: {budget['queries_used']}/{budget['queries_max']}")
    print(f"Data lagret i: {base_dir}/")
    print(f"\nHva vi har nå:")
    print(f"  - Seed 0: hele kartet sett én gang (coverage)")
    print(f"  - Alle seeds: {per_seed} ganger på interessante soner (distribusjon)")