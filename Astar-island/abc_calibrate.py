"""
abc_calibrate.py — Approximate Bayesian Computation for parameter estimation.

Kjøres på Fox HPC fordi det krever mange simulator-kjøringer.

Logikk:
1. Les observerte summary statistics fra aktiv runde (avg_settlements, avg_pop, avg_food)
2. Kjør simulator med mange tilfeldige parametere
3. Behold parametere der simulator-output matcher observasjonene
4. Kjør 500 sims med beste parametere → submit

Kjør på Fox:
  python3 abc_calibrate.py --round 7 --n_particles 5000 --n_sims 500
"""

import numpy as np
import json, os, glob, argparse
from numba import njit, prange

# ─── Terreng-konstanter ───────────────────────────────────────────────────────
OCEAN=10; PLAINS=11; EMPTY=0; SETTLEMENT=1; PORT=2; RUIN=3; FOREST=4; MOUNTAIN=5

@njit
def count_neighbors_type(grid, y, x, cell_type, H, W):
    count = 0
    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
        ny, nx = y+dy, x+dx
        if 0 <= ny < H and 0 <= nx < W:
            if grid[ny, nx] == cell_type:
                count += 1
    return count

@njit
def has_ocean_neighbor(grid, y, x, H, W):
    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
        ny, nx = y+dy, x+dx
        if 0 <= ny < H and 0 <= nx < W:
            if grid[ny, nx] == OCEAN:
                return True
    return False

@njit
def simulate_step(grid, population, food, params, rng_state, H, W):
    expansion_rate  = params[0]
    winter_severity = params[1]
    raid_aggression = params[2]
    food_per_forest = params[3]
    collapse_thresh = params[4]
    forest_reclaim  = params[5]

    new_grid = grid.copy()
    new_pop  = population.copy()
    new_food = food.copy()

    # Vekst: mat fra nabo-skog
    for y in range(H):
        for x in range(W):
            if grid[y,x] in (SETTLEMENT, PORT):
                forest_n = count_neighbors_type(grid, y, x, FOREST, H, W)
                new_food[y,x] += forest_n * food_per_forest
                if new_food[y,x] > 0.5:
                    new_pop[y,x] *= 1.05
                    new_food[y,x] -= 0.3

    # Ekspansjon til plains
    for y in range(H):
        for x in range(W):
            if grid[y,x] in (SETTLEMENT, PORT) and new_pop[y,x] > 1.5:
                rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
                if (rng_state / 0xFFFFFFFF) < expansion_rate:
                    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ny, nx = y+dy, x+dx
                        if 0 <= ny < H and 0 <= nx < W:
                            if grid[ny,nx] in (PLAINS, EMPTY):
                                new_grid[ny,nx] = SETTLEMENT
                                new_pop[ny,nx]  = new_pop[y,x] * 0.3
                                new_food[ny,nx] = 0.5
                                break

    # Port-dannelse ved kyst
    for y in range(H):
        for x in range(W):
            if new_grid[y,x] == SETTLEMENT and new_pop[y,x] > 1.5:
                if has_ocean_neighbor(grid, y, x, H, W):
                    new_grid[y,x] = PORT

    # Raiding ved lav mat
    for y in range(H):
        for x in range(W):
            if grid[y,x] in (SETTLEMENT, PORT) and new_food[y,x] < 0.3:
                rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
                if (rng_state / 0xFFFFFFFF) < raid_aggression:
                    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ny, nx = y+dy, x+dx
                        if 0 <= ny < H and 0 <= nx < W:
                            if grid[ny,nx] in (SETTLEMENT, PORT):
                                loot = min(0.3, new_food[ny,nx] * 0.5)
                                new_food[y,x]  += loot
                                new_food[ny,nx] -= loot
                                new_pop[ny,nx]  *= 0.9
                                break

    # Vinter
    rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
    severity = winter_severity * (0.8 + 0.4 * (rng_state / 0xFFFFFFFF))
    for y in range(H):
        for x in range(W):
            if new_grid[y,x] in (SETTLEMENT, PORT):
                new_food[y,x] -= severity

    # Kollaps → ruin
    for y in range(H):
        for x in range(W):
            if new_grid[y,x] in (SETTLEMENT, PORT):
                if new_food[y,x] < collapse_thresh or new_pop[y,x] < 0.1:
                    new_grid[y,x] = RUIN
                    new_pop[y,x]  = 0.0
                    new_food[y,x] = 0.0

    # Ruin → skog
    for y in range(H):
        for x in range(W):
            if new_grid[y,x] == RUIN:
                rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
                if (rng_state / 0xFFFFFFFF) < forest_reclaim:
                    new_grid[y,x] = FOREST

    return new_grid, new_pop, new_food, rng_state

@njit
def simulate_50_years(initial_grid_flat, H, W, params, sim_seed):
    grid = initial_grid_flat.reshape(H, W).copy()
    pop  = np.zeros((H, W), dtype=np.float32)
    food = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            if grid[y,x] == SETTLEMENT:
                pop[y,x]  = 1.0
                food[y,x] = 1.0
            elif grid[y,x] == PORT:
                pop[y,x]  = 1.5
                food[y,x] = 1.2

    rng = sim_seed
    for _ in range(50):
        grid, pop, food, rng = simulate_step(grid, pop, food, params, rng, H, W)
    return grid.flatten(), pop.flatten(), food.flatten()

@njit(parallel=True)
def run_batch_with_stats(n_sims, initial_grid_flat, H, W, params):
    """Kjør n_sims og returner grid + summary stats per sim."""
    grids        = np.empty((n_sims, H*W), dtype=np.int32)
    n_settlements = np.empty(n_sims, dtype=np.float32)
    avg_pop       = np.empty(n_sims, dtype=np.float32)
    avg_food      = np.empty(n_sims, dtype=np.float32)

    for i in prange(n_sims):
        seed = np.uint32(i * 2654435761)
        g, p, f = simulate_50_years(initial_grid_flat, H, W, params, seed)
        grids[i] = g

        # Beregn stats kun for settlements/ports
        n_s = 0
        tot_pop  = 0.0
        tot_food = 0.0
        for j in range(H*W):
            if g[j] in (SETTLEMENT, PORT):
                n_s += 1
                tot_pop  += p[j]
                tot_food += f[j]

        n_settlements[i] = n_s
        avg_pop[i]        = tot_pop  / max(n_s, 1)
        avg_food[i]       = tot_food / max(n_s, 1)

    return grids, n_settlements, avg_pop, avg_food

TERRAIN_TO_CLASS = {0:0,1:1,2:2,3:3,4:4,5:5,10:0,11:0}

def grids_to_probs(results, H, W, alpha=0.5):
    counts = np.zeros((H, W, 6), dtype=np.float32)
    for i in range(results.shape[0]):
        g = results[i].reshape(H, W)
        for y in range(H):
            for x in range(W):
                cls = TERRAIN_TO_CLASS.get(int(g[y,x]), 0)
                counts[y,x,cls] += 1
    pred = (counts + alpha) / (results.shape[0] + 6*alpha)
    pred = np.maximum(pred, 0.001)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round",       type=int, default=7)
    parser.add_argument("--n_particles", type=int, default=2000)
    parser.add_argument("--n_sims",      type=int, default=500)
    parser.add_argument("--tolerance",   type=float, default=0.30)
    args = parser.parse_args()

    base_dir = f"data/round_{args.round}"
    out_dir  = f"{base_dir}/sim_output"
    os.makedirs(out_dir, exist_ok=True)

    with open(f"{base_dir}/initial_states.json") as f:
        detail = json.load(f)

    H     = detail["map_height"]
    W     = detail["map_width"]
    seeds = detail["seeds_count"]

    # ── Les observerte summary stats fra queries ──────────────────────────────
    obs_stats = {}
    for seed_idx in range(seeds):
        counts, pops, foods = [], [], []
        for fpath in glob.glob(f"{base_dir}/queries/s{seed_idx}_*.json"):
            with open(fpath) as f:
                q = json.load(f)
            s = q.get("settlements", [])
            if s:
                counts.append(len(s))
                pops.extend([x["population"] for x in s])
                foods.extend([x["food"] for x in s])
        if counts:
            obs_stats[seed_idx] = {
                "n_settlements": np.mean(counts),
                "avg_pop":       np.mean(pops),
                "avg_food":      np.mean(foods),
            }

    # Snitt på tvers av seeds (samme skjulte parametere)
    obs_n   = np.mean([v["n_settlements"] for v in obs_stats.values()])
    obs_pop = np.mean([v["avg_pop"]       for v in obs_stats.values()])
    obs_food= np.mean([v["avg_food"]      for v in obs_stats.values()])
    print(f"Observert: n_settlements={obs_n:.1f} pop={obs_pop:.3f} food={obs_food:.3f}")

    # ── Varm opp Numba ────────────────────────────────────────────────────────
    print("Varmer opp Numba JIT...")
    dummy  = np.zeros(H*W, dtype=np.int32)
    params = np.array([0.15, 0.25, 0.2, 0.4, -0.5, 0.05])
    _ = run_batch_with_stats(2, dummy, H, W, params)
    print("JIT klar!")

    # ── ABC: sample parametere og finn de som matcher ─────────────────────────
    print(f"\nABC: tester {args.n_particles} parametersett...")

    # Prior: uniform over rimelige ranges
    rng = np.random.default_rng(42)
    param_samples = rng.uniform(
        low= [0.05, 0.05, 0.05, 0.2, -1.0, 0.01],
        high=[0.60, 0.60, 0.60, 0.8, -0.1, 0.20],
        size=(args.n_particles, 6)
    )

    accepted_params = []
    accepted_dists  = []

    init_grid = np.array(detail["initial_states"][0]["grid"], dtype=np.int32).flatten()

    for i, p in enumerate(param_samples):
        if i % 200 == 0:
            print(f"  Particle {i}/{args.n_particles} | accepted={len(accepted_params)}")

        params_arr = p.astype(np.float64)
        # Kjør 20 raske sims per parameter-sett for å estimere stats
        grids, n_s, avg_p, avg_f = run_batch_with_stats(20, init_grid, H, W, params_arr)

        sim_n    = n_s.mean()
        sim_pop  = avg_p.mean()
        sim_food = avg_f.mean()

        # Normalisert avstand
        dist = (
            abs(sim_n    - obs_n)    / max(obs_n,   1)   +
            abs(sim_pop  - obs_pop)  / max(obs_pop,  0.1) +
            abs(sim_food - obs_food) / max(obs_food, 0.1)
        )

        if dist < args.tolerance:
            accepted_params.append(p)
            accepted_dists.append(dist)

    print(f"\nABC ferdig: {len(accepted_params)} aksepterte av {args.n_particles}")

    if len(accepted_params) == 0:
        print("Ingen parametere akseptert! Bruker beste particle...")
        # Finn beste uansett
        all_dists = []
        for p in param_samples[:100]:
            grids, n_s, avg_p, avg_f = run_batch_with_stats(10, init_grid, H, W, p.astype(np.float64))
            dist = abs(n_s.mean()-obs_n)/max(obs_n,1)
            all_dists.append(dist)
        best_idx = np.argmin(all_dists)
        accepted_params = [param_samples[best_idx]]
        accepted_dists  = [all_dists[best_idx]]

    # Beste parametere = lavest avstand
    best_idx    = np.argmin(accepted_dists)
    best_params = accepted_params[best_idx]
    print(f"Beste parametere: expansion={best_params[0]:.3f} winter={best_params[1]:.3f} raid={best_params[2]:.3f}")
    print(f"Avstand: {accepted_dists[best_idx]:.4f}")

    # Lagre best_params
    with open(f"{base_dir}/abc_params.json", "w") as f:
        json.dump({
            "params": best_params.tolist(),
            "dist":   float(accepted_dists[best_idx]),
            "n_accepted": len(accepted_params),
            "obs_n_settlements": float(obs_n),
            "obs_pop":  float(obs_pop),
            "obs_food": float(obs_food),
            "param_names": ["expansion_rate","winter_severity","raid_aggression",
                           "food_per_forest","collapse_thresh","forest_reclaim"],
        }, f, indent=2)

    # ── Kjør 500 sims med beste parametere for alle seeds ─────────────────────
    import time
    for seed_idx in range(seeds):
        print(f"\nSeed {seed_idx}: kjører {args.n_sims} sims...")
        init_grid = np.array(
            detail["initial_states"][seed_idx]["grid"], dtype=np.int32
        ).flatten()

        t0 = time.time()
        grids, _, _, _ = run_batch_with_stats(args.n_sims, init_grid, H, W, best_params.astype(np.float64))
        print(f"  Ferdig på {time.time()-t0:.2f}s")

        pred = grids_to_probs(grids, H, W)
        np.save(f"{out_dir}/seed_{seed_idx}_pred.npy", pred)
        print(f"  Lagret → {out_dir}/seed_{seed_idx}_pred.npy")

    print(f"\nAlt ferdig! Synk tilbake og kjør predict_calibrated.py")