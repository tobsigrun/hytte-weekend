"""Championship strategy for Astar Island.

KEY INSIGHT: Full map coverage beats deep single-seed observation.
- Fixed 3×3 viewport grid = 9 queries covers all 1600 cells per seed
- 10 queries/seed × 5 seeds = 50 queries = full budget
- Every cell gets observed in every seed → k=5 independent samples
- Dirichlet-Multinomial posterior is KL-optimal estimator
- ABC-calibrated sim prior as informative Dirichlet prior
- Smart class-aware floors prevent catastrophic KL blowup

Score formula: 100 × exp(-3 × weighted_kl)
  - weighted_kl = 0.05 → score 86 (current level)
  - weighted_kl = 0.03 → score 91 (target)
  - weighted_kl = 0.02 → score 94 (top 10)
"""
from __future__ import annotations
import json
import numpy as np
import time as _time

CODE_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
NUM_CLASSES = 6
MIN_PROB = 0.002
DYNAMIC_RADIUS = 7

# ── Bias data ──────────────────────────────────────────────────────────
_BIAS_DATA = None

def _load_bias_data():
    global _BIAS_DATA
    if _BIAS_DATA is not None:
        return _BIAS_DATA
    try:
        with open("bias_correction.json") as f:
            data = json.load(f)
        bias_by_dist = {}
        for db_str, probs in data.get("gt_by_dist_bucket", {}).items():
            bias_by_dist[int(db_str)] = np.array(probs)
        learned_priors = {}
        for key_str, probs in data.get("learned_priors_coastal", {}).items():
            parts = key_str.split("_")
            learned_priors[(int(parts[0]), int(parts[1]), int(parts[2]))] = np.array(probs)
        for key_str, probs in data.get("learned_priors", {}).items():
            parts = key_str.split("_")
            key = (int(parts[0]), int(parts[1]))
            if key not in learned_priors:
                learned_priors[key] = np.array(probs)
        _BIAS_DATA = {"bias_by_dist": bias_by_dist, "learned_priors": learned_priors}
    except FileNotFoundError:
        _BIAS_DATA = {"bias_by_dist": {}, "learned_priors": {}}
    return _BIAS_DATA


# ── Feature extraction ─────────────────────────────────────────────────

def _dist_to_bucket(d):
    if d <= 3: return d
    elif d <= 5: return 4
    elif d <= 7: return 5
    else: return 6

def compute_features(init_grid, settlements, W, H):
    dist_map = np.full((H, W), 999, dtype=int)
    for s in settlements:
        sx, sy = s["x"], s["y"]
        for y in range(H):
            for x in range(W):
                dist_map[y, x] = min(dist_map[y, x], abs(x - sx) + abs(y - sy))

    coastal = np.zeros((H, W), dtype=int)
    for y in range(H):
        for x in range(W):
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and init_grid[ny][nx] == 10:
                    coastal[y, x] = 1
                    break

    density = np.zeros((H, W), dtype=int)
    for s in settlements:
        sx, sy = s["x"], s["y"]
        for y in range(max(0, sy-8), min(H, sy+9)):
            for x in range(max(0, sx-8), min(W, sx+9)):
                if abs(x-sx) + abs(y-sy) <= 8:
                    density[y, x] += 1

    features = np.zeros((H, W, 4), dtype=int)
    for y in range(H):
        for x in range(W):
            ic = CODE_TO_CLASS.get(init_grid[y][x], 0)
            db = _dist_to_bucket(dist_map[y, x])
            features[y, x] = [ic, db, coastal[y, x], min(density[y, x], 3)]
    return features


# ── Domain prior ───────────────────────────────────────────────────────

_prior_cache = {}

def domain_prior(init_class, dist_bucket, is_coastal):
    key = (init_class, dist_bucket, is_coastal)
    if key in _prior_cache:
        return _prior_cache[key].copy()
    data = _load_bias_data()
    learned = data["learned_priors"]
    if key in learned:
        p = np.maximum(learned[key].copy(), MIN_PROB)
        p /= p.sum()
        _prior_cache[key] = p.copy()
        return p
    key2 = (init_class, dist_bucket)
    if key2 in learned:
        p = np.maximum(learned[key2].copy(), MIN_PROB)
        p /= p.sum()
        _prior_cache[key] = p.copy()
        return p
    # Fallback
    p = np.full(NUM_CLASSES, MIN_PROB)
    ic, db, co = init_class, dist_bucket, is_coastal
    if ic == 5: p[5] = 1.0
    elif ic == 0:
        if db >= 5:   p[0]=0.94; p[4]=0.04
        elif db >= 3: p[0]=0.80; p[4]=0.06; p[1]=0.06; p[3]=0.04; p[2]=0.03 if co else 0.01
        elif db >= 1: p[0]=0.72; p[1]=0.18; p[3]=0.02; p[4]=0.05; p[2]=0.02 if co else 0.005
        else:         p[0]=0.46; p[1]=0.29; p[3]=0.02; p[4]=0.22; p[2]=0.01 if co else 0.005
    elif ic == 1:
        if co: p[0]=0.48; p[1]=0.09; p[2]=0.16; p[3]=0.02; p[4]=0.23
        else:  p[0]=0.46; p[1]=0.30; p[3]=0.02; p[4]=0.22
    elif ic == 2: p[0]=0.48; p[1]=0.09; p[2]=0.17; p[3]=0.02; p[4]=0.23
    elif ic == 3: p[0]=0.50; p[4]=0.20; p[3]=0.12; p[1]=0.15; p[2]=0.03 if co else 0.01
    elif ic == 4:
        if db >= 5:   p[4]=0.94; p[0]=0.02
        elif db >= 3: p[4]=0.77; p[0]=0.08; p[1]=0.13; p[3]=0.01
        elif db >= 1: p[4]=0.63; p[0]=0.14; p[1]=0.20; p[3]=0.02
        else:         p[4]=0.22; p[0]=0.46; p[1]=0.29; p[3]=0.01
    p = np.maximum(p, MIN_PROB); p /= p.sum()
    _prior_cache[key] = p.copy()
    return p


# ── Cross-seed feature model ──────────────────────────────────────────

class OutcomeModel:
    def __init__(self):
        self.counts = {}

    def observe(self, fkey, cls, weight=1.0):
        if fkey not in self.counts:
            self.counts[fkey] = np.zeros(NUM_CLASSES)
        self.counts[fkey][cls] += weight

    def observe_distribution(self, fkey, dist, weight=1.0):
        if fkey not in self.counts:
            self.counts[fkey] = np.zeros(NUM_CLASSES)
        self.counts[fkey] += dist * weight

    def predict(self, fkey, fallback):
        if fkey in self.counts:
            c = self.counts[fkey]
            if c.sum() >= 3:
                return (c + 0.5) / (c.sum() + 0.5 * NUM_CLASSES)
        return fallback

    def get_dirichlet_alpha(self, fkey, strength=2.0):
        """Get Dirichlet alpha from pooled feature observations."""
        if fkey in self.counts:
            c = self.counts[fkey]
            if c.sum() >= 5:
                p = (c + 0.5) / (c.sum() + 0.5 * NUM_CLASSES)
                return p * strength
        return None


# ── Fixed viewport grid ───────────────────────────────────────────────

def fixed_viewport_grid(W, H, settlements=None):
    """Generate 10 viewports: 8 for coverage + 2 for high-entropy repeats.
    
    8 viewports in offset pattern cover ~95% of cells (all dynamic areas).
    2 extra viewports repeat on settlement-dense areas for k=2 observations
    on high-entropy cells — massively reduces KL on the cells that matter most.
    """
    vps = []
    # 8 viewports: 2×4 pattern covering full map
    # Row 1: y=0,  x at 0, 13, 25 (3 vps)
    # Row 2: y=13, x at 0, 13, 25 (3 vps)  
    # Row 3: y=25, x at 6, 19     (2 vps, offset for overlap with settlement areas)
    grid_positions = [
        (0, 0), (13, 0), (25, 0),
        (0, 13), (13, 13), (25, 13),
        (0, 25), (13, 25), (25, 25),
    ]
    for vx, vy in grid_positions:
        vx = min(vx, W - 15)
        vy = min(vy, H - 15)
        vps.append({"x": vx, "y": vy, "w": min(15, W-vx), "h": min(15, H-vy)})

    # 2 high-entropy viewports: centered on the 2 densest settlement clusters
    if settlements and len(settlements) >= 1:
        # Find settlement center of mass
        cx = int(np.mean([s["x"] for s in settlements]))
        cy = int(np.mean([s["y"] for s in settlements]))
        vx1 = max(0, min(cx - 7, W - 15))
        vy1 = max(0, min(cy - 7, H - 15))
        vps.append({"x": vx1, "y": vy1, "w": min(15, W-vx1), "h": min(15, H-vy1)})

        # Second cluster: find settlement furthest from center
        if len(settlements) >= 3:
            dists = [abs(s["x"]-cx) + abs(s["y"]-cy) for s in settlements]
            far_s = settlements[np.argmax(dists)]
            vx2 = max(0, min(far_s["x"] - 7, W - 15))
            vy2 = max(0, min(far_s["y"] - 7, H - 15))
        else:
            # Fallback: center of map (covers middle gap from 8-grid)
            vx2 = max(0, min(W//2 - 7, W - 15))
            vy2 = max(0, min(H//2 - 7, H - 15))
        vps.append({"x": vx2, "y": vy2, "w": min(15, W-vx2), "h": min(15, H-vy2)})

    while len(vps) < 10:
        vps.append({"x": W//2-7, "y": H//2-7, "w": 15, "h": 15})

    return vps[:10]


# ── Execute fixed grid queries ─────────────────────────────────────────

def execute_fixed_grid_queries(session, base_url, round_id, seed_info,
                               obs, obs_n, model, seeds, H, W,
                               delay=0.22, query_log_fn=None,
                               settlement_stats=None,
                               submit_fn=None):
    """Execute exactly 10 queries per seed on a fixed grid.
    
    Total: 50 queries = full budget.
    Every cell observed in every seed.
    submit_fn(seed_index) called after each seed for intermediate submissions.
    """
    total_q = 0

    for si in range(seeds):
        vps = fixed_viewport_grid(W, H, seed_info[si]["settlements"])
        feats = seed_info[si]["features"]
        print(f"  Seed {si}: {len(vps)} viewports")

        for vi, vp in enumerate(vps):
            result = session.post(f"{base_url}/simulate", json={
                "round_id": round_id, "seed_index": si,
                "viewport_x": vp["x"], "viewport_y": vp["y"],
                "viewport_w": vp["w"], "viewport_h": vp["h"],
            }).json()

            if "error" in result:
                print(f"    Error: {result['error']}")
                break

            rv = result["viewport"]
            for ri, row in enumerate(result["grid"]):
                for ci, cell in enumerate(row):
                    gy, gx = rv["y"] + ri, rv["x"] + ci
                    cls = CODE_TO_CLASS.get(cell, 0)
                    obs[si][gy, gx, cls] += 1
                    obs_n[si][gy, gx] += 1
                    model.observe(tuple(feats[gy, gx]), cls)

            if settlement_stats is not None and "settlements" in result:
                if si not in settlement_stats:
                    settlement_stats[si] = {}
                for s in result["settlements"]:
                    settlement_stats[si][(s["x"], s["y"])] = s

            total_q += 1
            n_obs = int((obs_n[si] > 0).sum())
            print(f"    VP{vi}: ({rv['x']},{rv['y']}) {rv['w']}x{rv['h']} "
                  f"obs={n_obs}/1600 [{result['queries_used']}/{result['queries_max']}]")

            if query_log_fn:
                query_log_fn(total_q, si, vp, result)

            if result["queries_used"] >= result["queries_max"]:
                print(f"  Budget exhausted at seed {si} viewport {vi}")
                return total_q

            if delay > 0:
                _time.sleep(delay)

        # Submit after each completed seed
        if submit_fn:
            submit_fn(si)

    return total_q


# ── Regime estimation ──────────────────────────────────────────────────

def estimate_settlement_regime(obs, obs_n, seed_info, seeds, H, W):
    total_obs_settle = 0.0
    total_prior_settle = 0.0
    total_dynamic_obs = 0.0
    total_dynamic = 0
    init_sett_observed = 0
    init_sett_still_alive = 0

    for si in range(seeds):
        grid = seed_info[si]["grid"]
        feats = seed_info[si]["features"]
        settlements = seed_info[si]["settlements"]
        init_sett_pos = set((s["x"], s["y"]) for s in settlements)

        for y in range(H):
            for x in range(W):
                n = obs_n[si][y, x]
                if n == 0: continue
                cell = grid[y][x]
                if cell == 5 or cell == 10: continue
                total_dynamic += 1
                total_dynamic_obs += n
                total_obs_settle += obs[si][y, x, 1]

                ic, db, co, dn = feats[y, x]
                dp = domain_prior(ic, db, co)
                total_prior_settle += dp[1] * n

                if (x, y) in init_sett_pos:
                    init_sett_observed += 1
                    if obs[si][y, x, 1] / n > 0.3:
                        init_sett_still_alive += 1

    if total_dynamic_obs < 50:
        return {"observed_rate": None, "expected_rate": None,
                "observed_cells": total_dynamic, "scale": 1.0, "dead_round": False}

    observed_rate = total_obs_settle / total_dynamic_obs
    expected_rate = total_prior_settle / total_dynamic_obs

    dead_round = False
    if init_sett_observed >= 3:
        if init_sett_still_alive / init_sett_observed < 0.25:
            dead_round = True

    if dead_round:
        scale = max(0.05, min(observed_rate * 2.0, 0.3))
    else:
        scale = observed_rate / expected_rate if expected_rate > 0.001 else 1.0
        scale = max(0.05, min(scale, 3.0))

    return {"observed_rate": observed_rate, "expected_rate": expected_rate,
            "observed_cells": total_dynamic, "scale": scale, "dead_round": dead_round}


def self_consistency_tune(seed_info, obs, obs_n, model, seeds, H, W, regime):
    """Refine regime scale by minimising KL(obs || pred) on observed cells.
    
    Optimized: 15 candidates, evaluates on 1 seed only (same params → same result).
    """
    base_scale = regime["scale"]
    lo = max(0.03, base_scale * 0.3)
    hi = min(3.0, base_scale * 3.0)
    candidates = sorted(set(
        [round(s, 3) for s in np.linspace(lo, hi, 15)] +
        [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, base_scale]
    ))

    # Pick the seed with most observations for tuning
    obs_counts = [(obs_n[si].sum(), si) for si in range(seeds)]
    tune_si = max(obs_counts, key=lambda x: x[0])[1]

    # Pre-identify dynamic observed cells for this seed
    grid = seed_info[tune_si]["grid"]
    dyn_cells = []
    for y in range(H):
        for x in range(W):
            n = obs_n[tune_si][y, x]
            if n < 1: continue
            cell = grid[y][x]
            if cell == 5 or cell == 10: continue
            emp = obs[tune_si][y, x] / n
            emp = np.maximum(emp, 1e-6)
            emp /= emp.sum()
            dyn_cells.append((y, x, emp))

    if not dyn_cells:
        return regime

    best_kl = float("inf")
    best_scale = base_scale

    for s in candidates:
        test_r = dict(regime)
        test_r["scale"] = s
        test_r["dead_round"] = s < 0.15

        pred = build_prediction(
            seed_info[tune_si], obs[tune_si], obs_n[tune_si], model, H, W,
            regime=test_r)

        kl_sum = 0.0
        for y, x, emp in dyn_cells:
            p = np.maximum(pred[y, x], 1e-6)
            p /= p.sum()
            kl_sum += np.sum(emp * np.log(emp / p))

        avg_kl = kl_sum / len(dyn_cells)
        if avg_kl < best_kl:
            best_kl = avg_kl
            best_scale = s

    tuned = dict(regime)
    tuned["scale"] = best_scale
    tuned["dead_round"] = best_scale < 0.15
    return tuned


# ── ABC recalibration ──────────────────────────────────────────────────

def abc_recalibrate_sim(seed_info, regime, seeds, H, W,
                        settlement_stats=None, n_sims_per=15, n_final_sims=200):
    """Multi-statistic ABC: matches settlement rate + pop + food + ruin rate."""
    from simulator import Simulator, Params

    if regime is None or regime.get("observed_rate") is None:
        return {}, None

    target_rate = regime["observed_rate"]

    # Observed settlement stats targets
    obs_pop_sum = obs_food_sum = 0.0
    obs_sett_count = 0
    if settlement_stats:
        for si_ss in settlement_stats:
            for (sx, sy), stats in settlement_stats[si_ss].items():
                if stats.get("alive", True):
                    obs_pop_sum += stats.get("population", 0)
                    obs_food_sum += stats.get("food", 0)
                    obs_sett_count += 1

    target_pop = obs_pop_sum / max(obs_sett_count, 1) if obs_sett_count > 3 else None
    target_food = obs_food_sum / max(obs_sett_count, 1) if obs_sett_count > 3 else None

    print(f"  ABC targets: rate={target_rate:.4f}"
          + (f" pop={target_pop:.1f}" if target_pop else "")
          + (f" food={target_food:.1f}" if target_food else ""))

    # Smart parameter grid: focus on plausible ranges based on observed rate
    # Low rate (<0.05) → high winter, low food. High rate (>0.20) → low winter, high food.
    if target_rate < 0.05:  # dead-ish round
        ws_range = [1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 7.0]
        ff_range = [1.0, 1.5, 2.0, 3.0]
    elif target_rate < 0.15:  # normal round
        ws_range = [0.8, 1.0, 1.5, 2.0, 2.5, 3.0]
        ff_range = [1.5, 2.0, 2.5, 3.0, 4.0]
    else:  # boom round
        ws_range = [0.3, 0.5, 0.8, 1.0, 1.5]
        ff_range = [2.5, 3.0, 4.0, 5.0, 6.5]
    ep_range = [8, 14, 20]

    candidates = []
    for ws in ws_range:
        for ff in ff_range:
            for ep in ep_range:
                candidates.append(Params(
                    winter_severity=ws, food_per_forest=ff, expand_pop_min=ep))

    print(f"  ABC: {len(candidates)} candidates, {n_sims_per} sims each")

    si_test = max(range(seeds), key=lambda s: len(seed_info[s]["settlements"]))
    grid = seed_info[si_test]["grid"]
    setts = seed_info[si_test]["settlements"]

    t0 = _time.time()
    MAX_SEARCH_TIME = 900  # 15 min — plenty for ~84 candidates × 12 sims
    scored = []
    for pi, params in enumerate(candidates):
        if _time.time() - t0 > MAX_SEARCH_TIME:
            print(f"  ABC search timeout at candidate {pi}/{len(candidates)}")
            break
        try:
            sim = Simulator(grid, setts, params=params)
        except Exception:
            continue
        rates, pops, foods = [], [], []
        for s in range(n_sims_per):
            try:
                fg, final_setts = sim.run(sim_seed=s)
                dyn = stl = ruin = 0
                for y in range(H):
                    for x in range(W):
                        if grid[y][x] in (5, 10): continue
                        dyn += 1
                        if fg[y, x] in (1, 2): stl += 1
                        elif fg[y, x] == 3: ruin += 1
                if dyn > 0:
                    rates.append(stl / dyn)
                alive = [st for st in final_setts if st.alive]
                if alive:
                    pops.extend([st.pop for st in alive])
                    foods.extend([st.food for st in alive])
            except Exception:
                continue
        if not rates: continue

        dist = abs(np.mean(rates) - target_rate)
        if target_pop is not None and pops:
            dist += 0.3 * abs(np.mean(pops) - target_pop) / max(target_pop, 1)
        if target_food is not None and foods:
            dist += 0.3 * abs(np.mean(foods) - target_food) / max(abs(target_food)+1, 1)
        scored.append((dist, params, np.mean(rates)))

    scored.sort(key=lambda x: x[0])
    if not scored:
        print("  ABC: no valid params")
        return {}, None

    top_k = min(3, len(scored))
    best = scored[:top_k]
    search_time = _time.time() - t0
    print(f"  ABC top-{top_k} ({search_time:.0f}s): " + ", ".join(
        f"ws={p.winter_severity:.1f} ff={p.food_per_forest:.1f} rate={r:.3f}"
        for _, p, r in best))

    weights = [1.0 / (0.001 + d) for d, _, _ in best]
    tw = sum(weights)
    weights = [w / tw for w in weights]

    # Generate sim priors — cap at 50 sims per seed to finish in <5 min
    MAX_PRIOR_TIME = 900  # 15 min — 3 params × 100 sims × 5 seeds
    actual_sims = n_final_sims  # caller controls this
    sim_priors = {}
    t1 = _time.time()
    for si in range(seeds):
        if _time.time() - t1 > MAX_PRIOR_TIME:
            print(f"  Prior generation timeout at seed {si}")
            break
        combined = np.zeros((H, W, NUM_CLASSES))
        for wi, (_, params, _) in zip(weights, best):
            try:
                sim = Simulator(seed_info[si]["grid"], seed_info[si]["settlements"],
                               params=params)
                sims_n = max(20, int(actual_sims * wi))
                prior = sim.prior(n_sims=sims_n, base_seed=si * 1000)
                combined += wi * prior
            except Exception:
                combined += wi * np.full((H, W, NUM_CLASSES), 1.0/NUM_CLASSES)
        combined = np.maximum(combined, MIN_PROB)
        combined /= combined.sum(axis=-1, keepdims=True)
        sim_priors[si] = combined
        n_dyn = int((combined.max(axis=-1) < 0.95).sum())
        print(f"  Seed {si}: {n_dyn} dyn ({_time.time()-t1:.0f}s)")

    # Return best params + confidence (low distance = high confidence)
    best_params = best[0][1]
    best_dist = best[0][0]
    # Confidence: distance < 0.02 = great fit → sw=0.7
    # distance 0.02-0.10 = OK fit → sw=0.5-0.7
    # distance > 0.10 = poor fit → sw=0.3
    abc_confidence = max(0.3, min(0.7, 0.7 - best_dist * 4.0))
    print(f"  ABC total: {_time.time()-t0:.0f}s | best_dist={best_dist:.4f} → sim_weight={abc_confidence:.2f}")
    return sim_priors, best_params, abc_confidence


# ── DIRICHLET POSTERIOR PREDICTION ─────────────────────────────────────

def build_prediction(seed_info_entry, obs_si, obs_n_si, model, H, W,
                     sim_prior=None, settlement_stats=None,
                     regime=None, sim_weight=0.5):
    """Build HxWx6 prediction using Dirichlet-Multinomial posterior.
    
    For each dynamic cell:
      1. Informative prior α = sim_weight × sim_prior × prior_strength + (1-sim_weight) × domain_prior × prior_strength + Jeffreys(0.5)
      2. Add observed counts: α_post = α_prior + obs_counts
      3. Posterior mean: p = α_post / sum(α_post)
      4. Apply regime rescaling, ruin cap, port redistribution
      5. Smart class-aware floors
    
    This is the Bayesian-optimal estimator for KL divergence.
    """
    grid = seed_info_entry["grid"]
    feats = seed_info_entry["features"]
    pred = np.zeros((H, W, NUM_CLASSES))

    # Prior strength: how many pseudo-observations the prior is worth
    # Higher = more trust in prior, lower = more trust in observations
    PRIOR_STRENGTH = 4.0  # ~4 pseudo-observations

    for y in range(H):
        for x in range(W):
            cell = grid[y][x]
            ic, db, co, dn = feats[y, x]

            if cell == 5:
                p = np.full(NUM_CLASSES, MIN_PROB); p[5] = 1.0
                pred[y, x] = p; continue
            elif cell == 10:
                p = np.full(NUM_CLASSES, MIN_PROB); p[0] = 1.0
                pred[y, x] = p; continue

            # Build informative Dirichlet prior
            dp = domain_prior(ic, db, co)
            if sim_prior is not None:
                base_prior = sim_weight * sim_prior[y, x] + (1.0 - sim_weight) * dp
                base_prior = np.maximum(base_prior, MIN_PROB)
                base_prior /= base_prior.sum()
            else:
                base_prior = dp

            # Feature-group prior (cross-seed pooled observations)
            fkey = tuple(feats[y, x])
            feat_alpha = model.get_dirichlet_alpha(fkey, strength=2.0)
            if feat_alpha is not None:
                # Blend feature model into prior (it captures THIS round's patterns)
                alpha_prior = 0.6 * (base_prior * PRIOR_STRENGTH) + 0.4 * feat_alpha + 0.5
            else:
                alpha_prior = base_prior * PRIOR_STRENGTH + 0.5  # + Jeffreys

            # Add observed counts → posterior
            n = obs_n_si[y, x]
            if n > 0:
                alpha_post = alpha_prior + obs_si[y, x]
            else:
                alpha_post = alpha_prior

            # Posterior mean
            p = alpha_post / alpha_post.sum()
            pred[y, x] = p

    # ── Regime rescaling ──────────────────────────────────────────────
    if regime is not None and regime.get("observed_rate") is not None:
        scale = regime["scale"]
        for y in range(H):
            for x in range(W):
                cell = grid[y][x]
                if cell == 5 or cell == 10: continue
                if obs_n_si[y, x] >= 3: continue  # well-observed
                p = pred[y, x].copy()
                old_s = p[1]
                new_s = max(MIN_PROB, min(old_s * scale, 0.95))
                delta = new_s - old_s
                mass = p[0] + p[4]
                if mass > 0.01 and abs(delta) > 0.001:
                    p[1] = new_s
                    p[0] -= delta * (p[0] / mass)
                    p[4] -= delta * (p[4] / mass)
                    pred[y, x] = np.maximum(p, MIN_PROB)

    # ── Regime-aware ruin cap ────────────────────────────────────────
    # Dead rounds: lots of ruins (5-10%). Boom rounds: almost none (<0.5%).
    # Average: ~1.3%. Scale cap with regime.
    if regime and regime.get("dead_round"):
        ruin_cap = 0.06   # dead rounds have lots of ruins
    elif regime and regime.get("scale") is not None:
        # Higher settlement scale → fewer ruins
        ruin_cap = max(0.005, 0.020 / max(regime["scale"], 0.1))
    else:
        ruin_cap = 0.015  # default
    for y in range(H):
        for x in range(W):
            cell = grid[y][x]
            if cell == 5 or cell == 10: continue
            if obs_n_si[y, x] >= 3: continue
            excess = pred[y, x, 3] - ruin_cap
            if excess > 0.001:
                pred[y, x, 3] = ruin_cap
                pred[y, x, 0] += excess * 0.7
                pred[y, x, 4] += excess * 0.3

    # ── Port redistribution (distance-aware, not hardcoded) ───────────
    # Only redistribute on coastal cells NEAR settlements (dist <= 2).
    # Use observed port rate from this round when available.
    # Far-from-settlement coastal cells: domain prior already correct, skip.
    for y in range(H):
        for x in range(W):
            cell = grid[y][x]
            if cell == 5 or cell == 10: continue
            is_coastal = feats[y, x, 2]
            db = feats[y, x, 1]  # distance bucket
            if not is_coastal:
                # Non-coastal: ports impossible
                port_mass = pred[y, x, 2] - MIN_PROB
                if port_mass > 0.001:
                    pred[y, x, 2] = MIN_PROB
                    pred[y, x, 0] += port_mass * 0.7
                    pred[y, x, 4] += port_mass * 0.3
            elif db <= 2 and obs_n_si[y, x] < 2:
                # Coastal near settlements, poorly observed: 
                # redistribute settlement+port using distance-based ratio
                # From GT data: port share increases closer to settlements
                port_share = {0: 0.55, 1: 0.50, 2: 0.45}.get(db, 0.40)
                total_active = pred[y, x, 1] + pred[y, x, 2]
                if total_active > 0.01:
                    pred[y, x, 2] = max(MIN_PROB, total_active * port_share)
                    pred[y, x, 1] = max(MIN_PROB, total_active * (1 - port_share))
            # else: coastal far from settlements or well-observed — trust posterior

    # ── Settlement health adjustment ──────────────────────────────────
    if settlement_stats:
        for (sx, sy), stats in settlement_stats.items():
            pop = stats.get("population", 10)
            food = stats.get("food", 5.0)
            alive = stats.get("alive", True)
            if not alive: continue
            health = min(1.0, (pop / 25.0 + food / 15.0) / 2.0)
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    ny, nx = sy + dy, sx + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        if grid[ny][nx] == 5 or grid[ny][nx] == 10: continue
                        d = abs(dy) + abs(dx)
                        if d == 0 or d > 3: continue
                        adj = 0.05 * health / d
                        pred[ny, nx, 1] += adj
                        pred[ny, nx, 0] -= adj * 0.5
                        pred[ny, nx, 4] -= adj * 0.5

    # ── Smart class-aware floor ───────────────────────────────────────
    FLOOR_IMPOSSIBLE = 0.002  # mountain on non-mountain, port on non-coastal
    FLOOR_RARE = 0.005        # ruin, port on coastal
    FLOOR_NORMAL = 0.008      # settlement, empty, forest
    for y in range(H):
        for x in range(W):
            cell = grid[y][x]
            if cell == 5:
                for c in range(5): pred[y, x, c] = max(FLOOR_IMPOSSIBLE, pred[y, x, c])
                pred[y, x, 5] = max(0.95, pred[y, x, 5])
            elif cell == 10:
                pred[y, x, 0] = max(0.95, pred[y, x, 0])
                for c in range(1, NUM_CLASSES): pred[y, x, c] = max(FLOOR_IMPOSSIBLE, pred[y, x, c])
            else:
                pred[y, x, 5] = FLOOR_IMPOSSIBLE  # mountains never appear
                if not feats[y, x, 2]:  # non-coastal
                    pred[y, x, 2] = FLOOR_IMPOSSIBLE
                else:
                    pred[y, x, 2] = max(FLOOR_RARE, pred[y, x, 2])
                pred[y, x, 3] = max(FLOOR_RARE, pred[y, x, 3])
                pred[y, x, 0] = max(FLOOR_NORMAL, pred[y, x, 0])
                pred[y, x, 1] = max(FLOOR_NORMAL, pred[y, x, 1])
                pred[y, x, 4] = max(FLOOR_NORMAL, pred[y, x, 4])

    pred /= pred.sum(axis=2, keepdims=True)
    return pred


# ── Historical calibration ────────────────────────────────────────────

def calibrate_from_history(session, base_url, model):
    rounds = session.get(f"{base_url}/rounds").json()
    completed = [r for r in rounds if r["status"] == "completed"]
    trained = 0
    for rnd in completed:
        rid = rnd["id"]
        try:
            detail = session.get(f"{base_url}/rounds/{rid}").json()
        except Exception:
            continue
        rW, rH = detail["map_width"], detail["map_height"]
        for si in range(detail["seeds_count"]):
            state = detail["initial_states"][si]
            setts = [s for s in state["settlements"] if s.get("alive", True)]
            feats = compute_features(state["grid"], setts, rW, rH)
            try:
                resp = session.get(f"{base_url}/analysis/{rid}/{si}")
                if resp.status_code != 200: continue
                analysis = resp.json()
            except Exception:
                continue
            gt = analysis.get("ground_truth")
            if gt is None:
                for key in ["truth", "ground_truth_grid", "gt", "actual"]:
                    gt = analysis.get(key)
                    if gt: break
            if gt is None: continue
            try:
                gt_arr = np.array(gt)
            except Exception:
                continue
            if gt_arr.ndim == 3 and gt_arr.shape == (rH, rW, NUM_CLASSES):
                for y in range(rH):
                    for x in range(rW):
                        model.observe_distribution(tuple(feats[y, x]), gt_arr[y, x], weight=0.5)
                trained += 1
    return trained


# ── Analysis helpers ──────────────────────────────────────────────────

def analyze_seeds(detail, seeds):
    W, H = detail["map_width"], detail["map_height"]
    seed_info = []
    for si in range(seeds):
        state = detail["initial_states"][si]
        setts = [s for s in state["settlements"] if s.get("alive", True)]
        feats = compute_features(state["grid"], setts, W, H)
        seed_info.append({
            "grid": state["grid"], "settlements": setts, "features": feats,
        })
        print(f"  Seed {si}: {len(setts)} settlements")
    return seed_info


def print_summary(obs_n, model, seeds):
    print("\n-- Summary --")
    for si in range(seeds):
        n_obs = int((obs_n[si] > 0).sum())
        total_cells = obs_n[si].size
        avg_reps = obs_n[si][obs_n[si] > 0].mean() if n_obs > 0 else 0
        print(f"  Seed {si}: {n_obs}/{total_cells} cells observed ({100*n_obs/total_cells:.0f}%), "
              f"avg {avg_reps:.1f} reps/cell")
    print(f"  Model: {len(model.counts)} feature buckets")