"""
server_run_final.py — Championship pipeline.

1. Historical calibration (free)
2. Quick sim prior with default params (free, 30 sims)
3. Baseline submission → something is always submitted
4. Fixed grid: 10 viewports/seed × 5 seeds = 50 queries covering full map
5. After Q50: regime estimation from full observations
6. ABC recalibration with settlement stats (200 sims/seed)
7. Final Dirichlet posterior prediction with ABC-calibrated prior
8. Resubmit with calibrated predictions

Usage: python3 server_run_final.py
"""
import json, os, glob, requests, time, sys
import numpy as np
from datetime import datetime

from strategy import (
    compute_features, OutcomeModel, domain_prior,
    build_prediction, fixed_viewport_grid,
    execute_fixed_grid_queries, calibrate_from_history,
    analyze_seeds, print_summary, NUM_CLASSES, MIN_PROB,
    estimate_settlement_regime, self_consistency_tune,
    abc_recalibrate_sim, CODE_TO_CLASS,
)
from simulator import Simulator, Params

# ── HTTP session with retry + timeout ─────────────────────────────────
BASE  = "https://api.ainm.no"
TOKEN = open("token.txt").read().strip()

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"
_retry = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=_retry))
_raw_get = session.get
_raw_post = session.post
session.get = lambda *a, **kw: _raw_get(*a, timeout=kw.pop("timeout", 30), **kw)
session.post = lambda *a, **kw: _raw_post(*a, timeout=kw.pop("timeout", 120), **kw)


def submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="", settlement_stats=None,
               regime=None, sim_weight=0.5):
    for si in range(seeds):
        pred = build_prediction(
            seed_info[si], obs[si], obs_n[si], model, H, W,
            sim_prior=sim_priors.get(si),
            settlement_stats=settlement_stats.get(si) if settlement_stats else None,
            regime=regime, sim_weight=sim_weight,
        )
        pred = np.maximum(pred, 0.002)
        pred /= pred.sum(axis=-1, keepdims=True)

        status = "FAILED"
        for attempt in range(3):
            try:
                resp = session.post(f"{BASE}/astar-island/submit", json={
                    "round_id": round_id, "seed_index": si,
                    "prediction": pred.tolist(),
                }, timeout=120)
                rj = resp.json()
                status = rj.get("status", rj.get("error", f"HTTP {resp.status_code}"))
                break
            except Exception as e:
                print(f"    S{si} attempt {attempt+1}: {e}")
                time.sleep(2 ** (attempt + 1))

        n_obs = int((obs_n[si] > 0).sum())
        coverage = 100 * n_obs / (H * W)
        r_str = f"scale={regime['scale']:.3f}" if regime and regime.get('scale') else "no regime"
        print(f"  S{si} [{tag}]: {status} | {n_obs} obs ({coverage:.0f}%) | {r_str}")

        os.makedirs(f"data/round_{round_num}/submissions", exist_ok=True)
        try:
            with open(f"data/round_{round_num}/submissions/s{si}_{tag}.json", "w") as f:
                json.dump({"status": status, "seed": si, "tag": tag,
                           "timestamp": datetime.utcnow().isoformat()}, f)
        except Exception:
            pass
        time.sleep(0.6)


if __name__ == "__main__":
    t_start = time.time()

    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    if not active:
        print("No active round!"); sys.exit(0)

    round_id  = active["id"]
    round_num = active["round_number"]
    W, H = active["map_width"], active["map_height"]
    print(f"=== Round #{round_num} | {W}x{H} | closes: {active['closes_at']} ===")

    base_dir = f"data/round_{round_num}"
    os.makedirs(f"{base_dir}/queries", exist_ok=True)
    os.makedirs(f"{base_dir}/submissions", exist_ok=True)

    # Load initial states
    init_path = f"{base_dir}/initial_states.json"
    if os.path.exists(init_path):
        with open(init_path) as f: detail = json.load(f)
    else:
        detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
        with open(init_path, "w") as f: json.dump(detail, f, indent=2)

    seeds = detail["seeds_count"]
    budget_resp = session.get(f"{BASE}/astar-island/budget").json()
    queries_left = budget_resp["queries_max"] - budget_resp["queries_used"]
    print(f"Budget: {budget_resp['queries_used']}/{budget_resp['queries_max']} ({queries_left} left)")

    # ── Historical calibration ────────────────────────────────────────
    model = OutcomeModel()
    print("\n[1/6] Historical calibration...")
    n_api = calibrate_from_history(session, f"{BASE}/astar-island", model)
    print(f"  API: {n_api} seed-rounds")

    n_disk = 0
    trained_set = set()
    for ana_file in sorted(glob.glob("data/round_*/analysis/seed_*_analysis.json")):
        rnum2 = int(ana_file.split("round_")[1].split("/")[0])
        si2 = int(ana_file.split("seed_")[1].split("_")[0])
        if (rnum2, si2) in trained_set: continue
        init_p = f"data/round_{rnum2}/initial_states.json"
        if not os.path.exists(init_p): continue
        with open(ana_file) as f: ana = json.load(f)
        gt = ana.get("ground_truth")
        if not gt: continue
        with open(init_p) as f: d2 = json.load(f)
        if si2 >= len(d2.get("initial_states", [])): continue
        state2 = d2["initial_states"][si2]
        setts2 = [s for s in state2["settlements"] if s.get("alive", True)]
        rW2, rH2 = d2.get("map_width", W), d2.get("map_height", H)
        feats2 = compute_features(state2["grid"], setts2, rW2, rH2)
        gt_arr = np.array(gt)
        if gt_arr.ndim == 3 and gt_arr.shape == (rH2, rW2, NUM_CLASSES):
            for y in range(rH2):
                for x in range(rW2):
                    model.observe_distribution(tuple(feats2[y, x]), gt_arr[y, x], weight=0.5)
            trained_set.add((rnum2, si2))
            n_disk += 1
    print(f"  Disk: {n_disk} | Buckets: {len(model.counts)}")

    # ── Analyze seeds ─────────────────────────────────────────────────
    print("\n[2/6] Analyzing seeds...")
    seed_info = analyze_seeds(detail, seeds)

    # ── Quick sim prior ───────────────────────────────────────────────
    print("\n[3/6] Quick sim prior (30 sims, default params)...")
    sim_priors = {}
    for si in range(seeds):
        t0 = time.time()
        try:
            sim = Simulator(seed_info[si]["grid"], seed_info[si]["settlements"], params=Params())
            sim_priors[si] = sim.prior(n_sims=30, base_seed=si * 1000)
        except Exception as e:
            print(f"  S{si} error: {e}"); sim_priors[si] = None
        n_dyn = int((sim_priors[si].max(axis=-1) < 0.95).sum()) if sim_priors[si] is not None else 0
        print(f"  S{si}: {n_dyn} dyn ({time.time()-t0:.1f}s)")

    # ── Load existing observations ────────────────────────────────────
    obs   = {si: np.zeros((H, W, NUM_CLASSES)) for si in range(seeds)}
    obs_n = {si: np.zeros((H, W)) for si in range(seeds)}
    settlement_stats = {si: {} for si in range(seeds)}

    for si in range(seeds):
        feats = seed_info[si]["features"]
        for fpath in glob.glob(f"{base_dir}/queries/s{si}_*.json"):
            with open(fpath) as f: q = json.load(f)
            vp = q["viewport"]
            for ri, row in enumerate(q["grid"]):
                for ci, cell in enumerate(row):
                    gy, gx = vp["y"]+ri, vp["x"]+ci
                    if 0 <= gy < H and 0 <= gx < W:
                        cls = CODE_TO_CLASS.get(int(cell), 0)
                        obs[si][gy,gx,cls] += 1
                        obs_n[si][gy,gx] += 1
                        model.observe(tuple(feats[gy,gx]), cls)
            for s in q.get("settlements", []):
                settlement_stats[si][(s["x"], s["y"])] = s

    existing_obs = sum(int((obs_n[si] > 0).sum()) for si in range(seeds))
    print(f"  Existing: {existing_obs} cells from disk")

    # ── Baseline submission (always have something in) ────────────────
    regime = None
    if existing_obs > 200:
        regime = estimate_settlement_regime(obs, obs_n, seed_info, seeds, H, W)

    print(f"\n[3.5/6] Baseline submission ({time.time()-t_start:.0f}s)...")
    submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="baseline",
               settlement_stats=settlement_stats, regime=regime, sim_weight=0.3)

    if queries_left <= 0:
        print("No queries — jumping to ABC resubmit...")
    else:
        # ── FIXED GRID QUERIES ────────────────────────────────────────
        print(f"\n[4/6] Fixed grid queries ({queries_left} available)...")
        print(f"  Strategy: 10 viewports/seed × 5 seeds = full coverage")

        def save_query(q_num, si, vp, result):
            rv = result["viewport"]
            run_n = len(glob.glob(f"{base_dir}/queries/s{si}_x{rv['x']}_y{rv['y']}_*.json"))
            fname = f"{base_dir}/queries/s{si}_x{rv['x']}_y{rv['y']}_run{run_n}.json"
            result["_meta"] = {"seed": si, **vp, "q_num": q_num,
                               "timestamp": datetime.utcnow().isoformat()}
            with open(fname, "w") as f: json.dump(result, f, indent=2)
            for s in result.get("settlements", []):
                settlement_stats[si][(s["x"], s["y"])] = s

        def after_seed(completed_si):
            """Submit after each seed completes — always have latest predictions in."""
            r = estimate_settlement_regime(obs, obs_n, seed_info, seeds, H, W)
            r_str = f"rate={r['observed_rate']:.4f} scale={r['scale']:.3f}" if r.get('observed_rate') else "N/A"
            print(f"  → After seed {completed_si}: regime {r_str}")
            submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
                       H, W, round_num, tag=f"after_s{completed_si}",
                       settlement_stats=settlement_stats, regime=r, sim_weight=0.3)

        total_q = execute_fixed_grid_queries(
            session, f"{BASE}/astar-island", round_id, seed_info,
            obs, obs_n, model, seeds, H, W,
            delay=0.22, query_log_fn=save_query,
            settlement_stats=settlement_stats,
            submit_fn=after_seed,
        )
        print(f"  Queries used: {total_q} ({time.time()-t_start:.0f}s)")

        # Check coverage
        for si in range(seeds):
            n_obs = int((obs_n[si] > 0).sum())
            print(f"  S{si}: {n_obs}/{H*W} cells ({100*n_obs/(H*W):.0f}% coverage)")

    # ── Regime estimation from full observations ──────────────────────
    print(f"\n[5/6] Regime estimation + self-consistency tuning...")
    regime = estimate_settlement_regime(obs, obs_n, seed_info, seeds, H, W)
    if regime.get("observed_rate") is not None:
        base_scale = regime["scale"]
        regime = self_consistency_tune(seed_info, obs, obs_n, model, seeds, H, W, regime)
        print(f"  Rate: {regime['observed_rate']:.4f} | Scale: {base_scale:.3f} → {regime['scale']:.3f} | "
              f"Dead: {regime['dead_round']}")
    else:
        print("  Not enough observations for regime")

    # ── ABC recalibration ─────────────────────────────────────────────
    print(f"\n[6/6] ABC recalibration ({time.time()-t_start:.0f}s)...")
    abc_done = False
    abc_sw = 0.3  # default sim_weight without ABC
    if regime.get("observed_rate") is not None:
        try:
            abc_priors, best_params, abc_confidence = abc_recalibrate_sim(
                seed_info, regime, seeds, H, W,
                settlement_stats=settlement_stats,
                n_sims_per=12, n_final_sims=100,
            )
            if abc_priors:
                abc_done = True
                abc_sw = abc_confidence  # data-driven sim_weight
                sim_priors = abc_priors
                print(f"  ABC priors installed (sim_weight={abc_sw:.2f})")
        except Exception as e:
            print(f"  ABC failed: {e}")

    # ── Final submission ──────────────────────────────────────────────
    sw = abc_sw if abc_done else 0.3
    print(f"\n=== Final submission (sim_weight={sw:.2f}, {time.time()-t_start:.0f}s) ===")
    submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="final",
               settlement_stats=settlement_stats, regime=regime,
               sim_weight=sw)

    # ── Save state ────────────────────────────────────────────────────
    with open(f"{base_dir}/run_state.json", "w") as f:
        json.dump({
            "round_id": round_id, "round_num": round_num,
            "queries_used": budget_resp["queries_used"] + (50 - queries_left),
            "regime": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                       for k, v in (regime or {}).items()},
            "abc_done": abc_done,
            "timestamp": datetime.utcnow().isoformat(),
            "elapsed_seconds": time.time() - t_start,
        }, f, indent=2, default=str)

    print_summary(obs_n, model, seeds)
    print(f"\n=== Done! {time.time()-t_start:.0f}s ({(time.time()-t_start)/60:.1f} min) ===")