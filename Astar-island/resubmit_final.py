"""
resubmit_final.py — Zero-query resubmit with heavy ABC.

Usage:
  python3 resubmit_final.py              # auto regime
  python3 resubmit_final.py --scale 0.3  # manual override
"""
import json, os, glob, sys, time
import numpy as np
import requests
from datetime import datetime

from strategy import (
    compute_features, OutcomeModel, domain_prior,
    build_prediction, NUM_CLASSES, MIN_PROB,
    estimate_settlement_regime, self_consistency_tune,
    calibrate_from_history,
    analyze_seeds, print_summary, abc_recalibrate_sim, CODE_TO_CLASS,
)
from simulator import Simulator, Params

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

if __name__ == "__main__":
    manual_scale = None
    if "--scale" in sys.argv:
        manual_scale = float(sys.argv[sys.argv.index("--scale") + 1])
        print(f"Manual scale: {manual_scale}")

    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    if not active: print("No active round!"); sys.exit(0)

    round_id = active["id"]
    round_num = active["round_number"]
    W, H = active["map_width"], active["map_height"]
    print(f"Round #{round_num} | {W}x{H}")

    base_dir = f"data/round_{round_num}"
    detail_path = f"{base_dir}/initial_states.json"
    if not os.path.exists(detail_path):
        detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
        os.makedirs(base_dir, exist_ok=True)
        with open(detail_path, "w") as f: json.dump(detail, f, indent=2)
    else:
        with open(detail_path) as f: detail = json.load(f)
    seeds = detail["seeds_count"]

    # Calibration
    model = OutcomeModel()
    n_api = calibrate_from_history(session, f"{BASE}/astar-island", model)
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
    print(f"Cal: {n_api} API + {n_disk} disk | {len(model.counts)} buckets")

    seed_info = analyze_seeds(detail, seeds)

    # Load obs
    obs = {si: np.zeros((H, W, NUM_CLASSES)) for si in range(seeds)}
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
                        obs[si][gy,gx,cls] += 1; obs_n[si][gy,gx] += 1
                        model.observe(tuple(feats[gy,gx]), cls)
            for s in q.get("settlements", []):
                settlement_stats[si][(s["x"], s["y"])] = s

    total_obs = sum(int((obs_n[si] > 0).sum()) for si in range(seeds))
    print(f"Obs: {total_obs} cells")

    # Regime
    regime = estimate_settlement_regime(obs, obs_n, seed_info, seeds, H, W)
    if regime.get("observed_rate") is not None:
        base_scale = regime["scale"]
        regime = self_consistency_tune(seed_info, obs, obs_n, model, seeds, H, W, regime)
        print(f"Regime: rate={regime['observed_rate']:.4f} scale={base_scale:.3f} → {regime['scale']:.3f}")
    if manual_scale is not None:
        regime["scale"] = manual_scale
        regime["dead_round"] = manual_scale < 0.15
        print(f"  Manual override: scale={manual_scale}")

    # ABC
    print("ABC recalibration...")
    sim_priors = {}
    sw = 0.3
    try:
        abc_priors, _, abc_confidence = abc_recalibrate_sim(
            seed_info, regime, seeds, H, W,
            settlement_stats=settlement_stats,
            n_sims_per=12, n_final_sims=100)
        if abc_priors:
            sim_priors = abc_priors
            sw = abc_confidence
    except Exception as e:
        print(f"  ABC failed: {e}")
    if not sim_priors:
        for si in range(seeds):
            try:
                sim = Simulator(seed_info[si]["grid"], seed_info[si]["settlements"], params=Params())
                sim_priors[si] = sim.prior(n_sims=30, base_seed=si*1000)
            except Exception: sim_priors[si] = None

    # Submit
    print(f"\nSubmitting (sw={sw})...")
    for si in range(seeds):
        pred = build_prediction(
            seed_info[si], obs[si], obs_n[si], model, H, W,
            sim_prior=sim_priors.get(si),
            settlement_stats=settlement_stats.get(si, {}),
            regime=regime, sim_weight=sw)
        pred = np.maximum(pred, 0.002)
        pred /= pred.sum(axis=-1, keepdims=True)
        for attempt in range(3):
            try:
                resp = session.post(f"{BASE}/astar-island/submit", json={
                    "round_id": round_id, "seed_index": si,
                    "prediction": pred.tolist()}, timeout=120)
                print(f"  S{si}: {resp.json().get('status', resp.status_code)}")
                break
            except Exception as e:
                print(f"  S{si} attempt {attempt+1}: {e}")
                time.sleep(2)
        time.sleep(0.6)

    print_summary(obs_n, model, seeds)
    print("Done!")