"""
main.py — bruker Meine sin strategy.py + vår simulator + merged bias_correction.json
"""
import json, os, glob, requests, time
import numpy as np
from datetime import datetime

from strategy import (
    compute_features, OutcomeModel, domain_prior,
    build_prediction, select_best_viewport,
    execute_adaptive_queries, calibrate_from_history,
    analyze_seeds, print_summary, NUM_CLASSES,
    compute_simulator_prior,
)
from simulator import Simulator, Params, CODE_TO_CLASS

BASE  = "https://api.ainm.no"
TOKEN = open("token.txt").read().strip()

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="", settlement_stats=None):
    for si in range(seeds):
        pred = build_prediction(
            seed_info[si], obs[si], obs_n[si], model, H, W,
            sim_prior=sim_priors.get(si),
            settlement_stats=settlement_stats.get(si) if settlement_stats else None,
        )
        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id, "seed_index": si,
            "prediction": pred.tolist(),
        })
        n_obs = int((obs_n[si] > 0).sum())
        print(f"  Seed {si} [{tag}]: {resp.status_code} "
              f"{resp.json().get('status','???')} | {n_obs} obs")
        os.makedirs(f"data/round_{round_num}/submissions", exist_ok=True)
        with open(f"data/round_{round_num}/submissions/s{si}_{tag}.json", "w") as f:
            json.dump({"status": resp.json().get("status"), "seed": si,
                       "tag": tag, "timestamp": datetime.utcnow().isoformat()}, f)
        time.sleep(0.6)


if __name__ == "__main__":
    # ── Finn aktiv runde ──────────────────────────────────────────────
    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    if not active:
        print("Ingen aktiv runde!"); exit()

    round_id  = active["id"]
    round_num = active["round_number"]
    W = active["map_width"]
    H = active["map_height"]
    print(f"Runde #{round_num} | stenger: {active['closes_at']}")

    base_dir = f"data/round_{round_num}"
    os.makedirs(f"{base_dir}/queries", exist_ok=True)
    os.makedirs(f"{base_dir}/submissions", exist_ok=True)

    init_path = f"{base_dir}/initial_states.json"
    if os.path.exists(init_path):
        with open(init_path) as f: detail = json.load(f)
    else:
        detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
        with open(init_path, "w") as f: json.dump(detail, f, indent=2)

    seeds = detail["seeds_count"]
    budget = session.get(f"{BASE}/astar-island/budget").json()
    queries_left = budget["queries_max"] - budget["queries_used"]
    print(f"Budsjett: {budget['queries_used']}/{budget['queries_max']} ({queries_left} igjen)")

    # ── Historisk kalibrering ─────────────────────────────────────────
    model = OutcomeModel()
    print("Historisk kalibrering...")

    # Fra API
    n_api = calibrate_from_history(session, f"{BASE}/astar-island", model)
    print(f"  API: {n_api} seed-runder")

    # Fra disk (runde 1-4 + alle lokale)
    import glob as _glob
    n_disk = 0
    trained_set = set()
    for ana_file in sorted(_glob.glob("data/round_*/analysis/seed_*_analysis.json")):
        rnum2 = int(ana_file.split("round_")[1].split("/")[0])
        si2   = int(ana_file.split("seed_")[1].split("_")[0])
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
        feats2 = compute_features(state2["grid"], setts2, W, H)
        gt_arr = np.array(gt)
        for y in range(H):
            for x in range(W):
                model.observe_distribution(tuple(feats2[y, x]), gt_arr[y, x], weight=0.5)
        trained_set.add((rnum2, si2))
        n_disk += 1
    print(f"  Disk: {n_disk} seed-runder | Total buckets: {len(model.counts)}")

    # ── Analyser seeds ────────────────────────────────────────────────
    seed_info = analyze_seeds(detail, seeds)

    # ── Simulator prior (GRATIS) ──────────────────────────────────────
    print(f"Kjører lokal simulator prior...")
    sim_priors = {}
    for si in range(seeds):
        state = detail["initial_states"][si]
        setts = [s for s in state["settlements"] if s.get("alive", True)]
        try:
            sim = Simulator(state["grid"], setts, params=Params())
            prior = sim.prior(n_sims=30, base_seed=si*1000)
            sim_priors[si] = prior
        except Exception as e:
            print(f"  Seed {si} sim feil: {e}")
            sim_priors[si] = None
        n_dyn = int((sim_priors[si].max(axis=-1) < 0.95).sum()) if sim_priors[si] is not None else 0
        print(f"  Seed {si}: {n_dyn} dynamiske celler")

    # ── Init observasjoner ────────────────────────────────────────────
    obs   = {si: np.zeros((H, W, NUM_CLASSES)) for si in range(seeds)}
    obs_n = {si: np.zeros((H, W)) for si in range(seeds)}
    settlement_stats = {si: {} for si in range(seeds)}

    for si in range(seeds):
        feats = seed_info[si]["features"]
        for fpath in _glob.glob(f"{base_dir}/queries/s{si}_*.json"):
            with open(fpath) as f: q = json.load(f)
            vp = q["viewport"]
            for ri, row in enumerate(q["grid"]):
                for ci, cell in enumerate(row):
                    gy, gx = vp["y"]+ri, vp["x"]+ci
                    if 0<=gy<H and 0<=gx<W:
                        cls = CODE_TO_CLASS.get(int(cell), 0)
                        obs[si][gy,gx,cls] += 1
                        obs_n[si][gy,gx]  += 1
                        model.observe(tuple(feats[gy,gx]), cls)
            for s in q.get("settlements", []):
                settlement_stats[si][(s["x"], s["y"])] = s

    # ── Baseline submission ───────────────────────────────────────────
    print("\nBaseline submission...")
    submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="baseline", settlement_stats=settlement_stats)

    # ── Adaptive queries ──────────────────────────────────────────────
    print(f"\nAdaptive queries ({queries_left})...")

    def save_query(q_num, si, vp, result):
        rv = result["viewport"]
        run_n = len(_glob.glob(f"{base_dir}/queries/s{si}_x{rv['x']}_y{rv['y']}_*.json"))
        fname = f"{base_dir}/queries/s{si}_x{rv['x']}_y{rv['y']}_run{run_n}.json"
        result["_meta"] = {"seed": si, **vp, "q_num": q_num,
                           "timestamp": datetime.utcnow().isoformat()}
        with open(fname, "w") as f: json.dump(result, f, indent=2)
        for s in result.get("settlements", []):
            settlement_stats[si][(s["x"], s["y"])] = s

    def periodic_submit(q_count):
        print(f"  → Submission etter {q_count} queries...")
        submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
                   H, W, round_num, tag=f"q{q_count}", settlement_stats=settlement_stats)

    total_q = execute_adaptive_queries(
        session, f"{BASE}/astar-island", round_id, seed_info,
        obs, obs_n, model, sim_priors,
        seeds, H, W, budget=queries_left, delay=0.22,
        submit_fn=periodic_submit, submit_every=10,
        query_log_fn=save_query,
        settlement_stats=settlement_stats,
    )

    # ── Final submission ──────────────────────────────────────────────
    print(f"\nFinal submission ({total_q} queries)...")
    submit_all(round_id, seeds, seed_info, obs, obs_n, model, sim_priors,
               H, W, round_num, tag="final", settlement_stats=settlement_stats)

    print_summary(obs_n, model, seeds)
    print("Ferdig!")