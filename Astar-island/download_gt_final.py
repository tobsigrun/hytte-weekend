"""
download_gt_final.py — Download GT for all completed rounds + rebuild bias.

Run before each round to ensure maximum historical data.

Usage: python download_gt_final.py
"""
import json, os, glob, time
import numpy as np
import requests

from strategy import compute_features, CODE_TO_CLASS, NUM_CLASSES

BASE  = "https://api.ainm.no"
TOKEN = open("token.txt").read().strip()

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def download_round_gt(round_info):
    rid = round_info["id"]
    rnum = round_info["round_number"]
    base_dir = f"data/round_{rnum}"
    os.makedirs(f"{base_dir}/analysis", exist_ok=True)

    init_path = f"{base_dir}/initial_states.json"
    if not os.path.exists(init_path):
        detail = session.get(f"{BASE}/astar-island/rounds/{rid}").json()
        with open(init_path, "w") as f:
            json.dump(detail, f, indent=2)
        time.sleep(0.3)
    else:
        with open(init_path) as f:
            detail = json.load(f)

    seeds_count = detail.get("seeds_count", 5)
    downloaded = 0

    for si in range(seeds_count):
        ana_path = f"{base_dir}/analysis/seed_{si}_analysis.json"
        if os.path.exists(ana_path):
            with open(ana_path) as f:
                existing = json.load(f)
            if existing.get("ground_truth"):
                downloaded += 1
                continue

        try:
            resp = session.get(f"{BASE}/astar-island/analysis/{rid}/{si}")
            if resp.status_code == 200:
                data = resp.json()
                with open(ana_path, "w") as f:
                    json.dump(data, f)
                if data.get("ground_truth"):
                    downloaded += 1
                    print(f"  R{rnum} S{si}: score={data.get('score', '?')}")
                else:
                    print(f"  R{rnum} S{si}: no GT")
            else:
                print(f"  R{rnum} S{si}: {resp.status_code}")
        except Exception as e:
            print(f"  R{rnum} S{si}: error {e}")
        time.sleep(0.3)
    return downloaded


def rebuild_bias():
    gt_counts_by_dist = {}
    gt_counts_total = np.zeros(NUM_CLASSES)
    gt_dynamic_count = 0
    learned_priors = {}
    learned_priors_coastal = {}
    n_seed_rounds = 0

    for ana_file in sorted(glob.glob("data/round_*/analysis/seed_*_analysis.json")):
        rnum = int(ana_file.split("round_")[1].split("/")[0])
        si = int(ana_file.split("seed_")[1].split("_")[0])
        init_path = f"data/round_{rnum}/initial_states.json"
        if not os.path.exists(init_path):
            continue
        with open(ana_file) as f:
            ana = json.load(f)
        gt = ana.get("ground_truth")
        if not gt:
            continue
        with open(init_path) as f:
            detail = json.load(f)
        if si >= len(detail.get("initial_states", [])):
            continue

        state = detail["initial_states"][si]
        W = detail.get("map_width", 40)
        H = detail.get("map_height", 40)
        setts = [s for s in state["settlements"] if s.get("alive", True)]
        feats = compute_features(state["grid"], setts, W, H)
        gt_arr = np.array(gt)
        if gt_arr.ndim != 3 or gt_arr.shape != (H, W, NUM_CLASSES):
            continue

        n_seed_rounds += 1
        for y in range(H):
            for x in range(W):
                cell = state["grid"][y][x]
                if cell == 5 or cell == 10:
                    continue
                ic, db, co, dn = feats[y, x]
                gt_dist = gt_arr[y, x]

                if db not in gt_counts_by_dist:
                    gt_counts_by_dist[db] = np.zeros(NUM_CLASSES)
                gt_counts_by_dist[db] += gt_dist
                gt_counts_total += gt_dist
                gt_dynamic_count += 1

                key = f"{ic}_{db}"
                if key not in learned_priors:
                    learned_priors[key] = np.zeros(NUM_CLASSES)
                learned_priors[key] += gt_dist

                key_c = f"{ic}_{db}_{co}"
                if key_c not in learned_priors_coastal:
                    learned_priors_coastal[key_c] = np.zeros(NUM_CLASSES)
                learned_priors_coastal[key_c] += gt_dist

    gt_dynamic_avg = (gt_counts_total / gt_dynamic_count).tolist() if gt_dynamic_count > 0 else [1/6]*6
    gt_by_dist = {}
    for db, counts in gt_counts_by_dist.items():
        total = counts.sum()
        if total > 0:
            gt_by_dist[str(db)] = (counts / total).tolist()

    lp = {k: (c / c.sum()).tolist() for k, c in learned_priors.items() if c.sum() > 10}
    lpc = {k: (c / c.sum()).tolist() for k, c in learned_priors_coastal.items() if c.sum() > 5}

    bias = {
        "n_seed_rounds": n_seed_rounds,
        "gt_dynamic_avg": gt_dynamic_avg,
        "gt_by_dist_bucket": gt_by_dist,
        "learned_priors": lp,
        "learned_priors_coastal": lpc,
    }
    with open("bias_correction.json", "w") as f:
        json.dump(bias, f, indent=2)

    print(f"\nRebuilt bias_correction.json: {n_seed_rounds} seed-rounds, "
          f"{len(gt_by_dist)} dist buckets, {len(lp)} priors, {len(lpc)} coastal priors")
    return bias


if __name__ == "__main__":
    print("Downloading GT for all completed rounds...")
    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    completed = sorted([r for r in rounds if r["status"] == "completed"],
                      key=lambda r: r["round_number"])
    print(f"Found {len(completed)} completed rounds")

    total = 0
    for r in completed:
        total += download_round_gt(r)
    print(f"\nTotal GT: {total} seed-rounds")

    print("\nScores:")
    my_rounds = session.get(f"{BASE}/astar-island/my-rounds").json()
    for mr in sorted(my_rounds, key=lambda r: r.get("round_number", 0)):
        rn = mr.get("round_number", "?")
        score = mr.get("round_score")
        rank = mr.get("rank", "?")
        ss = mr.get("seed_scores", [])
        if score is not None:
            ss_str = ", ".join(f"{s:.1f}" for s in ss) if ss else "N/A"
            print(f"  R{rn}: {score:.1f} rank={rank} [{ss_str}]")

    print("\nRebuilding bias...")
    rebuild_bias()