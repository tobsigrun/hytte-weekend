"""
fetch_analysis.py — hent ground truth og scores etter runder er completed.
Kjør dette etter hver runde for å bygge datasett for simulatorkalibrering.

Lagrer:
  data/round_X/analysis/seed_Y_analysis.json  ← prediction + ground truth
  data/round_X/scores.json                    ← scores for alle seeds
"""

import requests, json, os, glob, time
import numpy as np

BASE  = "https://api.ainm.no"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

# ── Hent alle runder med scores ───────────────────────────────────────────────
print("Henter alle runder...")
my_rounds = session.get(f"{BASE}/astar-island/my-rounds").json()

for r in my_rounds:
    round_num = r["round_number"]
    status    = r["status"]
    score     = r.get("round_score")
    print(f"  Runde #{round_num}: {status} | score={score} | submitted={r['seeds_submitted']}/5")

# ── Hent analysis for completed runder ───────────────────────────────────────
for r in my_rounds:
    if r["status"] not in ("completed", "scoring"):
        continue
    if r["seeds_submitted"] == 0:
        continue

    round_num = r["round_number"]
    round_id  = r["id"]
    base_dir  = f"data/round_{round_num}"
    ana_dir   = f"{base_dir}/analysis"
    os.makedirs(ana_dir, exist_ok=True)

    # Lagre scores
    scores_path = f"{base_dir}/scores.json"
    with open(scores_path, "w") as f:
        json.dump({
            "round_number": round_num,
            "round_score":  r.get("round_score"),
            "seed_scores":  r.get("seed_scores"),
            "rank":         r.get("rank"),
            "total_teams":  r.get("total_teams"),
            "queries_used": r.get("queries_used"),
        }, f, indent=2)
    print(f"\nRunde #{round_num} | score={r.get('round_score')} | rank={r.get('rank')}/{r.get('total_teams')}")

    # Hent analysis per seed
    for seed_idx in range(r.get("seeds_submitted", 0)):
        fpath = f"{ana_dir}/seed_{seed_idx}_analysis.json"
        if os.path.exists(fpath):
            print(f"  [cache] seed {seed_idx} analysis allerede lagret")
            continue

        resp = session.get(f"{BASE}/astar-island/analysis/{round_id}/{seed_idx}")
        if resp.status_code != 200:
            print(f"  seed {seed_idx}: {resp.status_code} {resp.text[:100]}")
            continue

        data = resp.json()
        with open(fpath, "w") as f:
            json.dump(data, f, indent=2)

        score = data.get("score")
        print(f"  seed {seed_idx}: score={score} → lagret {fpath}")
        time.sleep(0.3)

# ── Analyser hva simulatoren vår traff og bommet på ──────────────────────────
print("\n=== SIMULATOR KALIBRERING ===")
for round_dir in sorted(glob.glob("data/round_*")):
    ana_dir = f"{round_dir}/analysis"
    if not os.path.exists(ana_dir):
        continue

    round_num = round_dir.split("_")[1]
    sim_dir   = f"{round_dir}/sim_output"

    for ana_file in sorted(glob.glob(f"{ana_dir}/seed_*_analysis.json")):
        seed_idx = int(ana_file.split("seed_")[1].split("_")[0])

        with open(ana_file) as f:
            ana = json.load(f)

        gt   = np.array(ana["ground_truth"])   # H×W×6
        pred = np.array(ana.get("prediction", np.zeros((H,W,6)).tolist()))     # H×W×6
        init = np.array(ana["initial_grid"])   # H×W

        # Finn dynamiske celler (høy entropi i ground truth)
        gt_safe    = np.clip(gt, 1e-10, 1.0)
        entropy    = -(gt_safe * np.log(gt_safe)).sum(axis=-1)  # H×W
        dynamic    = entropy > 0.1

        # Hva er den faktiske fordelingen av utfall for dynamiske celler?
        gt_argmax  = gt.argmax(axis=-1)  # mest sannsynlige klasse
        classes, counts = np.unique(gt_argmax[dynamic], return_counts=True)
        total = counts.sum()

        print(f"\nRunde {round_num} seed {seed_idx} | dynamiske celler: {dynamic.sum()}")
        class_names = ["Empty", "Settlement", "Port", "Ruin", "Forest", "Mountain"]
        for cls, cnt in zip(classes, counts):
            print(f"  {class_names[cls]:12s}: {cnt:4d} ({100*cnt/total:.1f}%)")

        # Sjekk om vi har simulator-output å sammenligne med
        sim_path = f"{sim_dir}/seed_{seed_idx}_pred.npy"
        if os.path.exists(sim_path):
            sim_pred = np.load(sim_path)
            sim_safe = np.clip(sim_pred, 1e-10, 1.0)
            kl_sim   = (gt_safe * np.log(gt_safe / sim_safe)).sum(axis=-1)
            kl_our   = (gt_safe * np.log(gt_safe / np.clip(pred, 1e-10, 1.0))).sum(axis=-1)
            w_kl_sim = (entropy * kl_sim).sum() / entropy.sum() if entropy.sum() > 0 else 0
            w_kl_our = (entropy * kl_our).sum() / entropy.sum() if entropy.sum() > 0 else 0
            print(f"  Weighted KL — vår submission: {w_kl_our:.4f} | simulator: {w_kl_sim:.4f}")

print("\nFerdig! Bruk analysis/-mappene til å kalibrere simulatoren.")