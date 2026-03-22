import numpy as np
import json, os, glob, requests, time
from datetime import datetime

BASE  = "https://api.ainm.no"
TOKEN = "eyJzdWIiOiI1MGU4ZDYwMy00NmVkLTQ3OTctOWU5OS1lYTFhMWYwMDZkZDkiLCJlbWFpbCI6Im5vcmRieWVzaWd1cmRAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1MTQ0NTZ9.MhBGX6f84uiFi1GkNpZ7A7nl7vr98Or6ne02mrh_CMA"



session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

def find_latest_round_dir():
    dirs = sorted(glob.glob("data/round_*"), key=lambda x: int(x.split("_")[1]))
    return dirs[-1] if dirs else None

base_dir = find_latest_round_dir()
with open(f"{base_dir}/meta.json") as f: meta = json.load(f)
with open(f"{base_dir}/initial_states.json") as f: detail = json.load(f)

round_id = meta["id"]
seeds    = detail["seeds_count"]
H, W     = meta["map_height"], meta["map_width"]

print(f"Runde #{meta['round_number']} | submitter med simulator-predictions...")

for seed_idx in range(seeds):
    fpath = f"{base_dir}/sim_output/seed_{seed_idx}_pred.npy"
    pred  = np.load(fpath)
    pred  = np.maximum(pred, 0.001)
    pred /= pred.sum(axis=-1, keepdims=True)

    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id": round_id, "seed_index": seed_idx,
        "prediction": pred.tolist(),
    })
    print(f"  Seed {seed_idx}: {resp.status_code} {resp.json().get('status','???')}")
    time.sleep(0.6)

print("Ferdig!")