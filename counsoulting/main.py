"""
Tripletex AI Agent — NM i AI 2026
"""
import base64
import logging
import os
import time
import traceback
from pathlib import Path
import asyncio

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from agent import run_agent
from task_db import get_stats, get_all, set_leaderboard, get_leaderboard

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("main")

class StripPathMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Strip trailing spaces and dots from path (competition platform bug)
        scope = request.scope
        clean = scope["path"].rstrip(". ")
        if not clean:
            clean = "/"
        scope["path"] = clean
        scope["raw_path"] = clean.encode()
        return await call_next(request)

app = FastAPI(title="Tripletex NM Agent")
app.add_middleware(StripPathMiddleware)
TMP = Path("/tmp/tripletex")
TMP.mkdir(exist_ok=True)


@app.on_event("startup")
def startup():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        log.error("ANTHROPIC_API_KEY not set!")
    else:
        s = get_stats()
        log.info(
            f"✅ Agent ready | tasks seen: {s['unique_tasks_seen']} | "
            f"solved: {s['tasks_solved']} | lb mapped: {s['leaderboard_mapped']} | "
            f"score: {s['estimated_score']}"
        )


@app.post("/")
@app.post("/solve")
async def solve(request: Request):
    t0 = time.time()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"status": "completed"})

    prompt = body.get("prompt", "")
    files = body.get("files", [])
    creds = body.get("tripletex_credentials", {})
    base_url = creds.get("base_url", "")
    token = creds.get("session_token", "")

    log.info("=" * 60)
    log.info(f"TASK: {prompt[:150]}")
    log.info("=" * 60)

    saved_files = []
    for f in files:
        try:
            raw = base64.b64decode(f["content_base64"])
            dest = TMP / f["filename"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            saved_files.append({"filename": f["filename"],
                                 "path": str(dest),
                                 "mime_type": f["mime_type"]})
        except Exception as e:
            log.warning(f"File error: {e}")

    try:
        await asyncio.wait_for(
            run_agent(prompt, saved_files, base_url, token),
            timeout=270  # 4.5 min — gir 30 sek buffer
        )
        log.info(f"✅ {time.time()-t0:.1f}s")
    except asyncio.TimeoutError:
        log.warning(f"⏰ Timeout etter 270s — returnerer completed")
    except Exception as e:
        log.error(f"Error: {e}\n{traceback.format_exc()}")

    return JSONResponse({"status": "completed"})  # ALLTID



@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "db": get_stats()}


@app.get("/tasks")
def view_tasks():
    return get_all()


@app.delete("/tasks")
def clear_tasks():
    from task_db import DB_FILE
    if DB_FILE.exists():
        DB_FILE.unlink()
    return {"status": "cleared"}


@app.get("/leaderboard")
def view_leaderboard():
    """Se alle leaderboard-koblinger og scorer."""
    lb = get_leaderboard()
    stats = get_stats()
    return {"leaderboard": lb, "estimated_total_score": stats["estimated_score"]}


@app.post("/leaderboard/{num}")
async def map_leaderboard(num: int, request: Request):
    """
    Koble leaderboard-tasknummer til intern task_id, og lagre score.

    Body (JSON):
      { "task_id": "task_20260321_123456", "score": 3.5 }
      score er valgfritt — kan settes inn etterpå.
    """
    body = await request.json()
    task_id = body.get("task_id", "")
    score = body.get("score")  # None hvis ikke oppgitt
    if not task_id:
        return JSONResponse({"error": "task_id required"}, status_code=400)
    set_leaderboard(num, task_id, score)
    return {"status": "ok", "leaderboard_num": num, "task_id": task_id, "score": score}


@app.get("/dashboard")
def dashboard():
    from fastapi.responses import HTMLResponse
    data = get_all()
    tasks = data.get("tasks", {})
    lb = data.get("leaderboard", {})

    # Bygg omvendt mapping: task_id → leaderboard-info
    lb_by_task = {}
    for num, entry in lb.items():
        tid = entry.get("task_id", "")
        lb_by_task[tid] = {
            "num": num,
            "best_score": entry.get("best_score"),
        }

    stats = get_stats()
    rows = ""
    for tid, t in sorted(tasks.items()):
        runs = t.get("runs", [])
        best = t.get("best_write_calls", "—")
        solved = "✅" if t.get("best_sequence") else "❌"
        last_errs = runs[-1].get("errors", [])[:2] if runs else []
        seq = " → ".join(f"{s['method']} {s['endpoint'][:28]}" for s in (t.get("best_sequence") or []))
        err_html = "<br>".join(f"<span style='color:#f87'>⚠ {e[:80]}</span>" for e in last_errs)

        lb_info = lb_by_task.get(tid)
        if lb_info:
            score_str = f"<b style='color:#ffd700'>#{lb_info['num']}</b>"
            if lb_info["best_score"] is not None:
                score_str += f"<br><span style='color:#6f6'>{lb_info['best_score']:.1f}p</span>"
        else:
            score_str = "<span style='color:#555'>—</span>"

        rows += f"""<tr>
          <td>{solved}</td>
          <td style='font-size:10px;color:#aaa'>{tid[-15:]}</td>
          <td style='max-width:220px;font-size:11px'>{t.get('prompt_example','')[:100]}</td>
          <td style='font-size:10px;color:#6cf'>{t.get('signature','')[:60]}</td>
          <td style='text-align:center'>{len(runs)}</td>
          <td style='text-align:center;color:#6f6'>{best}</td>
          <td style='text-align:center'>{score_str}</td>
          <td style='font-size:10px;color:#8cf'>{seq[:90]}</td>
          <td style='font-size:10px'>{err_html}</td>
        </tr>"""

    html = f"""<!DOCTYPE html><html>
<head><title>Task DB</title>
<style>
body{{background:#0d1117;color:#e6edf3;font-family:monospace;padding:20px}}
h1{{color:#58a6ff}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th{{background:#161b22;color:#8b949e;padding:8px;text-align:left;position:sticky;top:0}}
td{{padding:5px 8px;border-bottom:1px solid #21262d;vertical-align:top}}
tr:hover td{{background:#161b22}}
.s{{display:inline-block;background:#161b22;padding:8px 16px;margin:4px;border-radius:6px}}
.s span{{color:#58a6ff;font-size:20px;font-weight:bold}}
</style></head>
<body>
<h1>🧠 Task DB — NM i AI 2026</h1>
<div>
<div class='s'>Seen: <span>{len(tasks)}</span></div>
<div class='s'>Solved: <span>{sum(1 for t in tasks.values() if t.get('best_sequence'))}</span></div>
<div class='s'>Runs: <span>{sum(len(t.get('runs',[])) for t in tasks.values())}</span></div>
<div class='s'>LB mapped: <span>{stats['leaderboard_mapped']}</span></div>
<div class='s' style='border:1px solid #ffd700'>Score: <span style='color:#ffd700'>{stats['estimated_score']}</span></div>
</div><br>
<table>
<tr><th></th><th>ID</th><th>Prompt</th><th>Signature</th><th>Runs</th><th>Writes</th><th>LB#/Score</th><th>Best sequence</th><th>Errors</th></tr>
{rows}
</table>
<br><small style='color:#555'>
Koble task til leaderboard: POST /leaderboard/&lt;num&gt; med body {{"task_id":"task_xxx","score":3.5}}
</small>
</body></html>"""
    return HTMLResponse(html)