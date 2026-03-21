"""
Task database — recognizes tasks across languages/datasets, learns from each run.

Core idea:
- Strip variable parts (names, amounts, dates) from prompt → "signature"
- Same task in any of 7 languages → nearly identical signature
- Compare signatures (SequenceMatcher) to find prior runs
- Learn best sequence when run completes with 0 errors
"""

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

log = logging.getLogger(__name__)
DB_FILE = Path(os.environ.get("TASK_DB_FILE", "task_db.json"))
_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Normalisation — strips variable data, maps keywords across 7 languages
# ---------------------------------------------------------------------------

_NAME_PATTERN = re.compile(
    r'\b([A-ZÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÄËÏÖÜÃÕÇØÅÆ][a-záéíóúàèìòùâêîôûäëïöüãõçøåæ]+'
    r'(?:\s+[A-ZÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÄËÏÖÜÃÕÇØÅÆ][a-záéíóúàèìòùâêîôûäëïöüãõçøåæ]+)+)\b'
)
_EMAIL_PATTERN    = re.compile(r'\S+@\S+\.\S+')
_AMOUNT_PATTERN   = re.compile(r'\b\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?\s*(?:NOK|kr|EUR|USD)?\b')
_ORGNUM_PATTERN   = re.compile(r'\b\d{9}\b')
_DATE_PATTERN     = re.compile(r'\b\d{4}-\d{2}-\d{2}\b|\b\d{2}\.\d{2}\.\d{4}\b')
_NUMBER_PATTERN   = re.compile(r'\b\d+\b')
_PRODNUM_PATTERN  = re.compile(r'\(?\b\d{3,5}\b\)?')

_LANG_MAP = [
    # Must come FIRST — specific before generic
    (r'(ciclo de vida completo|vollständigen projektzyklus|complete project lifecycle|ciclo completo del proyecto|cycle de vie complet du projet)', 'full_project_lifecycle'),
    (r'(registe horas|erfassen sie stunden|register hours|registrer timer|enregistrer heures|registra horas)', 'register_hours'),
    (r'(custo de supplier|lieferantenkosten|supplier cost|leverandørkostnad|coût fournisseur|costo proveedor)', 'supplier_cost'),
    (r'(crie uma invoice|erstellen sie eine kundenrechnung|create customer invoice|opprett kundefaktura|créer une facture client|crear factura cliente)', 'create_customer_invoice'),
    (r'\b(orçamento|budget|presupuesto|budsjett)\b', 'budget'),
    (r'\b(ansatt|ansat|mitarbeiter|empleado|funcionário|employé|tilsett)\b', 'employee'),
    (r'\b(kunde|klient|auftraggeber|cliente|client)\b', 'customer'),
    (r'\b(leverandør|lieferant|fournisseur|proveedor|fornecedor)\b', 'supplier'),
    (r'\b(faktura|rechnung|facture|factura|fatura)\b', 'invoice'),
    (r'\b(betaling|zahlung|paiement|pago|pagamento)\b', 'payment'),
    (r'\b(opprett|erstell|créer|crear|criar|registrer|lag|opret)\b', 'create'),
    (r'\b(slett|fjern|löschen|supprimer|eliminar|excluir)\b', 'delete'),
    (r'\b(oppdater|endre|aktualisier|modifier|actualizar|atualizar)\b', 'update'),
    (r'\b(prosjekt|projekt|projet|proyecto|projeto)\b', 'project'),
    (r'\b(avdeling|abteilung|département|departamento)\b', 'department'),
    (r'\b(reiseregning|reisekost|frais de voyage|gastos de viaje|despesas de viagem)\b', 'travel_expense'),
    (r'\b(lønn|lønnskjøring|gehalt|salaire|salario|salário)\b', 'salary'),
    (r'\b(kreditnota|gutschrift|note de crédit|nota de crédito)\b', 'credit_note'),
    (r'\b(produkt|vare|artikel|produit|producto|produto)\b', 'product'),
    (r'\b(timer|stunden|heures|horas)\b', 'hours'),
    (r'\b(ordre|bestellung|commande|pedido)\b', 'order'),
    (r'\b(kontoadministrator|administrator|administrateur|administrador)\b', 'administrator'),
    (r'\b(reise|voyage|viaje|viagem|reisen)\b', 'travel'),
]
_LANG_PATTERNS = [(re.compile(p, re.IGNORECASE), r) for p, r in _LANG_MAP]


def normalize(prompt: str) -> str:
    """Strip variable data and normalise keywords across all 7 competition languages."""
    p = prompt.lower()
    p = _EMAIL_PATTERN.sub('EMAIL', p)
    p = _ORGNUM_PATTERN.sub('ORGNUM', p)
    p = _DATE_PATTERN.sub('DATE', p)
    p = _AMOUNT_PATTERN.sub('AMOUNT', p)
    p = _NAME_PATTERN.sub('NAME', p)
    p = _PRODNUM_PATTERN.sub('NUM', p)
    p = _NUMBER_PATTERN.sub('N', p)
    for pattern, replacement in _LANG_PATTERNS:
        p = pattern.sub(replacement, p)
    p = re.sub(r'\s+', ' ', p).strip()
    return p


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# ---------------------------------------------------------------------------
# Database I/O
# ---------------------------------------------------------------------------

def _load() -> dict:
    if DB_FILE.exists():
        try:
            return json.loads(DB_FILE.read_text())
        except Exception:
            pass
    return {"tasks": {}, "leaderboard": {}}


def _save(data: dict) -> None:
    try:
        DB_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    except Exception as e:
        log.error(f"DB save failed: {e}")


# ---------------------------------------------------------------------------
# Task lookup / registration
# ---------------------------------------------------------------------------

def find_or_create(prompt: str, threshold: float = 0.55) -> tuple[str, bool]:
    """
    Find matching task by signature similarity, or create a new entry.
    Returns (task_id, is_new).
    """
    sig = normalize(prompt)
    with _lock:
        data = _load()
        best_id, best_score = None, 0.0
        for task_id, task in data.get("tasks", {}).items():
            s = _similarity(sig, task["signature"])
            if s > best_score:
                best_score, best_id = s, task_id

        if best_score >= threshold and best_id:
            log.info(f"Task match: {best_id} (similarity={best_score:.2f})")
            return best_id, False

        # New task
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:19]
        task_id = f"task_{ts}"
        data.setdefault("tasks", {})[task_id] = {
            "signature": sig,
            "prompt_example": prompt[:200],
            "runs": [],
            "best_sequence": None,
            "best_write_calls": None,
            "known_failures": [],
            "first_seen": datetime.now(timezone.utc).isoformat(),
        }
        _save(data)
        log.info(f"New task registered: {task_id}")
        return task_id, True


def get_context(task_id: str) -> str:
    """
    Build a context string (injected into the LLM prompt) from task history.
    Returns empty string if the task has no useful history yet.
    """
    with _lock:
        data = _load()
        task = data.get("tasks", {}).get(task_id)
        if not task:
            return ""

    runs = task.get("runs", [])
    if not runs and not task.get("best_sequence"):
        return ""

    lines = [f"\n## TASK SEEN BEFORE ({len(runs)} prior run(s))\n"]

    if task.get("best_sequence"):
        lines.append(f"BEST KNOWN SEQUENCE ({task['best_write_calls']} write calls, 0 errors):")
        for s in task["best_sequence"]:
            lines.append(f"  {s['method']} {s['path']}")
        lines.append("Follow this sequence exactly — it worked perfectly before.\n")

    if task.get("known_failures"):
        lines.append("KNOWN FAILURES — avoid these:")
        for f in task["known_failures"][-5:]:
            lines.append(f"  - {f}")
        lines.append("")

    if runs:
        last = runs[-1]
        lines.append(
            f"Last run: write_calls={last['write_calls']}, "
            f"error_calls={last['error_calls']}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Recording results
# ---------------------------------------------------------------------------

def record_run(
    task_id: str,
    steps: list[dict],
    write_calls: int,
    error_calls: int,
    errors: list[str],
) -> None:
    """Persist the result of one execution run for a task."""
    with _lock:
        data = _load()
        task = data.get("tasks", {}).get(task_id)
        if not task:
            return

        # Normalise paths for storage (strip concrete IDs)
        clean_steps = []
        for s in steps:
            path = re.sub(r'/\d{5,}', '/{id}', s.get("path", ""))
            path = re.sub(r'(employeeId|customerId|projectId)=\d+', r'\1={id}', path)
            clean_steps.append({"method": s.get("method", ""), "path": path})

        run = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "write_calls": write_calls,
            "error_calls": error_calls,
            "errors": errors[:5],
            "steps": clean_steps,
        }
        task.setdefault("runs", []).append(run)
        task["runs"] = task["runs"][-20:]

        # Update best sequence when this run had zero errors
        if error_calls == 0:
            if task.get("best_write_calls") is None or write_calls <= task["best_write_calls"]:
                task["best_sequence"] = clean_steps
                task["best_write_calls"] = write_calls
                log.info(f"New best for {task_id}: {write_calls} write calls, 0 errors")

        # Accumulate known failures
        for err in errors:
            if err not in task.get("known_failures", []):
                task.setdefault("known_failures", []).append(err)
        task["known_failures"] = task["known_failures"][-10:]

        _save(data)


# ---------------------------------------------------------------------------
# Leaderboard mapping
# ---------------------------------------------------------------------------

def set_leaderboard(
    leaderboard_num: int,
    task_id: str,
    score: float | None = None,
) -> None:
    """
    Map leaderboard task number → internal task_id, and optionally record a score.
    Call this manually after checking the leaderboard to track which tasks actually score.
    """
    with _lock:
        data = _load()
        lb = data.setdefault("leaderboard", {})
        entry = lb.setdefault(str(leaderboard_num), {"task_id": task_id, "scores": []})
        entry["task_id"] = task_id
        if score is not None:
            entry.setdefault("scores", []).append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "score": score,
            })
            entry["best_score"] = max(s["score"] for s in entry["scores"])
        _save(data)
        log.info(f"Leaderboard #{leaderboard_num} → {task_id}" +
                 (f" (score={score})" if score is not None else ""))


# ---------------------------------------------------------------------------
# Stats / export
# ---------------------------------------------------------------------------

def get_stats() -> dict:
    with _lock:
        data = _load()
        tasks = data.get("tasks", {})
        lb    = data.get("leaderboard", {})
        solved = sum(1 for t in tasks.values() if t.get("best_sequence"))
        total_score = sum(e.get("best_score", 0) for e in lb.values())
        return {
            "unique_tasks_seen":       len(tasks),
            "tasks_with_clean_run":    solved,
            "total_runs":              sum(len(t.get("runs", [])) for t in tasks.values()),
            "leaderboard_tasks_mapped": len(lb),
            "estimated_total_score":   round(total_score, 2),
        }


def get_all() -> dict:
    with _lock:
        return _load()
