"""
Task database — recognizes prompts across languages/datasets, learns from each run.

Core idea:
- Strip variable parts (names, amounts, dates, org numbers) from prompt
- What remains is the "task signature" — same across 56 variants
- Compare signatures to find if we've seen this task before
- Learn from each execution: what worked, what failed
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
# Normalization — strips variable data, keeps task structure
# ---------------------------------------------------------------------------

# Names (common patterns across languages)
_NAME_PATTERN = re.compile(
    r'\b([A-ZÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÄËÏÖÜÃÕÇØÅÆ][a-záéíóúàèìòùâêîôûäëïöüãõçøåæ]+'
    r'(?:\s+[A-ZÁÉÍÓÚÀÈÌÒÙÂÊÎÔÛÄËÏÖÜÃÕÇØÅÆ][a-záéíóúàèìòùâêîôûäëïöüãõçøåæ]+)+)\b'
)
_EMAIL_PATTERN = re.compile(r'\S+@\S+\.\S+')
_AMOUNT_PATTERN = re.compile(r'\b\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?\s*(?:NOK|kr|EUR|USD)?\b')
_ORGNUM_PATTERN = re.compile(r'\b\d{9}\b')
_DATE_PATTERN = re.compile(r'\b\d{4}-\d{2}-\d{2}\b|\b\d{2}\.\d{2}\.\d{4}\b')
_NUMBER_PATTERN = re.compile(r'\b\d+\b')
_PRODNUM_PATTERN = re.compile(r'\(?\b\d{3,5}\b\)?')  # product numbers like (3296)

# Language normalization — map common words to English equivalents
_LANG_MAP = [
    # full project lifecycle (must come FIRST — specific before generic)
    (r'(ciclo de vida completo|vollständigen projektzyklus|complete project lifecycle|ciclo completo del proyecto|cycle de vie complet du projet|ciclo de vida completo do projeto)', 'full_project_lifecycle'),
    # register hours
    (r'(registe horas|erfassen sie stunden|register hours|registrer timer|enregistrer heures|registra horas|register sie stunden|registe hours)', 'register_hours'),
    # supplier cost/invoice
    (r'(custo de supplier|lieferantenkosten|supplier cost|leverandørkostnad|coût fournisseur|costo proveedor|register sie lieferanten|registre custo)', 'supplier_cost'),
    # customer invoice
    (r'(crie uma invoice|erstellen sie eine kundenrechnung|create customer invoice|opprett kundefaktura|créer une facture client|crear factura cliente)', 'create_customer_invoice'),
    # budget
    (r'\b(orçamento|budget|presupuesto|buget|budsjett)\b', 'budget'),
    # employees
    (r'\b(ansatt|ansat|mitarbeiter|empleado|funcionário|employé|tilsett|medarbeider)\b', 'employee'),
    # customers
    (r'\b(kunde|klient|auftraggeber|cliente|client)\b', 'customer'),
    # supplier
    (r'\b(leverandør|lieferant|fournisseur|proveedor|fornecedor)\b', 'supplier'),
    # invoice
    (r'\b(faktura|rechnung|facture|factura|fatura)\b', 'invoice'),
    # payment
    (r'\b(betaling|zahlung|paiement|pago|pagamento)\b', 'payment'),
    # create
    (r'\b(opprett|erstell|créer|crear|criar|registrer|lag|opret)\b', 'create'),
    # delete
    (r'\b(slett|fjern|löschen|supprimer|eliminar|excluir)\b', 'delete'),
    # update
    (r'\b(oppdater|endre|aktualisier|modifier|actualizar|atualizar)\b', 'update'),
    # project
    (r'\b(prosjekt|projekt|projet|proyecto|projeto)\b', 'project'),
    # department
    (r'\b(avdeling|abteilung|département|departamento)\b', 'department'),
    # travel expense
    (r'\b(reiseregning|reisekost|frais de voyage|gastos de viaje|despesas de viagem)\b', 'travel_expense'),
    # salary
    (r'\b(lønn|lønnskjøring|gehalt|salaire|salario|salário)\b', 'salary'),
    # credit note
    (r'\b(kreditnota|gutschrift|note de crédit|nota de crédito)\b', 'credit_note'),
    # product
    (r'\b(produkt|vare|artikel|produit|producto|produto)\b', 'product'),
    # hours
    (r'\b(timer|stunden|heures|horas)\b', 'hours'),
    # order
    (r'\b(ordre|bestellung|commande|pedido|pedido)\b', 'order'),
    # administrator
    (r'\b(kontoadministrator|administrator|administrateur|administrador)\b', 'administrator'),
    # register
    (r'\b(registrer|erfassen|enregistrer|registra)\b', 'register'),
]
_LANG_PATTERNS = [(re.compile(p, re.IGNORECASE), r) for p, r in _LANG_MAP]


def _strip_values(prompt: str) -> str:
    """Strip variable data (names, amounts, org numbers) leaving task structure."""
    p = prompt.lower()
    p = _EMAIL_PATTERN.sub('EMAIL', p)
    p = _ORGNUM_PATTERN.sub('ORGNUM', p)
    p = _DATE_PATTERN.sub('DATE', p)
    p = _AMOUNT_PATTERN.sub('AMOUNT', p)
    p = _NAME_PATTERN.sub('NAME', p)
    p = _PRODNUM_PATTERN.sub('NUM', p)
    p = _NUMBER_PATTERN.sub('N', p)
    p = re.sub(r'\s+', ' ', p).strip()
    return p


_translate_cache: dict = {}


def normalize(prompt: str) -> str:
    """
    Strip variable data then translate to English via Google Translate.
    Same task in any of 7 languages → same English signature.
    """
    stripped = _strip_values(prompt)

    cache_key = stripped[:150]
    if cache_key in _translate_cache:
        return _translate_cache[cache_key]

    try:
        from deep_translator import GoogleTranslator
        result = GoogleTranslator(source="auto", target="en").translate(stripped[:500])
        if result and len(result) > 5:
            _translate_cache[cache_key] = result
            log.info(f"Translated: {result[:80]}")
            return result
    except Exception as e:
        log.warning(f"Google translate failed: {e}")

    _translate_cache[cache_key] = stripped
    return stripped


def similarity(a: str, b: str) -> float:
    """String similarity 0-1."""
    return SequenceMatcher(None, a, b).ratio()


# ---------------------------------------------------------------------------
# Database operations
# ---------------------------------------------------------------------------

def _load() -> dict:
    if DB_FILE.exists():
        try:
            data = json.loads(DB_FILE.read_text())
            data.setdefault("leaderboard", {})
            return data
        except Exception:
            pass
    return {"tasks": {}, "runs": [], "leaderboard": {}}


def _save(data: dict) -> None:
    try:
        DB_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    except Exception as e:
        log.error(f"DB save failed: {e}")


def find_similar_task(prompt: str, threshold: float = 0.55):
    """
    Find the most similar known task.
    Returns (task_id, task_data) or (None, None) if no match.
    """
    sig = normalize(prompt)
    with _lock:
        data = _load()
        best_id = None
        best_score = 0
        for task_id, task in data.get("tasks", {}).items():
            s = similarity(sig, task["signature"])
            if s > best_score:
                best_score = s
                best_id = task_id
        if best_score >= threshold:
            log.info(f"Task match: {best_id} (similarity={best_score:.2f})")
            return best_id, data["tasks"][best_id]
        log.info(f"New task (best match={best_score:.2f})")
        return None, None


def register_task(prompt: str) -> str:
    """Register a new task, return task_id."""
    sig = normalize(prompt)
    task_id = f"task_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    with _lock:
        data = _load()
        data.setdefault("tasks", {})[task_id] = {
            "signature": sig,
            "prompt_example": prompt[:200],
            "runs": [],
            "best_sequence": None,
            "best_write_calls": None,
            "known_failures": [],
            "known_working": [],
            "first_seen": datetime.now(timezone.utc).isoformat(),
        }
        _save(data)
    log.info(f"Registered new task: {task_id}")
    return task_id


def record_run(task_id: str, prompt: str, steps: list,
               write_calls: int, error_calls: int,
               errors: list, completed: bool) -> None:
    """Record a run result for a task."""
    with _lock:
        data = _load()
        tasks = data.setdefault("tasks", {})

        if task_id not in tasks:
            # Task was new, register it
            sig = normalize(prompt)
            tasks[task_id] = {
                "signature": sig,
                "prompt_example": prompt[:200],
                "runs": [],
                "best_sequence": None,
                "best_write_calls": None,
                "known_failures": [],
                "known_working": [],
                "first_seen": datetime.now(timezone.utc).isoformat(),
            }

        task = tasks[task_id]

        # Strip values from steps for storage
        clean_steps = []
        for s in steps:
            ep = re.sub(r'/\d{5,}', '/{id}', s.get("endpoint", ""))
            ep = re.sub(r'(employeeId|customerId|projectId)=\d+', r'\1={id}', ep)
            clean_steps.append({
                "method": s.get("method", ""),
                "endpoint": ep,
            })

        run = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "write_calls": write_calls,
            "error_calls": error_calls,
            "errors": errors[:5],
            "completed": completed,
            "steps": clean_steps,
        }
        task.setdefault("runs", []).append(run)
        task["runs"] = task["runs"][-20:]  # keep last 20

        # Update best sequence if this run was better
        if completed and error_calls == 0:
            if (task.get("best_write_calls") is None or
                    write_calls <= task["best_write_calls"]):
                task["best_sequence"] = clean_steps
                task["best_write_calls"] = write_calls
                log.info(f"New best sequence for {task_id}: {write_calls} write calls")

        # Accumulate known failures
        for err in errors:
            if err not in task.get("known_failures", []):
                task.setdefault("known_failures", []).append(err)
        task["known_failures"] = task["known_failures"][-10:]

        # Track working endpoints
        for s in clean_steps:
            ep = f"{s['method']} {s['endpoint']}"
            if ep not in task.get("known_working", []) and error_calls == 0:
                task.setdefault("known_working", []).append(ep)

        _save(data)


def get_task_context(task_id: str) -> str:
    """
    Build context string for LLM from task history.
    This is injected into the planning prompt.
    """
    with _lock:
        data = _load()
        task = data.get("tasks", {}).get(task_id)
        if not task:
            return ""

    lines = [f"\n## THIS TASK HAS BEEN SEEN BEFORE ({len(task.get('runs', []))} runs)\n"]

    # Best known sequence
    if task.get("best_sequence"):
        lines.append(f"BEST SEQUENCE ({task['best_write_calls']} write calls, 0 errors):")
        for s in task["best_sequence"]:
            lines.append(f"  {s['method']} {s['endpoint']}")
        lines.append("Follow this sequence — it worked perfectly before.\n")

    # Known failures to avoid
    if task.get("known_failures"):
        lines.append("KNOWN FAILURES — avoid these:")
        for f in task["known_failures"][-5:]:
            lines.append(f"  - {f}")
        lines.append("")

    # Recent run stats
    runs = task.get("runs", [])
    if runs:
        last = runs[-1]
        lines.append(f"Last run: completed={last['completed']}, "
                     f"write_calls={last['write_calls']}, "
                     f"errors={last['error_calls']}")

    return "\n".join(lines)


def get_stats() -> dict:
    with _lock:
        data = _load()
        tasks = data.get("tasks", {})
        lb = data.get("leaderboard", {})
        solved = sum(1 for t in tasks.values() if t.get("best_sequence"))
        total_score = sum(e.get("best_score", 0) for e in lb.values())
        return {
            "unique_tasks_seen": len(tasks),
            "tasks_solved": solved,
            "total_runs": sum(len(t.get("runs", [])) for t in tasks.values()),
            "leaderboard_mapped": len(lb),
            "estimated_score": round(total_score, 2),
        }


def set_leaderboard(leaderboard_num: int, task_id: str, score: float = None) -> None:
    """Koble leaderboard-tasknummer til intern task_id, og registrer score."""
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


def get_leaderboard() -> dict:
    with _lock:
        data = _load()
        return data.get("leaderboard", {})


def get_all() -> dict:
    with _lock:
        return _load()