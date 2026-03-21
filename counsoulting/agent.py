"""
Tripletex AI Agent — NM i AI 2026
Agentic tool-use loop: Claude calls tripletex_api() one step at a time.
"""

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone

import requests
from anthropic import AsyncAnthropic

from task_db import find_similar_task, register_task, record_run, get_task_context
from memory import get_sequence_hint, get_failure_context
from pdf_extractor import extract_text_from_file

log = logging.getLogger(__name__)

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
TODAY_YEAR = TODAY[:4]
TODAY_MONTH = int(TODAY[5:7])


def ensure_bank_account(base_url: str, session_token: str) -> None:
    auth = ("0", session_token)
    try:
        r = requests.get(f"{base_url}/ledger/account", auth=auth,
                         params={"isBankAccount": "true", "count": 10}, timeout=15)
        accounts = r.json().get("values", [])
        bank = next((a for a in accounts if a.get("number") == 1920),
                    accounts[0] if accounts else None)
        if not bank:
            return
        requests.put(f"{base_url}/ledger/account/{bank['id']}", auth=auth, timeout=15,
                     json={"id": bank["id"], "version": bank.get("version", 0),
                           "number": 1920, "name": bank.get("name", "Bankinnskudd"),
                           "bankAccountNumber": "15030100112"})
        log.info("Bank account ready")
    except Exception as e:
        log.warning(f"Bank setup: {e}")


class TripletexClient:
    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.auth = ("0", session_token)
        self.write_calls = 0
        self.error_calls = 0
        self.errors = []
        self.steps_executed = []

    def call(self, method: str, path: str,
             params: dict = None, body: dict = None) -> dict:
        from urllib.parse import parse_qs
        extra = {}
        if "?" in path:
            p, qs = path.split("?", 1)
            parsed = parse_qs(qs, keep_blank_values=True)
            extra = {k: v[0] if len(v) == 1 else v for k, v in parsed.items()}
            path = p
        url = f"{self.base_url}{path if path.startswith('/') else '/' + path}"
        all_params = {**(params or {}), **extra}
        method = method.upper()
        if method in ("POST", "PUT", "DELETE", "PATCH"):
            self.write_calls += 1
            self.steps_executed.append({"method": method, "endpoint": path})
        try:
            resp = requests.request(
                method, url, auth=self.auth,
                params=all_params or None,
                json=body if method in ("POST", "PUT", "PATCH") else None,
                timeout=30,
            )
            data = resp.json() if resp.content else {}
            icon = "✅" if resp.status_code < 400 else "❌"
            log.info(f"{icon} {method} {path} → {resp.status_code} | {json.dumps(data)[:300]}")
            if resp.status_code >= 400:
                self.error_calls += 1
                msgs = data.get("validationMessages") or []
                err = "; ".join(m.get("message", "") for m in msgs) or data.get("message", str(data))
                self.errors.append(f"{method} {path}: {err[:120]}")
                data["_status"] = resp.status_code
                data["_error"] = err
            return data
        except Exception as e:
            log.error(f"API call error: {e}")
            return {"_error": str(e), "_status": 0}


TOOLS = [
    {
        "name": "tripletex_api",
        "description": "Make a Tripletex API call. All calls go through the proxy base_url.",
        "input_schema": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE"],
                    "description": "HTTP method",
                },
                "path": {
                    "type": "string",
                    "description": "API path, e.g. /employee, /customer, /invoice/123",
                },
                "params": {
                    "type": "object",
                    "description": "Query parameters (used for GET filters AND for PUT action endpoints like /:payment, /:send)",
                },
                "body": {
                    "type": "object",
                    "description": "JSON body for POST and regular PUT requests (NOT for action endpoints like /:payment, /:send)",
                },
            },
            "required": ["method", "path"],
        },
    },
    {
        "name": "done",
        "description": "Call this when the task is fully completed successfully.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
]


SYSTEM_PROMPT_TEMPLATE = """\
TODAY={today}. Use {today} for ALL dates. NEVER use 2023/2024/2025 dates.

You are a Tripletex accounting agent. Complete tasks by calling the API. Sandbox may have pre-existing data — always search before creating (invoices, products, customers).

RULES:
1. ONE tool call per response. Wait for result before next call.
2. Call done() ONLY when task is FULLY complete. Never after unresolved errors.
3. Action endpoints (/:payment, /:send, /:createCreditNote) use PARAMS not body.
4. For products: GET /ledger/vatType first. Use "Utgående" types for sales (id from response, NEVER hardcoded). "Inngående" for purchases.
5. Payment amounts: read from invoice "amount" field. NEVER calculate manually.
6. PUT /employee: NEVER include email. MUST include dateOfBirth:"1990-01-01".
7. POST /employee: include dateOfBirth:"1990-01-01" to avoid extra PUT.
8. GET /ledger/account?number=XXXX — always use number param, never paginate.
9. Reuse IDs from POST responses, don't re-fetch.
10. If bank account error: GET /ledger/account?number=1920 → PUT with bankAccountNumber:"15030100112"

KEY ENDPOINTS (Tripletex-specific):
- GET/POST /employee — PUT: no email, needs dateOfBirth
- GET/POST /customer — isCustomer:true
- GET/POST /supplier — isSupplier:true
- GET/POST /product — vatType:{{id:X}} from /ledger/vatType
- GET/POST /order → POST /order/orderline → POST /invoice
- PUT /invoice/{{id}}/:send — params: sendType=EMAIL
- PUT /invoice/{{id}}/:payment — params: paymentDate,paymentTypeId,paidAmount,paidAmountCurrency
- PUT /invoice/{{id}}/:createCreditNote — params: date={today}
- GET/POST /project — number="PRJ-XXXX", fixedprice (lowercase!), isFixedPrice:true
- GET/POST /department — name, departmentNumber (string)
- GET/POST /travelExpense — travelDetails:{{departureDate,returnDate,destination,purpose,isDayTrip}}
- GET/POST /travelExpense/cost — no "comment" field!
- GET /travelExpense/costCategory, GET /travelExpense/paymentType, GET /travelExpense/rateCategory
- GET /activity, GET/POST /timesheet/entry
- GET/POST /ledger/voucher — POST body: {{date,description,postings:[{{row:1,date,amount,amountCurrency,account:{{id}}}}]}}
- GET /ledger/posting — get postings with dateFrom/dateTo filters
- GET /ledger/account?number=XXXX
- GET /ledger/vatType
- GET /invoice/paymentType
- GET /company/>withLoginAccess — note: > not /
- POST /supplierInvoice — with nested voucher
- POST /salary/transaction, GET /salary/type

WORKFLOWS (short):
INVOICE: GET /product (reuse if exists) → GET /ledger/vatType → POST /product → POST /customer → POST /order → POST /order/orderline → POST /invoice [→ /:send if asked] [→ /:payment if asked]
CREDIT NOTE: GET /invoice (dateFrom:2000-01-01,dateTo:2030-12-31) → PUT /:createCreditNote params:date={today}
PAYMENT: GET /invoice → GET /invoice/paymentType → PUT /:payment params:paymentDate,paymentTypeId,paidAmount=invoice.amount
REVERSE PAYMENT (reopen invoice): PUT /:payment with NEGATIVE paidAmount. NEVER use :createCreditNote!
EMPLOYEE: POST /employee {{firstName,lastName,email,dateOfBirth:"1990-01-01"}} → if 422: GET /employee → PUT {{id,version,firstName,lastName,dateOfBirth:"1990-01-01"}} (no email in PUT)
SALARY: GET /employee → GET /salary/type (Fastlønn=2000,Bonus=2002) → POST /salary/transaction {{year,month,payslips:[{{employee:{{id}},specifications:[{{salaryType:{{id}},rate,count:1}}]}}]}}
  If "ikke registrert med arbeidsforhold": GET /company/>withLoginAccess → POST /employee/employment {{employee:{{id}},startDate:"YYYY-MM-01"}}
  POST /employee/employment body: ONLY {{employee:{{id}},startDate}}. NO division, NO employmentType, NO employmentPercentage.
PROJECT: POST /customer → POST/PUT employee → POST /project {{name,number:"PRJ-XXXX",projectManager:{{id}},startDate:"{today}"}}
VOUCHER: POST /ledger/voucher body={{date,description,postings}} — row starts at 1, debit=positive, credit=negative, sum=0. Account 1500 needs customer:{{id}}.
RECEIPT/KVITTERING: GET /ledger/account?number=7140 (transport) or 7150 (meals) or 6590 (other) → GET /ledger/account?number=1920 → GET /ledger/vatType → POST /ledger/voucher with department:{{id}} if required
SUPPLIER INVOICE: POST /supplier → GET /ledger/vatType (Inngående 25%) → GET accounts 6590,2400 → POST /supplierInvoice with nested voucher
MONTHLY CLOSE: All dates=last day of month. Vouchers for: depreciation(6010→1219), accruals(6xxx→1720), salary(5000→5400), tax(8300→2500)
LEDGER CORRECTION: GET /ledger/voucher → GET individual vouchers → PUT with fixed postings. NEVER invent values!
TRAVEL EXPENSE: POST /employee → POST /travelExpense → GET costCategory+paymentType → POST /travelExpense/cost
DEPARTMENT: POST /department {{name,departmentNumber:"N"}} for each

NEVER DO:
- sendType=MANUAL (use EMAIL)
- vatType id=1/2 on products (incoming VAT)
- row:0 in postings (start at 1)
- fixedPrice camelCase (use fixedprice lowercase)
- email in PUT /employee
- missing dateOfBirth in PUT /employee
- GET /company/withLoginAccess (use /company/>withLoginAccess)
- GET /company (405 error)
- :createCreditNote for payment reversal (use negative /:payment)
- POST /employee/employment with division/employmentType/employmentPercentage in body (only employee.id + startDate)
"""


def detect_task_type(prompt: str) -> str | None:
    p = prompt.lower()
    if any(w in p for w in ['kreditnota', 'credit note', 'nota de crédito', 'gutschrift', 'note de crédit']):
        return 'create_credit_note'
    if any(w in p for w in ['leverandørfaktura', 'supplier invoice', 'lieferantenrechnung', 'factura de proveedor']):
        return 'create_supplier_invoice'
    if any(w in p for w in ['reiseregning', 'travel expense', 'frais de voyage', 'gastos de viaje', 'despesas de viagem']):
        return 'create_travel_expense'
    if any(w in p for w in ['clôture', 'cloture', 'månedsslutt', 'monthly close', 'monthly closing',
                              'monatlicher abschluss', 'cierre mensual', 'amortissement', 'depreciation',
                              'régularisation', 'periodisering']):
        return 'monthly_close'
    if any(w in p for w in ['kvittering', 'receipt', 'reçu', 'recibo', 'quittung', 'bokfort', 'bokføring',
                             'bilag', 'voucher', 'posteringsbilag', 'ledger voucher', 'kontopost']):
        if any(w in p for w in ['feil', 'error', 'retting', 'korrig', 'fix', 'wrong', 'erreur', 'corriger', 'fehler']):
            return 'correct_ledger'
        return 'create_voucher'
    if any(w in p for w in ['faktura', 'invoice', 'rechnung', 'facture', 'factura', 'fatura']):
        if any(w in p for w in ['reverser', 'reverse', 'annuller', 'returnert', 'returned', 'retourné', 'devuelto']):
            return 'reverse_payment'
        if any(w in p for w in ['betaling', 'payment', 'betal', 'pago', 'pagamento', 'zahlung', 'pay']):
            return 'create_invoice_payment'
        return 'create_invoice'
    if any(w in p for w in ['prosjekt', 'project', 'projekt', 'projet', 'proyecto', 'projeto']):
        return 'create_project'
    if any(w in p for w in ['ansatt', 'employee', 'mitarbeiter', 'empleado', 'employé', 'employe',
                             'funcionário', 'arbeidskontrakt', 'employment contract', 'contrat de travail']):
        return 'create_employee'
    if any(w in p for w in ['lønn', 'lønnskjøring', 'salaire', 'salary', 'salario', 'salário', 'gehalt', 'payroll']):
        return 'register_salary'
    if any(w in p for w in ['registrer timer', 'register hours', 'enregistrez les heures', 'registra horas', 'timesheet']):
        return 'register_hours'
    if any(w in p for w in ['avdeling', 'department', 'abteilung', 'département', 'departamento']):
        return 'create_department'
    if any(w in p for w in ['kunde', 'customer', 'client', 'cliente', 'auftraggeber']):
        return 'create_customer'
    if any(w in p for w in ['leverandør', 'supplier', 'lieferant', 'fournisseur', 'proveedor', 'fornecedor']):
        return 'create_supplier'
    return None


async def run_agent(prompt: str, saved_files: list,
                    base_url: str, session_token: str) -> None:
    t0 = time.time()
    ensure_bank_account(base_url, session_token)

    api = TripletexClient(base_url, session_token)
    client = AsyncAnthropic()

    # Task recognition
    task_id, known_task = find_similar_task(prompt)
    if task_id:
        log.info(f"Known task: {task_id} ({len(known_task.get('runs', []))} previous runs)")
    else:
        task_id = register_task(prompt)
        log.info(f"New task: {task_id}")

    task_context = get_task_context(task_id)
    task_type = detect_task_type(prompt)
    memory_hint = get_sequence_hint(task_type) if task_type else ""
    if task_type:
        log.info(f"Detected task type: {task_type}")

    system = SYSTEM_PROMPT_TEMPLATE.format(
        today=TODAY,
        today_year=TODAY_YEAR,
        today_month=TODAY_MONTH,
    ) + get_failure_context() + task_context + memory_hint

    # Build initial user message
    user_msg = f"TASK: {prompt}"
    for f in saved_files:
        try:
            text = extract_text_from_file(f["path"], f["mime_type"])
            if text:
                user_msg += f"\n\nFILE {f['filename']}:\n{text[:3000]}"
                log.info(f"File extracted: {f['filename']} ({len(text)} chars)")
        except Exception as e:
            log.warning(f"File extract error: {e}")

    messages = [{"role": "user", "content": user_msg}]
    task_done = False
    max_turns = 40
    nudge_count = 0

    log.info(f"Starting agentic loop ({time.time()-t0:.1f}s)")

    for turn in range(max_turns):
        if time.time() - t0 > 240:
            log.warning(f"Approaching timeout at turn {turn}, stopping")
            break

        # Delay to avoid 429 rate limiting (longer on later turns)
        if turn > 0:
            await asyncio.sleep(2 if turn < 5 else 3)

        resp = None
        for attempt in range(4):
            try:
                resp = await client.messages.create(
                    model=os.environ.get("LLM_MODEL", "claude-sonnet-4-6"),
                    max_tokens=4096,
                    system=system,
                    tools=TOOLS,
                    messages=messages,
                )
                break
            except Exception as e:
                err_str = str(e).lower()
                if "429" in str(e) or "rate_limit" in err_str or "overloaded" in err_str:
                    wait = 20 * (attempt + 1)
                    log.warning(f"Rate limit at turn {turn} attempt {attempt+1}, waiting {wait}s: {e}")
                    await asyncio.sleep(wait)
                else:
                    log.error(f"LLM error at turn {turn}: {e}")
                    break
        if resp is None:
            log.error(f"Failed to get LLM response after retries at turn {turn}")
            break

        # Add assistant response to conversation
        messages.append({"role": "assistant", "content": resp.content})

        tool_results = []
        for block in resp.content:
            if block.type == "text" and block.text.strip():
                log.info(f"Claude: {block.text[:200]}")
            elif block.type == "tool_use":
                if block.name == "done":
                    log.info("Claude called done()")
                    task_done = True
                    break
                elif block.name == "tripletex_api":
                    inp = block.input
                    result = api.call(
                        method=inp.get("method", "GET"),
                        path=inp.get("path", ""),
                        params=inp.get("params"),
                        body=inp.get("body"),
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })

        if task_done:
            break

        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        elif resp.stop_reason == "end_turn":
            nudge_count += 1
            if nudge_count > 1:
                log.info("Claude stopped again without done() — giving up")
                break
            log.info("Claude stopped without calling done() — nudging")
            messages.append({
                "role": "user",
                "content": "You stopped without calling done(). If the task is fully complete with no errors, call done() now. If there are remaining steps, continue with the next API call."
            })

    elapsed = time.time() - t0
    success = task_done and api.error_calls == 0
    log.info(f"Done | write={api.write_calls} errors={api.error_calls} success={success} turns={turn+1} | {elapsed:.1f}s")
    record_run(task_id, prompt, api.steps_executed, api.write_calls, api.error_calls, api.errors, success)
