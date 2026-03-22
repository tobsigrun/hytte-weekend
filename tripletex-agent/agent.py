"""
Tripletex AI Agent — NM i AI 2026
Pipeline: recognize task → inject history → plan → execute → learn
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from openai import OpenAI

from task_db import find_similar_task, register_task, record_run, get_task_context
from pdf_extractor import extract_text_from_file

log = logging.getLogger(__name__)

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
TODAY_YEAR = TODAY[:4]
TODAY_MONTH = int(TODAY[5:7])
TODAY_YM = TODAY[:7]
DUE_DATE = TODAY[:8] + str(min(28, int(TODAY[8:]) + 14)).zfill(2)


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

    def _req(self, method: str, endpoint: str,
             params: dict = None, body: dict = None) -> dict:
        extra = {}
        if "?" in endpoint:
            path, qs = endpoint.split("?", 1)
            from urllib.parse import parse_qs
            parsed = parse_qs(qs, keep_blank_values=True)
            extra = {k: v[0] if len(v) == 1 else v for k, v in parsed.items()}
            endpoint = path
        url = f"{self.base_url}{endpoint if endpoint.startswith('/') else '/' + endpoint}"
        all_params = {**(params or {}), **extra}
        if method in ("POST", "PUT", "DELETE", "PATCH"):
            self.write_calls += 1
            self.steps_executed.append({"method": method, "endpoint": endpoint})
        try:
            resp = requests.request(method, url, auth=self.auth,
                                    params=all_params or None,
                                    json=body if method in ("POST", "PUT", "PATCH") else None,
                                    timeout=30)
            data = resp.json() if resp.content else {}
            icon = "✅" if resp.status_code < 400 else "❌"
            log.info(f"{icon} {method} {endpoint} → {resp.status_code} | {json.dumps(data)[:200]}")
            if resp.status_code >= 400:
                self.error_calls += 1
                msgs = data.get("validationMessages") or []
                err = "; ".join(m.get("message", "") for m in msgs) or data.get("message", "")
                self.errors.append(f"{method} {endpoint}: {err[:120]}")
                data["_status"] = resp.status_code
                data["_error"] = err
            return data
        except Exception as e:
            return {"_error": str(e), "_status": 0}

    def get(self, ep, params=None): return self._req("GET", ep, params=params)
    def post(self, ep, body): return self._req("POST", ep, body=body)
    def put(self, ep, body=None, params=None): return self._req("PUT", ep, params=params, body=body or {})
    def delete(self, ep): return self._req("DELETE", ep)


class PlanExecutor:
    def __init__(self, api: TripletexClient):
        self.api = api
        self.vars: dict = {}

    def _sub(self, obj: Any) -> Any:
        if isinstance(obj, str):
            # Only substitute if variable exists, else keep placeholder
            def replace(m):
                key = m.group(1)
                val = self.vars.get(key)
                if val is not None:
                    return str(val)
                return m.group(0)
            return re.sub(r'__(\w+)__', replace, obj)
        elif isinstance(obj, dict):
            return {k: self._sub(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sub(i) for i in obj]
        return obj

    def _get_id(self, resp: dict) -> Any:
        if isinstance(resp.get("value"), dict):
            return resp["value"].get("id")
        vals = resp.get("values", [])
        return vals[0].get("id") if vals else None

    def _get_field(self, resp: dict, field: str) -> Any:
        v = resp.get("value") or {}
        return v.get(field)

    def execute(self, steps: list) -> tuple:
        errors = []
        for step in steps:
            method = step.get("method", "GET").upper()
            endpoint = self._sub(step.get("endpoint", ""))
            body = self._sub(step.get("body", {}))
            params = self._sub(step.get("params", {}))
            save_as = step.get("save_as")
            save_field = step.get("save_field")

            # Skip steps with unresolved variables in critical positions
            if "__" in endpoint and re.search(r'__\w+__/:', endpoint):
                log.warning(f"Skipping step with unresolved var in endpoint: {endpoint}")
                errors.append(f"Skipped {method} {endpoint}: unresolved variable")
                continue

            if method == "GET":
                result = self.api.get(endpoint, params)
            elif method == "POST":
                result = self.api.post(endpoint, body)
            elif method == "PUT":
                result = self.api.put(endpoint, body, params)
            elif method == "DELETE":
                result = self.api.delete(endpoint)
            else:
                continue

            if result.get("_status", 0) >= 400:
                errors.append(f"{method} {endpoint}: {result.get('_error', '')}")

            if save_as:
                val = self._get_id(result)
                if val:
                    self.vars[save_as] = val
            if save_field:
                val = self._get_field(result, save_field)
                if val is not None:
                    self.vars[save_field] = val

        return len(errors) == 0, errors


SYSTEM_PROMPT = """You are a Tripletex v2 REST API expert. Today: {today}.

## OUTPUT FORMAT — return ONLY valid JSON, no markdown:
{{
  "task_type": "descriptive_name",
  "steps": [
    {{
      "id": "s1",
      "method": "GET|POST|PUT|DELETE",
      "endpoint": "/path?param=value",
      "body": {{}},
      "save_as": "var_name",
      "save_field": "fieldname"
    }}
  ]
}}

Variables: save_as saves response.value.id (or values[0].id).
Reference with __var_name__ in endpoints/body.
save_field saves a specific field from response.value.

## SCORING
- GET = FREE. POST/PUT/DELETE = write calls (minimize!).
- Zero 4xx = max efficiency bonus.
- NEVER guess IDs — always GET first if you need an ID.
- Employee role = 5/10 pts — NEVER skip grantEntitlementsByTemplate.

## EMPLOYEES
GET /department?fields=id,name&count=1 → save_as: dept_id
POST /employee {{firstName, lastName, email, department:{{id:"__dept_id__"}}, userType:"STANDARD", dateOfBirth:"YYYY-MM-DD"}} → save_as: emp_id
PUT /employee/entitlement/:grantEntitlementsByTemplate?employeeId=__emp_id__&template=ALL_PRIVILEGES body:{{}}
Templates: ALL_PRIVILEGES=admin, ACCOUNTANT=regnskapsforer, INVOICING_MANAGER

IF email already exists (422 "e-postadressen"):
  GET /employee?fields=id,firstName,lastName,email&count=100 → find by email → save emp_id
  Then PUT entitlement with found emp_id

EMPLOYEE EMPLOYMENT (only if task asks for employment/start date/salary setup):
POST /employee/employment {{
  employee: {{id: "__emp_id__"}},
  startDate: "YYYY-MM-DD",
  positionPercentage: 100.0,
  typeOfEmployment: 1
}}
positionPercentage MUST be float (100.0 not 100).
Do NOT use: positionCode, workingHoursScheme, /employee/workingTime (doesn't exist).

## CUSTOMERS
POST /customer {{name, isCustomer:true, organizationNumber:"XXXXXXXXX", email, invoiceEmail:SAME, overdueNoticeEmail:SAME}}
Do NOT include address fields — they cause 422 errors.
If no email in task: omit email fields entirely.

## SUPPLIERS
POST /supplier {{name, isSupplier:true, organizationNumber, email, invoiceEmail:SAME, overdueNoticeEmail:SAME}}

## PRODUCTS
GET /ledger/vatType?fields=id,name,percentage → find outgoing VAT
  25%: name contains "Utg" AND percentage=25
  15%: percentage=15 AND name contains "Utg"
  0%: name contains "fri" or percentage=0
  NEVER use id 1 or 2 (incoming VAT)
  NEVER use fields: pct or percent — use "percentage"
POST /product {{name, number:"XXXX", priceExcludingVatCurrency:X, vatType:{{id:VAT_ID}}}}

## INVOICE FLOW
GET /ledger/vatType?fields=id,name,percentage
POST /customer → save cust_id
POST /order {{customer:{{id:"__cust_id__"}}, orderDate:"{today}", deliveryDate:"{today}"}} → save order_id
POST /order/orderline {{order:{{id:"__order_id__"}}, count:1, unitPriceExcludingVatCurrency:X, vatType:{{id:VAT_ID}}, description:"X"}}
POST /invoice {{invoiceDate:"{today}", invoiceDueDate:"{due}", customer:{{id:"__cust_id__"}}, orders:[{{id:"__order_id__"}}]}} → save_as: inv_id, save_field: amountCurrency
PUT /invoice/__inv_id__/:send?sendType=EMAIL body:{{}}
PUT /invoice/__inv_id__/:payment?paymentDate={today}&paymentTypeId=1&paidAmount=__amountCurrency__ body:{{}}
PUT /invoice/__inv_id__/:createCreditNote?date={today} body:{{}}

CRITICAL: save_as for invoice MUST be "inv_id" so __inv_id__ resolves correctly.

Bank account fix: GET /ledger/account?isBankAccount=true → PUT /ledger/account/ID {{id,version,number:1920,name:"Bankinnskudd",bankAccountNumber:"15030100112"}}

## GET INVOICE (find existing)
GET /invoice?invoiceDateFrom=2000-01-01&invoiceDateTo=2030-12-31&fields=id,invoiceNumber,invoiceDate,invoiceDueDate,customer,amountCurrency
Valid fields ONLY: id, invoiceNumber, invoiceDate, invoiceDueDate, customer, amountCurrency, orders
NEVER: isPaid, status, remainingAmount, pct, percent

## PROJECTS
POST /project {{name, number:"PRJ-XXXX", projectManager:{{id:"__emp_id__"}}, startDate:"{today}", customer:{{id:"__cust_id__"}}, isInternal:false}} → save_as: proj_id
Fixed price: "fixedprice":X (ALL LOWERCASE) + "isFixedPrice":true

## TRAVEL EXPENSE
POST /travelExpense {{employee:{{id:"__emp_id__"}}, title:"X", date:"{today}", travelDetails:{{departureDate:"X",returnDate:"X",destination:"X",purpose:"X",isDayTrip:false}}}} → save_as: te_id
GET /travelExpense/paymentType?fields=id,description → save_as: pt_id
GET /travelExpense/costCategory?fields=id,description → find Fly/Taxi/Hotell/Tog
POST /travelExpense/cost {{travelExpense:{{id:"__te_id__"}},costCategory:{{id:"CAT_ID"}},paymentType:{{id:"__pt_id__"}},amountCurrencyIncVat:X,currency:{{code:"NOK",factor:1}}}}
Per diem: GET /travelExpense/rateCategory?count=500 → POST /travelExpense/perDiemCompensation {{travelExpense:{{id:"__te_id__"}},rateCategory:{{id:"RC_ID"}},location:"X",overnightAccommodation:"NONE",count:N}}

## SALARY
GET /employee?fields=id,firstName,lastName,email → find by email → save_as: emp_id
GET /salary/type?fields=id,name,number → Fastlonn=number 2000 → save_as: fl_id. Bonus=number 2002 → save_as: bonus_id
POST /salary/transaction {{year:{year},month:{month},payslips:[{{employee:{{id:"__emp_id__"}},specifications:[{{salaryType:{{id:"__fl_id__"}},rate:X,count:1}}]}}]}}

## TIMESHEET + INVOICE
GET /employee?query=FIRSTNAME+LASTNAME&fields=id,firstName,lastName → save_as: emp_id
POST /customer → save_as: cust_id
POST /project {{name,number:"PRJ-XXXX",projectManager:{{id:"__emp_id__"}},startDate:"{today}",customer:{{id:"__cust_id__"}}}} → save_as: proj_id
GET /activity?fields=id,name → find "Fakturerbart arbeid" → use id directly (don't save, hardcode)
POST /timesheet/entry {{employee:{{id:"__emp_id__"}},project:{{id:"__proj_id__"}},activity:{{id:ACTIVITY_ID}},date:"{today}",hours:N}}
GET /ledger/vatType?fields=id,name,percentage → get vat id
POST /order {{customer:{{id:"__cust_id__"}},project:{{id:"__proj_id__"}},orderDate:"{today}",deliveryDate:"{today}"}} → save_as: order_id
POST /order/orderline {{order:{{id:"__order_id__"}},count:HOURS,unitPriceExcludingVatCurrency:RATE,vatType:{{id:VAT_ID}}}}
POST /invoice {{invoiceDate:"{today}",invoiceDueDate:"{due}",customer:{{id:"__cust_id__"}},orders:[{{id:"__order_id__"}}]}} → save_as: inv_id

## LEDGER VOUCHER
GET /ledger/account?number=XXXX&fields=id,number,name (one GET per account)
POST /ledger/voucher {{date:"{today}",description:"X",postings:[
  {{row:1,date:"{today}",amountCurrency:X,currency:{{code:"NOK",factor:1}},account:{{id:ID,name:"NAME"}}}},
  {{row:2,date:"{today}",amountCurrency:-X,currency:{{code:"NOK",factor:1}},account:{{id:ID,name:"NAME"}}}}
]}}
row starts at 1! factor=1! account needs BOTH id AND name! Debit=positive, Credit=negative.
Do NOT add customer/supplier to voucher unless it's a supplier invoice.

## SUPPLIER INVOICE
POST /supplier → save_as: supp_id
GET /ledger/vatType?fields=id,name,percentage → INCOMING 25%: name contains "Inng" AND percentage=25
GET /ledger/account?number=6500&fields=id,number,name → save_as: exp_id
GET /ledger/account?number=2400&fields=id,number,name → save_as: ap_id
POST /supplierInvoice {{invoiceNumber:"X",invoiceDate:"{today}",invoiceDueDate:"{due}",supplier:{{id:"__supp_id__"}},
  voucher:{{date:"{today}",description:"X",postings:[
    {{row:1,date:"{today}",amountGross:T,amountGrossCurrency:T,account:{{id:"__exp_id__"}},vatType:{{id:VAT_ID}}}},
    {{row:2,date:"{today}",amountGross:-T,amountGrossCurrency:-T,account:{{id:"__ap_id__"}},supplier:{{id:"__supp_id__"}}}}
  ]}}
}}

## KNOWN FAILURES — NEVER DO:
- sendType=MANUAL → 500. Use EMAIL
- /:paymentWithResultFields → 404. Use /:payment
- vatType id 1 or 2 on products → incoming VAT
- /:payment before /:send → 404
- unit field on product → doesn't exist
- row:0 in postings → start at 1
- fixedPrice camelCase → use fixedprice lowercase
- fields=pct or fields=percent on vatType → use fields=id,name,percentage
- address fields on customer → causes 422
- positionCode on employment → doesn't exist
- /employee/workingTime → doesn't exist (405)
- POST /activity with project field → not allowed
- customer/supplier field on ledger/voucher postings → causes 422 unless supplier invoice
"""


def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(
        today=TODAY,
        due=DUE_DATE,
        year=TODAY_YEAR,
        month=TODAY_MONTH,
        ym=TODAY_YM,
    )


async def run_agent(prompt: str, saved_files: list,
                    base_url: str, session_token: str) -> None:
    t0 = time.time()
    ensure_bank_account(base_url, session_token)

    api = TripletexClient(base_url, session_token)
    client = OpenAI()

    # Recognize task
    task_id, known_task = find_similar_task(prompt)
    if task_id:
        log.info(f"Known task: {task_id} ({len(known_task.get('runs', []))} previous runs)")
    else:
        task_id = register_task(prompt)
        log.info(f"New task: {task_id}")

    task_context = get_task_context(task_id)
    system = build_system_prompt() + task_context

    # Build user message
    user_msg = f"TASK (today={TODAY}): {prompt}"
    for f in saved_files:
        try:
            text = extract_text_from_file(f["path"], f["mime_type"])
            if text:
                user_msg += f"\n\nFILE {f['filename']}:\n{text[:3000]}"
                log.info(f"File extracted: {f['filename']} ({len(text)} chars)")
        except Exception as e:
            log.warning(f"File extract error: {e}")

    # Plan
    log.info(f"Planning ({time.time()-t0:.1f}s)")
    steps = []
    raw = ""
    plan = None

    for attempt in range(2):
        try:
            extra = "\n\nCRITICAL: Return ONLY a JSON object starting with { and ending with }." if attempt > 0 else ""
            resp = client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg + extra},
                ],
                max_completion_tokens=4096,
            )
            raw = resp.choices[0].message.content or ""
            log.info(f"LLM ({attempt+1}): {raw[:200]}")
            raw = re.sub(r'^```(?:json)?\s*', '', raw.strip())
            raw = re.sub(r'\s*```$', '', raw)
            plan = json.loads(raw)
            steps = plan.get("steps", [])
            log.info(f"Plan: {plan.get('task_type')} | {len(steps)} steps | {time.time()-t0:.1f}s")
            break
        except Exception as e:
            log.error(f"Plan attempt {attempt+1} failed: {e}")
            if attempt == 1:
                record_run(task_id, prompt, [], 0, 0, [str(e)], False)
                return

    # Execute
    log.info(f"Executing ({time.time()-t0:.1f}s)")
    executor = PlanExecutor(api)
    success, errors = executor.execute(steps)

    # Retry
    if not success and time.time() - t0 < 220:
        log.info(f"Retrying {len(errors)} errors ({time.time()-t0:.1f}s)")
        retry_msg = (
            f"ORIGINAL TASK: {prompt}\n\n"
            f"ERRORS:\n" + "\n".join(errors[:5]) + "\n\n"
            f"SAVED VARS: {json.dumps(executor.vars)}\n\n"
            f"Output ONLY a JSON plan fixing the failed steps. "
            f"Use saved variable values directly (no __placeholders__ for already-known IDs)."
        )
        try:
            r2 = client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": retry_msg},
                ],
                max_completion_tokens=4096,
            )
            raw2 = r2.choices[0].message.content or ""
            log.info(f"Retry LLM: {raw2[:200]}")
            raw2 = re.sub(r'^```(?:json)?\s*', '', raw2.strip())
            raw2 = re.sub(r'\s*```$', '', raw2)
            retry_plan = json.loads(raw2)
            retry_steps = retry_plan.get("steps", [])
            if retry_steps:
                retry_exec = PlanExecutor(api)
                retry_exec.vars = executor.vars.copy()
                s2, e2 = retry_exec.execute(retry_steps)
                if s2:
                    success = True
                    steps.extend(retry_steps)
                    log.info("Retry succeeded!")
                else:
                    errors.extend(e2)
        except Exception as e:
            log.error(f"Retry error: {e}")

    elapsed = time.time() - t0
    log.info(f"Done | write={api.write_calls} errors={api.error_calls} success={success} | {elapsed:.1f}s")
    record_run(task_id, prompt, api.steps_executed, api.write_calls, api.error_calls, api.errors, success)