"""
Memory — stores optimal API sequences per task type.
56 variants per task all use the same sequence. Only values differ.
"""
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
_data_dir = Path(os.environ.get("TASK_DB_FILE", "task_db.json")).parent
MEMORY_FILE = _data_dir / "task_memory.json"
_lock = threading.Lock()

# Pre-seeded from everything we learned this competition
SEEDED = {
    "create_employee": {
        "sequence": [
            {"method":"GET","endpoint":"/department","note":"get dept id — save values.0.id"},
            {"method":"POST","endpoint":"/employee","note":"firstName,lastName,email,department:{id},userType:'STANDARD'"},
            {"method":"PUT","endpoint":"/employee/entitlement/:grantEntitlementsByTemplate","note":"?employeeId=X&template=ALL_PRIVILEGES — WORTH 5/10 POINTS"},
        ],
        "write_calls": 2,
        "notes": "userType must be string 'STANDARD'. Template ALL_PRIVILEGES for admin/kontoadministrator.",
    },
    "update_employee": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"?query=NAME&fields=id,firstName,lastName,email,phoneNumberMobile"},
            {"method":"PUT","endpoint":"/employee/{id}","note":"include id+version in body"},
        ],
        "write_calls": 1,
    },
    "create_customer": {
        "sequence": [
            {"method":"POST","endpoint":"/customer","note":"name,isCustomer:true,organizationNumber,email,invoiceEmail:same,overdueNoticeEmail:same"},
        ],
        "write_calls": 1,
    },
    "update_customer": {
        "sequence": [
            {"method":"GET","endpoint":"/customer","note":"?name=X&fields=id,name,email,phoneNumber"},
            {"method":"PUT","endpoint":"/customer/{id}","note":"include id in body"},
        ],
        "write_calls": 1,
    },
    "create_supplier": {
        "sequence": [
            {"method":"POST","endpoint":"/supplier","note":"name,isSupplier:true,organizationNumber,email,invoiceEmail:same,overdueNoticeEmail:same"},
        ],
        "write_calls": 1,
        "notes": "/supplier is SEPARATE from /customer endpoint!",
    },
    "create_product": {
        "sequence": [
            {"method":"GET","endpoint":"/ledger/vatType","note":"find outgoing VAT: name contains Utgaende. 25%=3, 15%=31, 12%=5, 0%=6"},
            {"method":"POST","endpoint":"/product","note":"name,number,priceExcludingVatCurrency,vatType:{id}"},
        ],
        "write_calls": 1,
        "notes": "OUTGOING VAT IDs: 3=25%, 31=15%, 5=12%, 6=0%. NEVER use 1 or 2 (incoming).",
    },
    "create_department": {
        "sequence": [
            {"method":"POST","endpoint":"/department","note":"name, departmentNumber"},
        ],
        "write_calls": 1,
    },
    "create_invoice": {
        "sequence": [
            {"method":"GET","endpoint":"/ledger/vatType","note":"find outgoing VAT id"},
            {"method":"POST","endpoint":"/customer","note":"save customer_id"},
            {"method":"POST","endpoint":"/order","note":"customer:{id},orderDate,deliveryDate — save order_id"},
            {"method":"POST","endpoint":"/order/orderline","note":"order:{id},count:1,unitPriceExcludingVatCurrency,vatType:{id},description"},
            {"method":"POST","endpoint":"/invoice","note":"invoiceDate,invoiceDueDate,customer:{id},orders:[{id}]"},
        ],
        "write_calls": 4,
        "notes": "orderlines = SEPARATE POST after order. Bank error: GET /ledger/account?isBankAccount=true, PUT to set bankAccountNumber:15030100112",
    },
    "create_invoice_payment": {
        "sequence": [
            {"method":"GET","endpoint":"/ledger/vatType"},
            {"method":"POST","endpoint":"/customer"},
            {"method":"POST","endpoint":"/order"},
            {"method":"POST","endpoint":"/order/orderline"},
            {"method":"POST","endpoint":"/invoice","note":"save invoice_id AND amountCurrency"},
            {"method":"PUT","endpoint":"/invoice/{id}/:send","note":"?sendType=EMAIL (not MANUAL!)"},
            {"method":"PUT","endpoint":"/invoice/{id}/:payment","note":"?paymentDate=X&paymentTypeId=1&paidAmount=amountCurrency"},
        ],
        "write_calls": 6,
        "notes": "MUST send before payment. sendType=EMAIL. paidAmount = invoice amountCurrency field.",
    },
    "create_credit_note": {
        "sequence": [
            {"method":"GET","endpoint":"/ledger/vatType"},
            {"method":"POST","endpoint":"/customer"},
            {"method":"POST","endpoint":"/order"},
            {"method":"POST","endpoint":"/order/orderline"},
            {"method":"POST","endpoint":"/invoice"},
            {"method":"PUT","endpoint":"/invoice/{id}/:send","note":"?sendType=EMAIL"},
            {"method":"PUT","endpoint":"/invoice/{id}/:createCreditNote","note":"?date=TODAY"},
        ],
        "write_calls": 6,
    },
    "register_payment": {
        "sequence": [
            {"method":"GET","endpoint":"/invoice","note":"?invoiceDateFrom=2000-01-01&invoiceDateTo=2030-12-31 — find unpaid invoice"},
            {"method":"PUT","endpoint":"/invoice/{id}/:send","note":"?sendType=EMAIL if not sent"},
            {"method":"PUT","endpoint":"/invoice/{id}/:payment","note":"?paymentDate=X&paymentTypeId=1&paidAmount=amountCurrency"},
        ],
        "write_calls": 2,
    },
    "create_project": {
        "sequence": [
            {"method":"POST","endpoint":"/customer"},
            {"method":"GET","endpoint":"/department"},
            {"method":"POST","endpoint":"/employee","note":"project manager"},
            {"method":"PUT","endpoint":"/employee/entitlement/:grantEntitlementsByTemplate","note":"?employeeId=X&template=ALL_PRIVILEGES"},
            {"method":"POST","endpoint":"/project","note":"name,number:PRJ-XXXX,projectManager:{id},startDate,customer:{id}"},
        ],
        "write_calls": 4,
        "notes": "fixedprice ALL LOWERCASE for fixed-price. isFixedPrice:true.",
    },
    "create_travel_expense": {
        "sequence": [
            {"method":"GET","endpoint":"/department"},
            {"method":"POST","endpoint":"/employee"},
            {"method":"POST","endpoint":"/travelExpense","note":"employee:{id},title,date,travelDetails:{departureDate,returnDate,destination,purpose,isDayTrip:false}"},
            {"method":"GET","endpoint":"/travelExpense/paymentType","note":"save values.0.id"},
            {"method":"GET","endpoint":"/travelExpense/costCategory","note":"find matching: Fly,Taxi,Hotell,Tog,Buss"},
            {"method":"POST","endpoint":"/travelExpense/cost","note":"travelExpense:{id},costCategory:{id},paymentType:{id},amountCurrencyIncVat,currency:{code:NOK,factor:1}"},
        ],
        "write_calls": 3,
        "notes": "currency.factor MUST be 1. No description/comment on cost. Per diem: GET /travelExpense/rateCategory then POST /travelExpense/perDiemCompensation",
    },
    "delete_travel_expense": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"find by email"},
            {"method":"GET","endpoint":"/travelExpense","note":"?employeeId=X&fields=id,title"},
            {"method":"DELETE","endpoint":"/travelExpense/{id}"},
        ],
        "write_calls": 1,
    },
    "register_salary": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"find by email"},
            {"method":"GET","endpoint":"/salary/type","note":"find Fastlonn(number=2000) Bonus(number=2002)"},
            {"method":"POST","endpoint":"/salary/transaction","note":"year,month,payslips:[{employee:{id},specifications:[{salaryType:{id},rate:X,count:1}]}]"},
        ],
        "write_calls": 1,
        "notes": "If arbeidsforhold error: PUT /employee/{id} with dateOfBirth:1990-01-01, then POST /employee/employment {employee:{id},startDate:YYYY-MM-01}",
    },
    "register_hours_invoice": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"find by email/name"},
            {"method":"POST","endpoint":"/customer"},
            {"method":"POST","endpoint":"/project","note":"number:PRJ-XXXX"},
            {"method":"GET","endpoint":"/activity","note":"find Fakturerbart arbeid"},
            {"method":"POST","endpoint":"/timesheet/entry","note":"employee,project,activity,date,hours"},
            {"method":"GET","endpoint":"/ledger/vatType"},
            {"method":"POST","endpoint":"/order","note":"customer+project"},
            {"method":"POST","endpoint":"/order/orderline","note":"count=hours,price=hourlyRate"},
            {"method":"POST","endpoint":"/invoice"},
        ],
        "write_calls": 6,
    },
    "create_supplier_invoice": {
        "sequence": [
            {"method":"POST","endpoint":"/supplier"},
            {"method":"GET","endpoint":"/ledger/vatType","note":"INCOMING 25%: name has Inngaende AND hoy sats"},
            {"method":"GET","endpoint":"/ledger/account","note":"?number=6500 expense"},
            {"method":"GET","endpoint":"/ledger/account","note":"?number=2400 AP"},
            {"method":"POST","endpoint":"/supplierInvoice","note":"amountGross not amount! row>=1! supplier on credit posting!"},
        ],
        "write_calls": 2,
        "notes": "NEVER /ledger/voucher for supplier invoices. Use POST /supplierInvoice.",
    },
    "create_voucher": {
        "sequence": [
            {"method":"GET","endpoint":"/ledger/account","note":"?number=XXXX for each account needed"},
            {"method":"POST","endpoint":"/ledger/voucher","note":"date,description,postings:[{row:1,date,amountCurrency,currency:{code:NOK,factor:1},account:{id,name}}]"},
        ],
        "write_calls": 1,
        "notes": "row starts at 1! factor=1! account needs BOTH id AND name. Debit=positive, Credit=negative.",
    },
    "create_contact": {
        "sequence": [
            {"method":"GET","endpoint":"/customer","note":"find customer by name"},
            {"method":"POST","endpoint":"/contact","note":"firstName,lastName,customer:{id},email,phoneNumberMobile"},
        ],
        "write_calls": 1,
    },
    "update_contact": {
        "sequence": [
            {"method":"GET","endpoint":"/customer","note":"find customer"},
            {"method":"GET","endpoint":"/contact","note":"?customerId=X&fields=id,firstName,lastName"},
            {"method":"PUT","endpoint":"/contact/{id}","note":"include id in body"},
        ],
        "write_calls": 1,
    },
    "delete_employee": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"?query=NAME&fields=id,firstName,lastName"},
            {"method":"DELETE","endpoint":"/employee/{id}"},
        ],
        "write_calls": 1,
    },
    "delete_customer": {
        "sequence": [
            {"method":"GET","endpoint":"/customer","note":"?name=X&fields=id,name"},
            {"method":"DELETE","endpoint":"/customer/{id}"},
        ],
        "write_calls": 1,
    },
    "delete_supplier": {
        "sequence": [
            {"method":"GET","endpoint":"/supplier","note":"?name=X&fields=id,name"},
            {"method":"DELETE","endpoint":"/supplier/{id}"},
        ],
        "write_calls": 1,
    },
    "delete_product": {
        "sequence": [
            {"method":"GET","endpoint":"/product","note":"?name=X&fields=id,name,number"},
            {"method":"DELETE","endpoint":"/product/{id}"},
        ],
        "write_calls": 1,
    },
    "delete_order": {
        "sequence": [
            {"method":"GET","endpoint":"/order","note":"?customerId=X or search by fields"},
            {"method":"DELETE","endpoint":"/order/{id}"},
        ],
        "write_calls": 1,
    },
    "update_product": {
        "sequence": [
            {"method":"GET","endpoint":"/product","note":"?name=X&fields=id,name,number,priceExcludingVatCurrency,version"},
            {"method":"PUT","endpoint":"/product/{id}","note":"include id+version in body"},
        ],
        "write_calls": 1,
    },
    "reverse_payment": {
        "sequence": [
            {"method":"GET","endpoint":"/invoice","note":"?invoiceDateFrom=2000-01-01&invoiceDateTo=2030-12-31"},
            {"method":"PUT","endpoint":"/invoice/{id}/:payment","note":"?paymentDate=TODAY&paymentTypeId=1&paidAmount=-AMOUNT (negative to reverse)"},
        ],
        "write_calls": 1,
        "notes": "Negative paidAmount reverses the payment.",
    },
    "create_project_invoice": {
        "sequence": [
            {"method":"POST","endpoint":"/customer"},
            {"method":"GET","endpoint":"/department"},
            {"method":"POST","endpoint":"/employee","note":"project manager"},
            {"method":"PUT","endpoint":"/employee/entitlement/:grantEntitlementsByTemplate","note":"?employeeId=X&template=ALL_PRIVILEGES"},
            {"method":"GET","endpoint":"/ledger/vatType"},
            {"method":"POST","endpoint":"/project","note":"fixedprice ALL LOWERCASE, isFixedPrice:true"},
            {"method":"POST","endpoint":"/order","note":"customer+project"},
            {"method":"POST","endpoint":"/order/orderline","note":"count:1, price=milestone amount"},
            {"method":"POST","endpoint":"/invoice"},
        ],
        "write_calls": 7,
        "notes": "fixedprice (lowercase!) for fixed price. Milestone = fixedprice * percent/100.",
    },
    "register_hours": {
        "sequence": [
            {"method":"GET","endpoint":"/employee","note":"find by email/name"},
            {"method":"GET","endpoint":"/project","note":"?name=X&fields=id,name"},
            {"method":"GET","endpoint":"/activity","note":"find Fakturerbart arbeid"},
            {"method":"POST","endpoint":"/timesheet/entry","note":"employee,project,activity,date,hours"},
        ],
        "write_calls": 1,
        "notes": "ONLY register hours — no invoice unless task explicitly says so.",
    },
    "enable_department_accounting": {
        "sequence": [
            {"method":"GET","endpoint":"/company/withLoginAccess","note":"get company id"},
            {"method":"PUT","endpoint":"/company","note":"enable department accounting module"},
        ],
        "write_calls": 1,
    },
}


def _load() -> dict:
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text())
            for k, v in SEEDED.items():
                data.setdefault("sequences", {})[k] = v
            return data
        except Exception:
            pass
    return {"sequences": SEEDED.copy(), "learned": {}, "history": []}


def _save(data: dict) -> None:
    try:
        MEMORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    except Exception as e:
        log.error(f"Memory save: {e}")


def get_sequence_hint(task_type: str) -> str:
    with _lock:
        data = _load()
        seq = data.get("sequences", {}).get(task_type) or data.get("learned", {}).get(task_type)
        if not seq:
            return ""
        lines = [f"\n## OPTIMAL SEQUENCE FOR '{task_type}' (follow exactly, fill values from prompt):"]
        for i, s in enumerate(seq.get("sequence", []), 1):
            note = f" — {s['note']}" if s.get("note") else ""
            lines.append(f"  {i}. {s['method']} {s['endpoint']}{note}")
        if seq.get("notes"):
            lines.append(f"  IMPORTANT: {seq['notes']}")
        if seq.get("write_calls"):
            lines.append(f"  TARGET: {seq['write_calls']} write calls minimum")
        lines.append("")
        return "\n".join(lines)


def get_failure_context() -> str:
    return """
## KNOWN API FAILURES — NEVER DO THESE:
- /:send?sendType=MANUAL → 500 error. ALWAYS use sendType=EMAIL
- /:paymentWithResultFields → 404. Use /:payment instead
- vatType id=1 or 2 on products/orderlines → INCOMING VAT, wrong! Use 3=25%, 31=15%, 6=0%
- POST /invoice before /:send → /:payment returns 404. ALWAYS send first
- unit field on POST /product → doesn't exist
- invoice GET fields: remainingAmount, isPaid, status → invalid, don't use
- POST /salary/specification → doesn't exist, use specs inline in /salary/transaction
- userType as integer (1,2) on employee → use string "STANDARD"
- fixedPrice camelCase on project → use fixedprice ALL LOWERCASE
- row:0 in voucher postings → must start at 1
- amountGross missing in supplierInvoice → use amountGross not amount
- POST /ledger/voucher for supplier invoices → use POST /supplierInvoice
- temperature=0 with gpt-5-mini → not supported, remove temperature param
"""


def record_task(prompt: str, task_type: str, write_calls: int,
                error_calls: int, completed: bool, steps: list = None) -> None:
    with _lock:
        data = _load()
        data.setdefault("history", []).append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt[:100],
            "task_type": task_type,
            "write": write_calls,
            "errors": error_calls,
            "ok": completed,
        })
        data["history"] = data["history"][-300:]
        # Learn new sequences not in seeded
        if completed and error_calls == 0 and steps and task_type not in SEEDED:
            stripped = [{"method": s.get("method"), "endpoint": re.sub(r'/\d{5,}', '/{id}', s.get("endpoint", ""))} for s in steps]
            data.setdefault("learned", {})[task_type] = {"sequence": stripped, "write_calls": write_calls}
            log.info(f"Learned new sequence: {task_type}")
        _save(data)


def get_stats() -> dict:
    with _lock:
        data = _load()
        return {
            "seeded_sequences": list(SEEDED.keys()),
            "learned_sequences": list(data.get("learned", {}).keys()),
            "tasks_run": len(data.get("history", [])),
        }


# Public alias for main.py
def _load_public():
    return _load()