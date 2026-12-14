"""Synthetic Indian B2B invoices (plain text) with ground truth, reproducible from a seed.

GSTINs follow the 15-character format only (2-digit state code, PAN-like 10 chars, entity digit, 'Z', check
character); they are random and are not valid registrations. Names come from Faker (en_IN).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from datetime import date, timedelta

from faker import Faker

SCORED_FIELDS = ["invoice_number", "invoice_date", "vendor_name", "vendor_gstin", "buyer_name",
                 "subtotal", "tax_amount", "total_amount"]

COMPANY_SUFFIXES = ["Pvt. Ltd.", "Private Limited", "Traders", "Industries", "Enterprises", "& Sons",
                    "Logistics LLP", "Engineering Works", "Agencies", "Exports"]
ITEMS = [("Hex bolts M10 (box of 100)", 450, 1200), ("Industrial safety gloves", 80, 260),
         ("Copper wire 2.5 sq mm (90 m)", 1800, 4200), ("Corrugated cartons 5-ply", 22, 65),
         ("LED panel light 18W", 350, 900), ("Hydraulic oil 20 L", 2400, 5200),
         ("Printer toner cartridge", 1500, 3800), ("Office chair, ergonomic", 3500, 9800),
         ("Annual maintenance contract", 12000, 60000), ("Stainless steel pipe 1in (6 m)", 900, 2600),
         ("Packing tape 48 mm", 35, 90), ("Bearing 6205-2RS", 120, 380), ("Laptop 14in i5/16GB", 52000, 78000),
         ("Freight charges", 800, 6500), ("Welding electrodes (5 kg)", 700, 1600)]
GST_RATES = [5, 12, 18, 28]
CURRENCY = ["Rs.", "INR", "₹"]
DATE_FORMATS = ["dmy_slash", "d_mon_y", "iso"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class Invoice:
    invoice_id: str
    template: str
    text: str
    truth: dict


def indian_grouping(x: float) -> str:
    """123456.5 -> '1,23,456.50' (lakh/crore grouping)."""
    neg = x < 0
    s = f"{abs(x):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return ("-" if neg else "") + whole + "." + frac


def money(x: float, cur: str) -> str:
    return f"{cur} {indian_grouping(x)}" if cur != "₹" else f"₹{indian_grouping(x)}"


def fmt_date(d: date, style: str) -> str:
    if style == "dmy_slash":
        return d.strftime("%d/%m/%Y")
    if style == "d_mon_y":
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    return d.isoformat()


def gstin(rng: random.Random, state: int | None = None) -> str:
    up = string.ascii_uppercase
    st = state if state is not None else rng.randint(1, 37)
    pan = "".join(rng.choice(up) for _ in range(5)) + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(up)
    return f"{st:02d}{pan}{rng.randint(1, 9)}Z{rng.choice(string.digits + up)}"


def company(f: Faker, rng: random.Random) -> str:
    return f"{f.last_name()} {rng.choice(COMPANY_SUFFIXES)}"


def _address(f: Faker) -> str:
    return f"{f.street_address().replace(chr(10), ', ')}, {f.city()} {f.postcode()}"


def generate(n: int = 50, seed: int = 42) -> list[Invoice]:
    rng = random.Random(seed)
    f = Faker("en_IN")
    f.seed_instance(seed)
    out = []
    for i in range(n):
        template = "A" if i % 2 == 0 else "B"
        vendor, buyer = company(f, rng), company(f, rng)
        v_gst, b_gst = gstin(rng), gstin(rng)
        d = date(2025, 4, 1) + timedelta(days=rng.randint(0, 600))
        dstyle = DATE_FORMATS[rng.randrange(3)]
        cur = CURRENCY[rng.randrange(3)]
        fy = f"{d.year if d.month >= 4 else d.year - 1}-{(d.year + 1 if d.month >= 4 else d.year) % 100:02d}"
        inv_no = rng.choice([f"INV/{fy}/{rng.randint(1, 9999):04d}", f"{vendor[:3].upper()}-{rng.randint(10000, 99999)}",
                             f"GST/{d.year % 100}/{rng.randint(100, 999)}"])
        lines = []
        for name, lo, hi in rng.sample(ITEMS, rng.randint(2, 5)):
            qty = rng.randint(1, 40) if hi < 5000 else rng.randint(1, 3)
            rate = round(rng.uniform(lo, hi), 2)
            lines.append((name, qty, rate, round(qty * rate, 2)))
        subtotal = round(sum(l[3] for l in lines), 2)
        rate_pct = rng.choice(GST_RATES)
        intra = rng.random() < 0.5  # same state: CGST+SGST, else IGST
        if intra:
            half = round(subtotal * rate_pct / 200, 2)
            tax_lines = [(f"CGST @ {rate_pct / 2:g}%", half), (f"SGST @ {rate_pct / 2:g}%", half)]
            b_gst = v_gst[:2] + b_gst[2:]
        else:
            tax_lines = [(f"IGST @ {rate_pct}%", round(subtotal * rate_pct / 100, 2))]
        tax = round(sum(t[1] for t in tax_lines), 2)
        total = round(subtotal + tax, 2)
        truth = {"invoice_number": inv_no, "invoice_date": d.isoformat(), "vendor_name": vendor, "vendor_gstin": v_gst,
                 "buyer_name": buyer, "subtotal": subtotal, "tax_amount": tax, "total_amount": total}
        render = _template_a if template == "A" else _template_b
        text = render(f, vendor, v_gst, buyer, b_gst, inv_no, fmt_date(d, dstyle), lines, tax_lines, subtotal, tax,
                      total, cur)
        out.append(Invoice(f"inv{i:03d}", template, text, truth))
    return out


def _template_a(f, vendor, v_gst, buyer, b_gst, inv_no, dstr, lines, tax_lines, subtotal, tax, total, cur) -> str:
    rows = "\n".join(f"{i + 1:>2}. {n:<34} {q:>4} x {indian_grouping(r):>12} = {indian_grouping(a):>14}"
                     for i, (n, q, r, a) in enumerate(lines))
    taxes = "\n".join(f"{lbl:<22}{money(v, cur):>20}" for lbl, v in tax_lines)
    return f"""TAX INVOICE
{vendor}
{_address(f)}
GSTIN: {v_gst}    Phone: {f.phone_number()}

Invoice No: {inv_no}
Invoice Date: {dstr}
Place of Supply: {f.state()}

Billed To:
{buyer}
{_address(f)}
GSTIN: {b_gst}

Sr. Description                          Qty         Rate           Amount
{rows}

Taxable Value         {money(subtotal, cur):>20}
{taxes}
Total GST             {money(tax, cur):>20}
Grand Total           {money(total, cur):>20}

Amount payable within 30 days. Subject to local jurisdiction.
For {vendor} - Authorised Signatory"""


def _template_b(f, vendor, v_gst, buyer, b_gst, inv_no, dstr, lines, tax_lines, subtotal, tax, total, cur) -> str:
    rows = "\n".join(f"| {n} | {q} | {indian_grouping(r)} | {indian_grouping(a)} |" for n, q, r, a in lines)
    taxes = "\n".join(f"{lbl}: {money(v, cur)}" for lbl, v in tax_lines)
    return f"""Buyer: {buyer} (GSTIN {b_gst})
Ship to: {_address(f)}

== INVOICE ==
Bill #: {inv_no}          Dated: {dstr}
Seller: {vendor}
Seller GSTIN: {v_gst}
Seller address: {_address(f)}

| Item | Qty | Unit price | Line total |
|---|---|---|---|
{rows}

Sub-total: {money(subtotal, cur)}
{taxes}
Tax total: {money(tax, cur)}
AMOUNT DUE: {money(total, cur)}

Bank: {f.last_name()} Bank, A/c {f.random_number(digits=12, fix_len=True)}, IFSC {f.lexify('????').upper()}0{f.random_number(digits=6, fix_len=True)}
E&OE."""
