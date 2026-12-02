"""Export the wrong selections of KenLM (3gram_100) and the LLMs to one Excel file.

One sheet per model, one row per error: reference, selected candidate, error type,
the words that differ, a short reason, and both perplexities. A summary sheet counts the types.

Usage: python export_errors.py   (run after score.py and bonus.py; an LLM without results is skipped)
Output: results/errors.xlsx
"""
import difflib
import json
import os
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

MODELS = {"KenLM 3gram_100": "3gram_100", "LLM Qwen2.5-1.5B": "qwen", "LLM MamayLM-4B": "mamay"}
MODELS = {name: m for name, m in MODELS.items() if os.path.exists(f"results/{m}.jsonl")}
TYPES = ["split", "longer", "shorter", "word"]
REASONS = {
    "split": "A word with '-' or ' is split into parts. The parts are frequent, "
             "so the perplexity per word is lower.",
    "longer": "The selection has an extra or repeated word. Extra likely words "
              "lower the perplexity per word.",
    "shorter": "The selection misses a word. The shorter sentence is still fluent, "
               "so the model prefers it.",
    "word": "A different word or word form (often a misspelling) gets a higher "
            "probability than the correct one.",
}
HEADERS = ["utt_id", "Reference", "Selected", "Error type", "Difference (reference -> selected)",
           "Reason", "Perplexity reference", "Perplexity selected"]
FONT = "Arial"


def load(name):
    with open(f"results/{name}.jsonl", encoding="utf-8") as f:
        return {r["utt_id"]: r for r in map(json.loads, f)}


def error_type(ref, sel):
    """The same rule as in errors.py."""
    if re.sub(r"[-']", " ", ref).split() == re.sub(r"[-']", " ", sel).split():
        return "split"
    if len(sel.split()) > len(ref.split()):
        return "longer"
    if len(sel.split()) < len(ref.split()):
        return "shorter"
    return "word"


def difference(ref, sel):
    """Word-level differences, for example 'дніпро-1 -> дніпро 1' or '+ відео'."""
    a, b = ref.split(), sel.split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if op == "replace":
            parts.append(f"{' '.join(a[i1:i2])} -> {' '.join(b[j1:j2])}")
        elif op == "delete":
            parts.append(f"- {' '.join(a[i1:i2])}")
        elif op == "insert":
            parts.append(f"+ {' '.join(b[j1:j2])}")
    return "; ".join(parts)


def style_header(ws):
    for cell in ws[1]:
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="44546A")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"


wb = Workbook()
summary = wb.active
summary.title = "Summary"

for sheet_name, model in MODELS.items():
    ws = wb.create_sheet(sheet_name)
    ws.append(HEADERS)
    for r in load(model).values():
        if r["correct"]:
            continue
        t = error_type(r["reference"], r["selected"])
        ws.append([r["utt_id"], r["reference"], r["selected"], t,
                   difference(r["reference"], r["selected"]), REASONS[t],
                   r["perplexities"][0], min(r["perplexities"])])
    style_header(ws)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name=FONT)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        row[6].number_format = row[7].number_format = "#,##0.00"
    for col, width in zip("ABCDEFGH", [14, 50, 50, 11, 32, 45, 16, 16]):
        ws.column_dimensions[col].width = width
    ws.auto_filter.ref = ws.dimensions

# Summary: counts per error type, computed with formulas from the model sheets
summary.append(["Error type"] + list(MODELS))
for i, t in enumerate(TYPES, start=2):
    summary.append([t] + [f"=COUNTIF('{name}'!D:D,A{i})" for name in MODELS])
total = len(TYPES) + 2
cols = "BCD"[:len(MODELS)]
summary.append(["Total errors"] + [f"=SUM({c}2:{c}{total - 1})" for c in cols])
summary.append(["Accuracy (500 records)"] + [f"=1-{c}{total}/500" for c in cols])
summary.append([])
summary.append(["Source: results/3gram_100.jsonl (score.py) and results/<llm>.jsonl (bonus.py)."])
style_header(summary)
for row in summary.iter_rows(min_row=2):
    for cell in row:
        cell.font = Font(name=FONT, bold=cell.row in (total, total + 1))
for c in cols:
    summary[f"{c}{total + 1}"].number_format = "0.000"
for col, width in zip("ABCD", [24, 20, 20, 20]):
    summary.column_dimensions[col].width = width

wb.save("results/errors.xlsx")
print("Saved results/errors.xlsx")
