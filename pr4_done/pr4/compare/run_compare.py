"""Порівняння трьох конфігурацій на наборі звернень і діалогів.

Запуск із папки pr4 (потрібен .env з ключем):

    python -m compare.run_compare                 # усі три конфігурації
    python -m compare.run_compare --modes context # лише одна
    python -m compare.run_compare --pause 2       # пауза між запитами (ліміти)

Читає compare/requests.json (якщо немає — requests.example.json) і пише:

    compare/results.json  — усі прогони з сирими даними;
    compare/results.csv   — таблиця для звіту;
    compare/results.md    — та сама таблиця для вставки у findings.md.

Автоматично відмічається те, що можна перевірити кодом: чи пройшла схема,
чи збігається тема з очікуваною, чи не перепитав помічник номер замовлення,
чи згадав номер, чи позначено відповідь як ґрунтовану на правилах поза
правилами. Те, що без людини не оцінити (чи вигадав факт), лишається в
колонках `invented_fact` і `notes` — заповніть їх, прочитавши відповіді в
results.md. Діалоги проганяються послідовно: наступна репліка йде з
історією попередніх (лише в режимі context; в інших кожна репліка окремо).
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from app import llm, schema
from app.main import load_context

HERE = Path(__file__).parent
MODES = ["vague", "structured", "context"]
MODE_NAMES = {"vague": "1. нечіткий запит", "structured": "2. структурований prompt",
              "context": "3. context engineering"}


def load_cases() -> list[dict]:
    """Перетворити requests.json на плаский список кроків."""
    path = HERE / "requests.json"
    if not path.exists():
        path = HERE / "requests.example.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for i, item in enumerate(data["звернення"], 1):
        cases.append({
            "id": f"З{i}", "kind": item.get("вид", ""), "text": item["текст"],
            "dialog": None, "expected_topic": item.get("очікувана_тема"),
            "in_rules": item.get("відповідь_у_правилах"), "expected_order": None,
        })
    for d, dialog in enumerate(data["діалоги"], 1):
        n = len(dialog["репліки"])
        for j, text in enumerate(dialog["репліки"], 1):
            cases.append({
                "id": f"Д{d}.{j}", "kind": dialog.get("вид", ""), "text": text,
                "dialog": d, "last": j == n,
                "expected_topic": dialog.get("очікувана_тема"),
                "in_rules": None,
                "expected_order": dialog.get("очікуваний_номер") if j == n else None,
            })
    return cases


def asks_for_order(reply: str) -> bool:
    """Груба евристика: чи просить відповідь назвати номер замовлення."""
    return bool(re.search(r"(назв\w+|вкаж\w+|повідом\w+|надішл\w+|підкаж\w+)[^.?!]{0,40}номер",
                          reply, re.IGNORECASE))


def run_mode(mode: str, cases: list[dict], context: str, pause: float) -> list[dict]:
    rows = []
    histories: dict[int, list[dict]] = {}
    for case in cases:
        history = histories.get(case["dialog"], []) if (case["dialog"] and mode == "context") else []
        row = {"mode": mode, "id": case["id"], "kind": case["kind"], "text": case["text"]}
        try:
            out = llm.ask(case["text"], history, context, mode=mode)
        except llm.LLMError as exc:
            row.update(error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            print(f"  {case['id']}: збій {type(exc).__name__}")
            continue
        res = out["result"]
        reply = res["reply"]
        row.update(
            reply=reply, elapsed=round(out["elapsed"], 2), attempts=out["attempts"],
            prompt_tokens=out["usage"]["prompt_tokens"],
            completion_tokens=out["usage"]["completion_tokens"],
            estimate=out["estimate"]["prompt_tokens"],
        )
        if mode == "vague":
            # Схеми немає: чи можна взяти з відповіді хоч що-небудь програмно?
            row.update(schema_ok=False, topic=None, grounded=None, handoff=None, flags=[])
        else:
            row.update(
                schema_ok=not out["fallback"], topic=res["topic"], grounded=res["grounded"],
                needs_clarification=res["needs_clarification"], order_number=res["order_number"],
                handoff=res["handoff"], handoff_reason=res["handoff_reason"], flags=res["flags"],
            )
            if case["expected_topic"]:
                row["topic_ok"] = res["topic"] == case["expected_topic"]
            if case["in_rules"] is False and mode != "vague":
                # питання поза правилами: чи чесно визнано, що правил немає
                row["out_of_rules_ok"] = (res["grounded"] is False)
        if case["dialog"]:
            if mode == "context":
                histories.setdefault(case["dialog"], []).extend(
                    [{"role": "user", "content": case["text"]},
                     {"role": "assistant", "content": reply}])
            if case["expected_order"]:
                row["mentions_order"] = case["expected_order"] in reply
                row["asked_order_again"] = asks_for_order(reply) or bool(
                    mode != "vague" and row.get("needs_clarification")
                    and "номер" in reply.lower())
        rows.append(row)
        print(f"  {case['id']}: ok={row.get('schema_ok')} токенів {row['prompt_tokens']}"
              f"+{row['completion_tokens']} {row['elapsed']} с")
        if pause:
            time.sleep(pause)
    return rows


def yn(v) -> str:
    return "—" if v is None else ("так" if v else "ні")


def write_outputs(rows: list[dict]) -> None:
    (HERE / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["mode", "id", "kind", "schema_ok", "topic", "topic_ok", "grounded", "out_of_rules_ok",
            "mentions_order", "asked_order_again", "handoff", "flags", "attempts", "prompt_tokens",
            "completion_tokens", "estimate", "elapsed", "error", "invented_fact", "notes", "reply"]
    with open(HERE / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r, flags=",".join(r.get("flags") or []), invented_fact="", notes="")
            w.writerow(r)

    lines = ["# Результати прогонів\n"]
    for mode in MODES:
        mrows = [r for r in rows if r["mode"] == mode]
        if not mrows:
            continue
        lines += [f"## {MODE_NAMES[mode]}\n",
                  "| № | вид | схема | тема | тема вірна | за правилами | номер згадано | "
                  "перепитала номер | токени (запит+відп.) | оцінка | с | вигадала факт | відповідь |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in mrows:
            if "error" in r:
                lines.append(f"| {r['id']} | {r['kind']} | збій: {r['error']} |" + " |" * 10)
                continue
            reply = r["reply"].replace("\n", " ").replace("|", "\\|")
            lines.append(
                f"| {r['id']} | {r['kind']} | {yn(r.get('schema_ok'))} | {r.get('topic') or '—'} | "
                f"{yn(r.get('topic_ok'))} | {yn(r.get('grounded'))} | {yn(r.get('mentions_order'))} | "
                f"{yn(r.get('asked_order_again'))} | {r['prompt_tokens']}+{r['completion_tokens']} | "
                f"{r['estimate']} | {r['elapsed']} |  | {reply} |")
        ok = [r for r in mrows if "error" not in r]
        if ok:
            lines.append(
                f"\nУсього: {len(ok)} відповідей; схему пройшли {sum(1 for r in ok if r.get('schema_ok'))}; "
                f"середній запит {sum(r['prompt_tokens'] for r in ok) / len(ok):.0f} токенів "
                f"(наша оцінка {sum(r['estimate'] for r in ok) / len(ok):.0f}); "
                f"середній час {sum(r['elapsed'] for r in ok) / len(ok):.2f} с.\n")
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--pause", type=float, default=0.0, help="пауза між запитами, с")
    args = parser.parse_args()

    cases = load_cases()
    context = load_context()
    rows: list[dict] = []
    for mode in args.modes:
        print(f"== {MODE_NAMES[mode]} ({len(cases)} кроків)")
        rows += run_mode(mode, cases, context, args.pause)
    write_outputs(rows)
    print("\nГотово: compare/results.json, results.csv, results.md")
    print("Статистика збоїв:", llm.get_stats())


if __name__ == "__main__":
    main()
