"""Прогін набору запитів обома способами — без веб-рівня.

Запуск із папки pr5:

    python compare/run.py --label base
    python compare/run.py --label chunk400 --note "CHUNK_SIZE=400"
    python compare/run.py --diff base chunk400

Читає compare/queries.json (немає — queries.example.json), викликає модулі
напряму з однаковим top-k і без запобіжника аудиторії (він живе у веб-
рівні), для запитів з полем «фільтр» застосовує його. Для кожного запиту й
способу фіксує позицію очікуваного документа (серед РІЗНИХ документів
видачі), оцінку першого результату, оцінку очікуваного, що стоїть вище, і
час. Результат — compare/results/<label>.json і .md; наприкінці зведення
hit@1/hit@3 і підказка для порога схожості.

Індекс має бути збудований поточними налаштуваннями (`python ingest.py`).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings, index, keyword  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
DEPTH = 50  # скільки фрагментів брати перед згортанням до документів


def collapse(hits):
    """Фрагменти → документи: перша (найкраща) поява кожного джерела."""
    seen, docs = set(), []
    for h in hits:
        if h.chunk.source not in seen:
            seen.add(h.chunk.source)
            docs.append((h.chunk.source, h.score))
    return docs


def evaluate(docs, expected):
    row = {"top1": docs[0][0] if docs else None,
           "top1_score": round(docs[0][1], 4) if docs else None,
           "position": None, "expected_score": None, "above": None}
    if expected:
        for pos, (src, score) in enumerate(docs, start=1):
            if src == expected:
                row["position"], row["expected_score"] = pos, round(score, 4)
                if pos > 1:
                    row["above"] = {"source": docs[0][0], "score": round(docs[0][1], 4)}
                break
    return row


def run(label: str, note: str) -> dict:
    path = HERE / "queries.json"
    path = path if path.exists() else HERE / "queries.example.json"
    queries = json.loads(path.read_text(encoding="utf-8"))["запити"]
    idx = index.load()
    kidx = keyword.build(idx.chunks)
    embeddings.get_model()  # прогрів, щоб перший запит не нести завантаження моделі
    rows = []
    for q in queries:
        filters, expected = q.get("фільтр") or None, q.get("очікуваний_документ") or ""
        t = time.perf_counter()
        vec = embeddings.embed_query(q["запит"])
        t_enc = time.perf_counter() - t
        sem = collapse(index.search(idx, vec, top_k=DEPTH, filters=filters, threshold=None))
        t_sem = time.perf_counter() - t
        t = time.perf_counter()
        kw = collapse(keyword.search(kidx, q["запит"], top_k=DEPTH, filters=filters))
        t_kw = time.perf_counter() - t
        rows.append({"вид": q.get("вид", ""), "запит": q["запит"], "очікуваний": expected,
                     "фільтр": filters,
                     "semantic": {**evaluate(sem, expected), "ms": round(t_sem * 1000, 1),
                                  "ms_encode": round(t_enc * 1000, 1)},
                     "keyword": {**evaluate(kw, expected), "ms": round(t_kw * 1000, 1)}})
    out = {"label": label, "note": note, "model": idx.model_name,
           "settings": {**embeddings.settings(), "chunk_size": idx.extra.get("chunk_size"),
                        "chunk_overlap": idx.extra.get("chunk_overlap"),
                        "chunks": len(idx), "stem_len": keyword.STEM_LEN},
           "rows": rows, "summary": summarize(rows)}
    return out


def summarize(rows):
    have = [r for r in rows if r["очікуваний"]]
    s = {"queries_with_answer": len(have)}
    for mode in ("semantic", "keyword"):
        pos = [r[mode]["position"] for r in have]
        s[mode] = {"hit@1": sum(p == 1 for p in pos), "hit@3": sum(p is not None and p <= 3 for p in pos)}
    present = [r["semantic"]["top1_score"] for r in have if r["semantic"]["top1_score"] is not None]
    absent = [r["semantic"]["top1_score"] for r in rows if not r["очікуваний"]]
    s["semantic_top1_scores"] = {"with_answer_min": min(present, default=None),
                                 "with_answer_median": statistics.median(present) if present else None,
                                 "without_answer_max": max(absent, default=None)}
    return s


def write(out: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    label = out["label"]
    (RESULTS / f"{label}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Прогін «{label}»", "", f"{out['note']}", "", f"Налаштування: `{out['settings']}`", "",
             "Позиція — серед різних документів видачі; «—» — очікуваного немає в top-50.", "",
             "| Вид | Запит | Сем. поз. | Сем. top1 (оцінка) | Сем. очікуваний | Слова поз. | Слова top1 | мс сем./слова |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        sm, kw = r["semantic"], r["keyword"]
        pos = lambda m: m["position"] if r["очікуваний"] and m["position"] else ("—" if r["очікуваний"] else "")
        lines.append(f"| {r['вид']} | {r['запит'][:45]} | {pos(sm)} | {sm['top1']} ({sm['top1_score']}) | "
                     f"{sm['expected_score']} | {pos(kw)} | {kw['top1']} ({kw['top1_score']}) | "
                     f"{sm['ms']}/{kw['ms']} |")
    s = out["summary"]
    lines += ["", f"**Зведення** (запитів із відповіддю: {s['queries_with_answer']})", "",
              f"- семантичний: hit@1 = {s['semantic']['hit@1']}, hit@3 = {s['semantic']['hit@3']}",
              f"- за словами: hit@1 = {s['keyword']['hit@1']}, hit@3 = {s['keyword']['hit@3']}",
              f"- оцінки top1 семантичного: {s['semantic_top1_scores']}"]
    (RESULTS / f"{label}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nЗбережено: {RESULTS / label}.json і .md")


def diff(a: str, b: str) -> None:
    ra = json.loads((RESULTS / f"{a}.json").read_text(encoding="utf-8"))
    rb = json.loads((RESULTS / f"{b}.json").read_text(encoding="utf-8"))
    print(f"{a} → {b}: змінилися позиції очікуваного документа")
    for x, y in zip(ra["rows"], rb["rows"]):
        for mode in ("semantic", "keyword"):
            if x[mode]["position"] != y[mode]["position"]:
                print(f"  [{mode}] {x['запит'][:50]!r}: {x[mode]['position']} → {y[mode]['position']}")
    for name, r in ((a, ra), (b, rb)):
        s = r["summary"]
        print(f"  {name}: сем. hit@1/3 = {s['semantic']['hit@1']}/{s['semantic']['hit@3']}, "
              f"слова = {s['keyword']['hit@1']}/{s['keyword']['hit@3']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="base")
    ap.add_argument("--note", default="")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.diff:
        diff(*args.diff)
    else:
        try:
            write(run(args.label, args.note))
        except index.IndexNotBuilt as exc:
            sys.exit(str(exc))
