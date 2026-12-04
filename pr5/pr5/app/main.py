"""Веб-рівень застосунку: сторінка пошуку і JSON-ендпоінти.

Цей файл не знає ані якою моделлю отримано вектори, ані як влаштований
індекс, ані як ранжує пошук за словами — усе це лишається в модулях
`app/embeddings.py`, `app/index.py`, `app/keyword.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає їй і з яким
HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr5),
а тут лише читається при старті.

Запуск із папки pr5:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import math
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from app import documents, embeddings, index, keyword

MODES = ("semantic", "keyword", "both")
MAX_QUERY_CHARS = 1000
MAX_TOP_K = 50

# Запобіжник аудиторії. Стоїть на сервері, а не на сторінці: користувач
# його не вимикає. Задається в .env; порожнє значення — режим оператора
# (бачить усе). Клієнтський вебзастосунок має мати «клієнти».
FORCED_AUDIENCE = os.getenv("FORCED_AUDIENCE", "").strip()

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class SearchRequest(BaseModel):
    """Те, що надсилає сторінка.

    `mode` — `semantic`, `keyword` або `both`. `filters` — умови на
    метадані фрагментів, наприклад `{"category": "інструкція"}`; порожній
    словник означає «без фільтрів». `threshold` — поріг схожості для
    семантичного пошуку; `None` — узяти значення з конфігурації.
    """

    query: str
    mode: str = "both"
    top_k: int = index.DEFAULT_TOP_K
    filters: dict = {}
    threshold: float | None = None


def hit_to_dict(hit: index.Hit) -> dict:
    """Перетворити влучення на те, що піде на сторінку."""
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


@app.exception_handler(RequestValidationError)
def bad_payload(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Невалідне тіло запиту — зрозуміла відповідь замість списку помилок pydantic."""
    fields = ", ".join(".".join(str(p) for p in e["loc"][1:]) or "тіло" for e in exc.errors())
    return JSONResponse({"detail": f"некоректні параметри запиту: {fields}"}, status_code=400)


@app.on_event("startup")
def load_indexes() -> None:
    """Прочитати збудований індекс і зібрати індекс за словами з тих
    самих фрагментів.

    Якщо індексу на диску немає, застосунок усе одно стартує: сторінка
    має відкритися й пояснити, що робити. Як саме повідомити про це
    користувачеві — вирішуєте ви; каркас лише лишає `app.state.index`
    порожнім.
    """
    app.state.index = None
    app.state.keyword_index = None
    app.state.problem = None
    app.state.stale = False
    try:
        idx = index.load()
    except index.IndexNotBuilt as exc:
        app.state.problem = str(exc)
        print(f"Індекс не завантажено: {exc}")
        return
    # Індекс має бути збудований тими самими моделлю й префіксами, що й
    # запити зараз: інакше вектори непорівнянні й видача — сміття.
    built = {"model": idx.model_name,
             "query_prefix": idx.extra.get("query_prefix"),
             "passage_prefix": idx.extra.get("passage_prefix")}
    if built != embeddings.settings():
        app.state.problem = (f"індекс збудовано з налаштуваннями {built}, а в .env — "
                             f"{embeddings.settings()}; перебудуйте: python ingest.py")
        print(f"Індекс не використано: {app.state.problem}")
        return
    app.state.index = idx
    app.state.keyword_index = keyword.build(idx.chunks)
    app.state.stale = idx.extra.get("docs_fingerprint") != documents.collection_fingerprint()
    try:
        embeddings.get_model()  # один раз на старті, а не на першому запиті
    except Exception as exc:  # noqa: BLE001
        app.state.problem = f"модель ембедінгів недоступна: {type(exc).__name__}: {exc}"
        print(app.state.problem)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку пошуку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю.

    Сторінка викликає це при відкритті, щоб показати підказку, якщо
    індексу ще немає.
    """
    idx = app.state.index
    if idx is None:
        return {"ready": False,
                "hint": app.state.problem or "індекс не збудовано — виконайте python ingest.py"}
    sources = {chunk.source for chunk in idx.chunks}
    status = {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
        "forced_audience": FORCED_AUDIENCE or None,
    }
    if app.state.stale:
        status["warning"] = "документи змінилися після побудови індексу — виконайте python ingest.py"
    return status


def check_filters(raw: dict) -> dict:
    """Звести фільтри користувача до безпечного вигляду й накласти
    обовʼязкові. Порожні значення відкидаються; запобіжник аудиторії
    перекриває вибір користувача."""
    filters = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, (str, int, float)):
            raise HTTPException(400, "фільтри мають вигляд {поле: значення}")
        if str(value).strip():
            filters[key] = str(value).strip()
    if FORCED_AUDIENCE:
        asked = filters.get("audience")
        if asked and asked.casefold() not in (FORCED_AUDIENCE.casefold(), "*"):
            raise HTTPException(403, f"цей застосунок показує лише документи для аудиторії «{FORCED_AUDIENCE}»")
        filters["audience"] = FORCED_AUDIENCE
    return filters


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    """Виконати пошук і повернути влучення обох способів.

    Статуси: 400 — некоректний запит чи параметри (порожній запит, невідомий
    режим чи поле фільтра, top_k, поріг); 403 — спроба обійти запобіжник
    аудиторії; 503 — індекс не готовий або модель недоступна.
    """
    query = payload.query.strip()
    if not query:
        raise HTTPException(400, "порожній запит — введіть, що шукати")
    if len(query) > MAX_QUERY_CHARS:
        raise HTTPException(400, f"запит задовгий (понад {MAX_QUERY_CHARS} символів)")
    if payload.mode not in MODES:
        raise HTTPException(400, f"невідомий режим «{payload.mode}»; доступні: {', '.join(MODES)}")
    if not 1 <= payload.top_k <= MAX_TOP_K:
        raise HTTPException(400, f"top_k має бути від 1 до {MAX_TOP_K}")
    threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD
    if threshold is not None and not (math.isfinite(threshold) and -1 <= threshold <= 1):
        raise HTTPException(400, "поріг схожості має бути числом від -1 до 1")
    filters = check_filters(payload.filters)

    idx = app.state.index
    if idx is None:
        raise HTTPException(503, app.state.problem or "індекс не збудовано — виконайте python ingest.py")

    result: dict = {"query": query, "semantic": None, "keyword": None, "elapsed": {}}
    try:
        if payload.mode in ("semantic", "both"):
            started = time.perf_counter()
            try:
                vector = embeddings.embed_query(query)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(503, f"модель ембедінгів недоступна: {type(exc).__name__}") from exc
            encoded = time.perf_counter()
            hits = index.search(idx, vector, top_k=payload.top_k,
                                filters=filters or None, threshold=threshold)
            finished = time.perf_counter()
            # Час семантичного пошуку — разом із кодуванням запиту (його
            # доводиться платити на кожен запит); окремо — теж.
            result["elapsed"]["semantic"] = finished - started
            result["elapsed"]["semantic_encode"] = encoded - started
            result["semantic"] = [hit_to_dict(h) for h in hits]

        if payload.mode in ("keyword", "both"):
            started = time.perf_counter()
            hits = keyword.search(app.state.keyword_index, query,
                                  top_k=payload.top_k, filters=filters or None)
            result["elapsed"]["keyword"] = time.perf_counter() - started
            result["keyword"] = [hit_to_dict(h) for h in hits]
    except index.SearchError as exc:
        raise HTTPException(400, str(exc)) from exc

    return result
