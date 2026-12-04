"""Веб-рівень застосунку: сторінка діалогу і JSON-ендпоінт.

Цей файл не має знати ані про провайдера моделі, ані про те, як
складається запит, ані про те, як виглядає схема відповіді, — усе це
лишається в `app/llm.py` і `app/schema.py`. Тут вирішується інше: що
застосунок приймає від сторінки, що віддає їй і з яким HTTP-статусом.

Запуск із папки pr4:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import llm
from .sessions import store

# Журнал: у консоль і у файл app.log (файл у .gitignore). Ключ і повні тексти
# клієнтів у журнал не пишемо — лише факти збоїв.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("app.log", encoding="utf-8")],
)
log = logging.getLogger("support.web")

app = FastAPI(title="Помічник служби підтримки — ПР4")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"

MAX_MESSAGE_CHARS = 2000


class ChatRequest(BaseModel):
    """Те, що надсилає сторінка: нове повідомлення й ідентифікатор розмови.

    Історію сторінка більше не надсилає: її веде сервер (`app/sessions.py`).
    Причина — довіра: історія від клієнта могла б містити підроблену репліку
    помічника, і модель сприйняла б її як власну. Без `session_id` (або з
    невідомим) починається нова розмова.
    """

    message: str
    session_id: str | None = None


def load_context() -> str:
    """Прочитати правила організації. Це дані застосунку: файл читається на
    кожен запит, тож заміна `context.md` змінює поведінку без перезапуску."""
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку діалогу."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/stats")
def api_stats() -> dict:
    """Скільки разів трапився кожен вид збою (для звіту й налагодження)."""
    return llm.get_stats()


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    """Повернути структуровану відповідь помічника.

    Відповідь: `result` (перевірена за схемою; текст для клієнта в
    `result.reply`), `model`, `elapsed`, `usage`, `estimate`, `attempts`,
    `fallback`, `session_id`.

    Статуси: 400 — порожнє чи задовге повідомлення; 429 — ліміти; 500 —
    ключ/налаштування; 503 — сервіс недоступний; 504 — таймаут; 502 — інша
    помилка постачальника. Невалідна відповідь моделі помилкою не стає:
    після повтору клієнт отримує безпечну відповідь, а звернення йде
    оператору (`result.handoff`, `result.flags` містить `fallback`).
    """
    message = payload.message.strip()
    if not message:
        raise HTTPException(400, "Повідомлення порожнє. Напишіть, з чим потрібна допомога.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(400, f"Повідомлення задовге (понад {MAX_MESSAGE_CHARS} символів).")

    session_id, history = store.open(payload.session_id)
    try:
        answer = llm.ask(message, history, load_context())
    except llm.LLMError as exc:
        log.error("збій моделі (%s): %s", type(exc).__name__, exc)
        raise HTTPException(exc.status, exc.public_message)
    except FileNotFoundError:
        log.error("не знайдено context.md")
        raise HTTPException(500, "Сервіс не налаштований належним чином.")

    # Розмову запамʼятовуємо лише після успіху, щоб повтор після збою не
    # дублював репліку клієнта. В історію йде текст відповіді, не весь JSON.
    store.append(session_id, message, answer["result"]["reply"])
    return {**answer, "session_id": session_id}
