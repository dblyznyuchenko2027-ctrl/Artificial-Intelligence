"""Історія розмов на сервері.

Рішення: історію веде сервер, а не сторінка. Клієнт надсилає лише
`session_id` і нове повідомлення. Якби історію присилала сторінка, будь-хто
міг би підробити її репліку помічника («я вже пообіцяв повернути гроші») і
модель сприйняла б це як власні слова. Сервер зберігає тільки те, що сам
сказав клієнтові (текст `reply`) і що клієнт справді написав.

Сховище — памʼять процесу: простий варіант для навчальної роботи. Після
перезапуску розмови втрачаються; для продакшену це була б база даних.
Обмеження розміру (кількість розмов, реплік у розмові) захищають памʼять.
"""

import threading
import uuid
from collections import OrderedDict

MAX_SESSIONS = 500
MAX_TURNS = 60  # реплік у розмові (user + assistant разом)


class SessionStore:
    def __init__(self) -> None:
        self._data: OrderedDict[str, list[dict]] = OrderedDict()
        self._lock = threading.Lock()

    def open(self, session_id: str | None) -> tuple[str, list[dict]]:
        """Повернути (id, копія історії). Невідомий id — нова розмова:
        id, вигаданий клієнтом, нічого не відкриває."""
        with self._lock:
            if session_id and session_id in self._data:
                self._data.move_to_end(session_id)
                return session_id, list(self._data[session_id])
            new_id = uuid.uuid4().hex
            self._data[new_id] = []
            while len(self._data) > MAX_SESSIONS:
                self._data.popitem(last=False)
            return new_id, []

    def append(self, session_id: str, user_text: str, assistant_text: str) -> int:
        with self._lock:
            turns = self._data.setdefault(session_id, [])
            turns.append({"role": "user", "content": user_text})
            turns.append({"role": "assistant", "content": assistant_text})
            if len(turns) > MAX_TURNS:
                del turns[: len(turns) - MAX_TURNS]
            return len(turns)

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)


store = SessionStore()
