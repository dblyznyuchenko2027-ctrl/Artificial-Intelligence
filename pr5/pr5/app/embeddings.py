"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку модель узяти й чому саме її: мови, розмірність, довжина входу,
  розмір, швидкість на CPU;
* чи потрібні моделі префікси для запиту й для тексту (у деяких моделей
  запит і документ кодуються по-різному — дивіться картку моделі);
* чи нормалізувати вектори і де — тут чи в індексі;
* як кодувати кілька сотень фрагментів: по одному чи пакетами.

Назва моделі читається з `.env`; значення за замовчуванням — відправна
точка, а не рекомендація.
"""

import os
import threading

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі ембедінгів. Для локальної моделі — ідентифікатор на
# Hugging Face Hub; для моделі через API — назва в провайдера.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


def _prefixes() -> tuple[str, str]:
    """Префікси (запит, фрагмент).

    Родина E5 навчена з префіксами «query: » і «passage: » (картка моделі);
    без них видача гіршає, але помилки немає. Для інших моделей префіксів
    немає. Перевизначення — змінні EMBEDDING_QUERY_PREFIX і
    EMBEDDING_PASSAGE_PREFIX (порожнє значення = без префікса): так
    префікси вимикають для експерименту в compare/.
    """
    default_q, default_p = ("query: ", "passage: ") if "e5" in MODEL_NAME.lower() else ("", "")
    return (os.getenv("EMBEDDING_QUERY_PREFIX", default_q),
            os.getenv("EMBEDDING_PASSAGE_PREFIX", default_p))


QUERY_PREFIX, PASSAGE_PREFIX = _prefixes()

_model = None
_lock = threading.Lock()


def settings() -> dict:
    """Усе, що впливає на вектори, крім самих текстів: кладеться в індекс,
    щоб розбіжність з поточними налаштуваннями було видно."""
    return {"model": MODEL_NAME, "query_prefix": QUERY_PREFIX,
            "passage_prefix": PASSAGE_PREFIX}


def get_model():
    """Повернути модель; створюється один раз на процес (під замком, бо
    застосунок обслуговує запити в кількох потоках)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(MODEL_NAME)
    return _model


def _encode(texts: list[str]) -> np.ndarray:
    model = get_model()
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
    # normalize_embeddings=True: усі вектори одиничної довжини, тож
    # косинус = скалярний добуток. Нормалізуємо тут, а індекс це лише перевіряє.
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Вектори фрагментів, форма (N × d). Пакетами — на CPU це в рази
    швидше, ніж по одному."""
    return _encode([PASSAGE_PREFIX + t for t in texts])


def embed_query(text: str) -> np.ndarray:
    """Вектор запиту, форма (d,). Той самий простір, що й у фрагментів,
    але зі своїм префіксом."""
    text = text.strip()
    if not text:
        raise ValueError("порожній запит")
    return _encode([QUERY_PREFIX + text])[0]


def count_over_limit(texts: list[str]) -> tuple[int, int]:
    """Скільки текстів (з префіксом) довші за вхід моделі — їх вона мовчки
    обріже. Повертає (кількість, максимум токенів). Для діагностики в ingest."""
    model = get_model()
    limit = model.max_seq_length
    lengths = [len(ids) for ids in
               model.tokenizer([PASSAGE_PREFIX + t for t in texts],
                               add_special_tokens=True)["input_ids"]]
    return sum(n > limit for n in lengths), max(lengths, default=0)
