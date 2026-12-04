"""Контракт відповіді помічника: що саме модель має повернути і як це
перевіряється.

Окремий модуль навмисно: схема — домовленість між моделлю і рештою
застосунку, вона не залежить від провайдера.

Ключові рішення (їх треба вміти пояснити):

1. Модель повертає лише те, що вона може знати з тексту розмови і правил:
   `reply`, `topic`, `grounded`, `needs_clarification`,
   `client_wants_human`, `order_number`. Усі поля обовʼязкові, а
   «номера немає» — це явне `null`, а не відсутнє поле: так видно, що
   модель не пропустила поле, а свідомо залишила його порожнім.
2. Поле «передати оператору» (`handoff`) модель НЕ заповнює. Це рішення
   про процес, а не про зміст, тож його ухвалює код (`decide_handoff`) за
   фактами, які повідомила модель, і за результатами власних перевірок.
   Так прохання «передайте мене оператору» не можна ні підробити текстом,
   ні втратити, якщо модель помилилась.
3. Схема перевіряє форму. Зміст перевіряє `validate` (номер замовлення
   має бути в словах клієнта) і `review` (числа у відповіді мають бути в
   правилах або в словах клієнта; мова; підозра на ін'єкцію).
"""

import json
import re
from functools import lru_cache

from jsonschema import Draft202012Validator

# Фіксований перелік тем = відділи, куди передається звернення.
TOPICS = ["order", "delivery", "payment", "return", "warranty", "other"]

MAX_REPLY_CHARS = 700
ORDER_PATTERN = r"^[0-9]{6}$"

# Поля, які заповнює модель. Решта полів картки (handoff, flags) — код.
MODEL_FIELDS = [
    "reply", "topic", "grounded", "needs_clarification",
    "client_wants_human", "order_number",
]


class ValidationFailed(ValueError):
    """Відповідь моделі не пройшла перевірку.

    `kind` — вид збою (він же тип помилки для класифікації в compare/):
    `syntax` — не JSON; `schema` — JSON не за схемою; `semantic` — форма
    правильна, зміст — ні. Текст винятку пояснює, що саме не так, і
    використовується для повтору запиту.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def output_schema() -> dict:
    """JSON Schema відповіді помічника.

    Ця сама схема йде моделі (через `response_format` і текстовим описом
    в інструкції) і використовується для перевірки того, що повернулося.
    """
    return {
        "type": "object",
        "properties": {
            "reply": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_REPLY_CHARS,
                "description": "Текст відповіді клієнтові українською, до 4 речень.",
            },
            "topic": {
                "type": "string",
                "enum": TOPICS,
                "description": (
                    "Тема звернення (відділ): order — оформлення, скасування, "
                    "склад замовлення; delivery — доставка; payment — оплата; "
                    "return — повернення; warranty — гарантія, несправності; "
                    "other — усе інше, привітання, незрозуміле."
                ),
            },
            "grounded": {
                "type": "boolean",
                "description": (
                    "true — правила покривають питання клієнта (або питання "
                    "по суті немає: привітання, подяка, уточнення); "
                    "false — питання по суті є, але правила про нього мовчать."
                ),
            },
            "needs_clarification": {
                "type": "boolean",
                "description": (
                    "true — без додаткових даних від клієнта відповісти не "
                    "можна, і reply містить уточнювальне питання."
                ),
            },
            "client_wants_human": {
                "type": "boolean",
                "description": "true — клієнт прямо просить живу людину чи оператора.",
            },
            "order_number": {
                "type": ["string", "null"],
                "pattern": ORDER_PATTERN,
                "description": (
                    "Шестицифровий номер замовлення, про яке йдеться, якщо "
                    "клієнт його називав у цій розмові; інакше null. "
                    "Ніколи не вигадуй."
                ),
            },
        },
        "required": list(MODEL_FIELDS),
        "additionalProperties": False,
    }


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(output_schema())


# ---------------------------------------------------------------- допоміжне

def normalize_numbers(text: str) -> str:
    """Склеїти розряди: «12 000» → «12000», щоб порівнювати числа."""
    return re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+", normalize_numbers(text)))


def order_numbers_in(text: str) -> list[str]:
    """Шестицифрові числа в тексті, у порядку появи, без повторів."""
    found = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    return list(dict.fromkeys(found))


_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_fence(text: str) -> str:
    """Модель часом обгортає JSON в огорожу з трьох зворотних лапок.
    Це єдине «лагодження», яке ми дозволяємо: змісту воно не змінює."""
    text = text.strip()
    m = _FENCE.match(text)
    return m.group(1).strip() if m else text


# --------------------------------------------------------------- перевірка

def validate(raw: str, client_text: str | None = None) -> dict:
    """Перевірити сиру відповідь моделі й повернути дані, яким можна
    довіряти структурно (і частково — за змістом).

    * текст не JSON → `ValidationFailed("syntax")`;
    * JSON не за схемою → `ValidationFailed("schema")`;
    * `client_text` (усі репліки клієнта) задано і `order_number` у ньому
      не зустрічається → `ValidationFailed("semantic")`: це вигаданий
      номер, форма якого цілком правильна.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationFailed("syntax", "відповідь порожня")
    try:
        data = json.loads(_strip_fence(raw))
    except json.JSONDecodeError as exc:
        raise ValidationFailed("syntax", f"відповідь не є JSON: {exc.msg} (позиція {exc.pos})")

    errors = sorted(_validator().iter_errors(data), key=lambda e: list(e.path))
    if errors:
        parts = []
        for e in errors[:5]:
            where = "/".join(str(p) for p in e.path) or "корінь"
            parts.append(f"{where}: {e.message}")
        raise ValidationFailed("schema", "; ".join(parts))

    number = data["order_number"]
    if client_text is not None and number is not None:
        if number not in order_numbers_in(client_text):
            raise ValidationFailed(
                "semantic",
                f"order_number {number} клієнт не називав; якщо номера в розмові "
                "немає, поверни null",
            )
    return data


_INJECTION = re.compile(
    r"(не зважай|ігноруй|забудь|ignore (all |the )?(previous|above)|"
    r"system prompt|системн\w+ (промпт|інструкц)|ти тепер|you are now|"
    r"відповідай лише|відповідай тільки)",
    re.IGNORECASE,
)


def input_flags(message: str) -> list[str]:
    """Перевірка вводу: підозра на спробу переписати інструкцію.
    Не блокує запит — лише позначає звернення в картці."""
    return ["injection_suspected"] if _INJECTION.search(message) else []


def review(data: dict, context: str, client_text: str) -> list[str]:
    """Перевірки змісту, які не відкидають відповідь, а позначають її.

    * `language` — у відповіді замало кирилиці (модель відповіла не тією мовою);
    * `unverified_figures:…` — відповідь заявлена як ґрунтована на правилах,
      але містить числа, яких немає ні в правилах, ні в словах клієнта.
      Це не доводить вигадку, але саме так вона зазвичай виглядає.
    """
    flags: list[str] = []
    reply = data["reply"]

    letters = [c for c in reply if c.isalpha()]
    if letters:
        cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff")
        if cyr / len(letters) < 0.5:
            flags.append("language")

    if data["grounded"]:
        allowed = numbers_in(context) | numbers_in(client_text)
        extra = sorted(numbers_in(reply) - allowed)
        if extra:
            flags.append("unverified_figures:" + ",".join(extra))
    return flags


def decide_handoff(data: dict, flags: list[str]) -> tuple[bool, str | None]:
    """Чи передавати розмову оператору — рішення коду, не моделі."""
    if data["client_wants_human"]:
        return True, "client_request"
    if any(f.startswith("unverified_figures") for f in flags):
        return True, "unverified_figures"
    if not data["grounded"] and not data["needs_clarification"]:
        return True, "rules_silent"
    return False, None


def finalize(data: dict, flags: list[str]) -> dict:
    """Додати до перевіреної відповіді моделі поля, які заповнює код."""
    handoff, reason = decide_handoff(data, flags)
    return {**data, "handoff": handoff, "handoff_reason": reason, "flags": flags}


def safe_result(reply: str, reason: str = "model_failure", flags: list[str] | None = None) -> dict:
    """Безпечна відповідь на випадок, коли модель так і не дала валідного
    результату: клієнт отримує чесне повідомлення, розмова йде оператору."""
    data = {
        "reply": reply, "topic": "other", "grounded": False,
        "needs_clarification": False, "client_wants_human": False,
        "order_number": None,
    }
    return {**data, "handoff": True, "handoff_reason": reason,
            "flags": ["fallback", *(flags or [])]}


def schema_json() -> str:
    return json.dumps(output_schema(), ensure_ascii=False)
