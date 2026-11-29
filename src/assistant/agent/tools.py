"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
PART_ID_PATTERN = r"^P-[0-9]{4}[A-Z]?$"

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Найти в документах сведения о модели, коде ошибки, детали или её замене.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос пользователя"}},
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Ответить на обзорный вопрос по сводкам сообществ графа.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос пользователя"}},
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Проверить остаток детали на складе.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": PART_ID_PATTERN,
                        "description": "Номер детали, например P-1042B",
                    },
                    "warehouse": {"type": "string", "enum": WAREHOUSES},
                },
                "required": ["part_id", "warehouse"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Узнать цену детали в рублях.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": PART_ID_PATTERN,
                        "description": "Номер детали, например P-1042B",
                    },
                },
                "required": ["part_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать сервисный заказ на указанное пользователем количество деталей.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string",
                        "pattern": PART_ID_PATTERN,
                        "description": "Номер детали, например P-1042B",
                    },
                    "warehouse": {"type": "string", "enum": WAREHOUSES},
                    "qty": {"type": "integer", "minimum": 1},
                    "model": {"type": "string", "description": "Модель оборудования, например AR-210"},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
                "additionalProperties": False,
            },
        },
    },
]


def _erp_request(request: Callable[..., dict], part_id: str, **arguments) -> dict:
    if not isinstance(part_id, str) or not re.fullmatch(PART_ID_PATTERN, part_id):
        return {"error": "Укажите номер детали в формате P-1042 или P-1042B."}
    try:
        return request(part_id=part_id, **arguments)
    except ErpNotFound as exc:
        return {"error": f"Данных в ERP нет: {exc}"}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}"}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос для поиска."}
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос для обзора."}
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад."}
        return _erp_request(erp.get_stock, part_id, warehouse=warehouse)

    def get_price(part_id: str) -> dict:
        return _erp_request(erp.get_price, part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад."}
        if type(qty) is not int or qty < 1:
            return {"error": "Количество должно быть целым числом больше нуля."}
        if not isinstance(model, str) or not model.strip():
            return {"error": "Укажите модель оборудования."}
        return _erp_request(erp.create_order, part_id, warehouse=warehouse, qty=qty, model=model)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
