"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages = [{
        "role": "system",
        "content": (
            "Ты ассистент сервисной службы. Используй инструменты для получения фактов. "
            "Не придумывай номера деталей, цены, остатки и поставщиков.\n"
            "Правила работы:\n"
            "1. Если вопрос содержит модель, ошибку, название узла или запрос на регламент, "
            "сначала вызови search_knowledge. Поиск выполняй даже тогда, когда модель "
            "оборудования не указана. Для вопросов о регламентах ищи процедуру ремонта, "
            "а не обязательно номер детали. Не отказывай в ответе до попытки поиска.\n"
            "2. Если среди найденных фактов есть REPLACED_BY, используй актуальную "
            "деталь-замену для заказа, проверки цены и склада. Не выбирай старую "
            "деталь, если известна ее замена.\n"
            "3. Если пользователь спрашивает цену, обязательно вызови get_price "
            "для установленного номера детали.\n"
            "4. Если пользователь спрашивает наличие или остаток, обязательно вызови "
            "check_stock для нужной детали и указанного склада.\n"
            "5. Если пользователь просит оформить заказ, сначала подтверди номер "
            "детали через search_knowledge, если он не указан явно. Затем используй "
            "create_service_order с количеством и складом из запроса.\n"
            "6. Не подставляй произвольные количество и склад. Если обязательных "
            "данных нет, запроси уточнение.\n"
            "7. discontinued=true означает снятие с производства, а не нулевой "
            "складской остаток. Используй точное значение qty из check_stock.\n"
            "8. Не сообщай цену без get_price. Не сообщай остаток без check_stock.\n"
            "9. Если инструмент вернул ошибку неподтвержденной детали, сначала "
            "выполни поиск, а не повторяй тот же вызов.\n"
            "10. Отвечай только на основании найденных фактов и результатов "
            "инструментов. Если необходимых данных нет, сообщи об этом."
        ),
    },
    {"role": "user", "content": question}]

    steps = []
    sources = set()
    results = []
    executed = {}
    calls = 0
    refused = False
    pending = None

    def valid_answer(answer: str) -> bool:
        evidence = question + " " + json.dumps(results, ensure_ascii=False)
        codes = re.findall(r"\b(?:P-\d+[A-Z]?|AR-\d+|E-\d+|SO-\d+)\b", answer, re.I)
        known_codes = {
            code.upper()
            for code in re.findall(r"\b(?:P-\d+[A-Z]?|AR-\d+|E-\d+|SO-\d+)\b", evidence, re.I)
        }
        if any(code.upper() not in known_codes for code in codes):
            return False
        prices = re.findall(r"\b(\d[\d\s]*)\s*(?:руб\.?|₽)", answer, re.I)
        known_prices = [str(result["price_rub"]) for result in results if "price_rub" in result]
        if any(re.sub(r"\s", "", price) not in known_prices for price in prices):
            return False
        stocks = re.findall(r"\b(\d+)\s*(?:шт\.?|штук|штуки)\b", answer, re.I)
        known_stocks = [str(result["qty"]) for result in results if "qty" in result]
        if any(stock not in known_stocks and stock not in question for stock in stocks):
            return False
        return True

    while True:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(response.as_message())

        if not response.tool_calls:
            answer = response.content
            if not valid_answer(answer):
                messages.append({
                    "role": "user",
                    "content": "В ответе есть неподтвержденные коды, цены или остатки. Исправь ответ по фактам."})
                corrected = llm.chat(messages, tools=TOOL_SCHEMAS)
                answer = corrected.content
                if not valid_answer(answer):
                    return AgentResult("Недостаточно подтвержденных данных для ответа.", steps, sorted(sources), True)
            return AgentResult(answer, steps, sorted(sources), refused, pending is not None, pending)

        for call in response.tool_calls:
            if calls >= max_steps:
                messages.append({"role": "user", "content": "Лимит вызовов достигнут. Ответь по имеющимся данным."})
                final = llm.chat(messages)
                if final.tool_calls or not final.content.strip() or not valid_answer(final.content):
                    return AgentResult("Недостаточно данных для полного ответа.", steps, sorted(sources), True)
                return AgentResult(final.content, steps, sorted(sources), refused)

            calls += 1
            name = call.name
            args = call.arguments
            step = ToolStep(name, args)
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))

            if name not in tools:
                step.error = "Неизвестный инструмент."
            elif "_raw" in args:
                step.error = "Некорректные аргументы."
            elif key in executed:
                step.result = executed[key]
            else:
                part = args.get("part_id")
                evidence = question + " " + json.dumps(results, ensure_ascii=False)
                if part and not re.search(rf"(?<![\w-]){re.escape(part)}(?!\w)", evidence, re.I):
                    step.error = "Номер детали не подтвержден."
                elif name == "create_service_order" and (type(args.get("qty")) is not int
                    or args["qty"] <= 0 or not re.search(rf"(?<!\d){args['qty']}(?!\d)", question)):

                    step.error = "Количество не указано пользователем."
                elif name == "create_service_order" and not confirm:
                    pending = {"tool": name, "args": args}
                    step.result = {"status": "confirmation_required"}
                    step.error = "Требуется подтверждение пользователя."
                else:
                    for attempt in range(3):
                        try:
                            step.result = tools[name](**args)
                            break
                        except ErpUnavailable as exc:
                            if attempt == 2:
                                step.error = str(exc)
                        except (TypeError, ValueError) as exc:
                            step.error = str(exc)
                            break
                    if step.result is not None:
                        executed[key] = step.result

            if step.result is not None:
                results.append(step.result)
                sources.update(step.result.get("sources", []))
                if step.result.get("refused"):
                    refused = True
                if "error" in step.result:
                    step.error = str(step.result["error"])

            steps.append(step)
            observation = step.result if step.error is None else {"error": step.error}
            messages.append(tool_message(call, observation))
            if pending is not None:
                order = pending["args"]
                answer = (
                    f"Подготовлен сервисный заказ для модели {order['model']}: "
                    f"деталь {order['part_id']}, количество — {order['qty']}, "
                    f"склад {order['warehouse']}. "
                    "Для создания заказа необходимо подтверждение пользователя.")
                return AgentResult(answer, steps, sorted(sources), refused, True, pending)