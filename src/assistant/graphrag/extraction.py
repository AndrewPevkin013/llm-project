"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

EXTRACTION_PROMPT = """Извлеки из текста сущности и связи для графа знаний сервисной службы.
Верни только JSON с массивами entities и relations по заданной JSON-схеме.
Типы сущностей: ProductLine, Model, Component, Part, ErrorCode, Procedure, Supplier.
Направления связей (слева subject, справа object):
BELONGS_TO: Model -> ProductLine
HAS_PART: Model -> Part (только номер детали P-XXXX, НЕ название компонента)
IS_A: Part -> Component
INDICATES: ErrorCode -> Component
FIXED_BY: ErrorCode -> Procedure
REPLACED_BY: Part -> Part (старая деталь -> новая)
SUPPLIED_BY: Part -> Supplier
FAILED: Model -> Component (только зафиксированный отказ)

ВАЖНО:
- Part — конкретная деталь с номером P-XXXX или P-XXXXB.
- Component — название функционального узла, например «пусковое реле».
- Если написано «В AR-210 установлено пусковое реле — деталь P-1042»,
  извлеки две связи:
  Model:AR-210 --HAS_PART--> Part:P-1042
  Part:P-1042 --IS_A--> Component:пусковое реле
- Если указан поставщик детали P-1042, извлеки:
  Part:P-1042 --SUPPLIED_BY--> Supplier:название
- Никогда не используй Component как объект HAS_PART.
- Никогда не используй Component как субъект SUPPLIED_BY.
- Извлекай все номера деталей и все явно подтвержденные отношения.
- Если перед списком деталей указана модель оборудования, каждая деталь
  из этого списка принадлежит указанной модели.
- Для КАЖДОЙ строки списка обязательно извлекай HAS_PART: Model -> Part.
- Например, текст:
  «В AR-210 установлены следующие узлы:
   - компрессор — деталь P-1010
   - пусковое реле — деталь P-1042»
  должен дать отношения:
  AR-210 (Model) --HAS_PART--> P-1010 (Part)
  AR-210 (Model) --HAS_PART--> P-1042 (Part)
- Не пропускай HAS_PART, если одновременно извлекаешь IS_A и SUPPLIED_BY.
- Создавай HAS_PART только при явно указанной принадлежности детали модели.
Не придумывай коды, названия и связи. Названия узлов и поставщиков используй из словаря.
Пример: «Регламент SP-104 применяется при ошибке E-17».
Ответ:
{
  "entities": [{"type":"ErrorCode","name":"E-17"}, {"type":"Procedure","name":"SP-104"}],
  "relations": [{"subject_type":"ErrorCode", "subject":"E-17", "type":"FIXED_BY",
                 "object_type":"Procedure", "object":"SP-104"}]
}"""

def _parse_response(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("entities"), list) or not isinstance(data.get("relations"), list):
        return None
    for item in data["entities"]:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("type", "name")):
            return None
        if item["type"] not in ENTITY_TYPES:
            return None
    for item in data["relations"]:
        keys = ("subject_type", "subject", "type", "object_type", "object")
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in keys):
            return None
        if item["type"] not in RELATION_SIGNATURES:
            return None
        if item["subject_type"] not in ENTITY_TYPES or item["object_type"] not in ENTITY_TYPES:
            return None
    return data


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocab = vocabulary()
    names = set(find_names(chunk.text, vocab))
    codes = set(find_codes(chunk.text))
    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {"role": "user", "content": f"Словарь: {json.dumps(vocab, ensure_ascii=False)}\n\nТекст:\n{chunk.text}"}]
    data = None
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=3072)
        data = _parse_response(response.content)
        if data is not None:
            break
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    if data is None:
        return result

    entities = {}
    def valid_entity(kind: str, name: str) -> Entity | None:
        if kind not in ENTITY_TYPES:
            return None
        canonical = canonical_name(kind, name, vocab)
        if canonical is None:
            return None
        if kind in ("Model", "Part", "ErrorCode", "Procedure"):
            if canonical not in codes:
                return None
        elif (kind, canonical) not in names:
            return None
        return Entity(kind, canonical)

    for item in data["entities"]:
        entity = valid_entity(item["type"], item["name"])
        if entity is None:
            result.dropped += 1
        else:
            entities[entity.node_id] = entity

    relations = {}
    for item in data["relations"]:
        subject = valid_entity(item["subject_type"], item["subject"])
        obj = valid_entity(item["object_type"], item["object"])
        if subject is None or obj is None or item["type"] not in RELATION_SIGNATURES:
            result.dropped += 1
            continue
        relation = Relation(subject, item["type"], obj)
        if not relation.matches_schema():
            expected_subject, expected_object = RELATION_SIGNATURES[item["type"]]
            if subject.type == expected_object and obj.type == expected_subject:
                relation = Relation(obj, item["type"], subject)
            if not relation.matches_schema():
                result.dropped += 1
                continue
        entities[subject.node_id] = subject
        entities[obj.node_id] = obj
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation

    result.entities = list(entities.values())
    result.relations = list(relations.values())
    return result