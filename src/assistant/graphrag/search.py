"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    codes = set(find_codes(question))
    names = set(find_names(question, kb.vocabulary))

    for code in codes:
        if not any(node.split(":", 1)[-1] == code for node in graph):
            return Answer("Недостаточно данных для ответа.", refused=True)

    anchors = []
    for node in graph:
        kind, name = node.split(":", 1)
        if name in codes or (kind, name) in names:
            anchors.append(node)

    if not anchors:
        return Answer("Не удалось найти сущности в вопросе.", refused=True)

    undirected = graph.to_undirected()
    edges = set()
    nodes = set(anchors)

    def add_path(path):
        nodes.update(path)
        for a, b in zip(path, path[1:], strict=False):
            if graph.has_edge(a, b):
                edges.add((a, b))
            if graph.has_edge(b, a):
                edges.add((b, a))

    if len(anchors) == 1:
        distances = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        for node, distance in distances.items():
            if distance < 2:
                for neighbor in undirected.neighbors(node):
                    add_path([node, neighbor])
    else:
        for a, b in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, a, b, cutoff=3):
                add_path(path)

    queue = [node for node in nodes if node.startswith("Part:")]
    visited = set(queue)
    while queue:
        node = queue.pop(0)
        for next_node in graph.successors(node):
            if graph[node][next_node].get("type") != "REPLACED_BY":
                continue
            edges.add((node, next_node))
            if next_node not in visited:
                visited.add(next_node)
                queue.append(next_node)

    if not edges:
        return Answer("Недостаточно данных для ответа.", refused=True)

    facts = []
    sources = set()
    for a, b in sorted(edges):
        data = graph[a][b]
        facts.append(f"{a} --{data.get('type', '')}--> {b}")
        for source in data.get("sources", []):
            sources.add(source.split("#")[0])

    numbered = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    response = llm.chat([
        {"role": "system", "content": "Ответь на вопрос только по фактам графа. Не придумывай информацию."},
        {"role": "user", "content": f"Вопрос: {question}\nФакты:\n{numbered}"},
    ])
    return Answer(response.content, sorted(sources), facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    partial = []
    sources = set()

    for community in kb.communities:
        if not community.summary.strip():
            continue

        response = llm.chat([
            {"role": "system", "content": "Ответь по сводке. Верни JSON: answer (текст), score (от 0 до 10)."},
            {"role": "user", "content": f"Вопрос: {question}\nСводка:\n{community.summary}"},
        ], json_schema=MAP_SCHEMA)

        try:
            data = json.loads(response.content)
            answer = data["answer"]
            score = data["score"]
            if not isinstance(answer, str) or type(score) is not int or not 0 < score <= 10:
                continue
            if not answer.strip():
                continue
        except (ValueError, TypeError, KeyError):
            continue

        partial.append(answer)
        for node in community.nodes:
            for source in kb.graph.nodes[node].get("sources", []):
                sources.add(source.split("#")[0])

    if not partial:
        return Answer("Недостаточно данных для ответа.", refused=True)

    response = llm.chat([
        {"role": "system", "content": "Объедини ответы, используя только приведенные сведения."},
        {"role": "user", "content": f"Вопрос: {question}\nЧастичные ответы:\n" + "\n".join(partial)},
    ])
    return Answer(response.content, sorted(sources), partial)