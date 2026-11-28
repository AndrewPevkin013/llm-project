"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, attrs in sorted(graph.edges(data=True)):
        previous = undirected.get_edge_data(source, target, default={})
        undirected.add_edge(source, target, weight=previous.get("weight", 0) + attrs.get("weight", 1))

    if undirected.number_of_edges() == 0:
        return [Community(index, [node]) for index, node in enumerate(undirected.nodes)]

    groups = nx.community.louvain_communities(undirected, weight="weight", seed=42)
    return [Community(index, nodes) for index, nodes in enumerate(sorted(sorted(group) for group in groups))]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    subgraph = graph.subgraph(community.nodes)
    facts = []
    relation_weights: Counter[str] = Counter()
    failures_by_component: Counter[str] = Counter()
    failures_by_model: Counter[str] = Counter()

    for source, target, attrs in sorted(subgraph.edges(data=True)):
        relation_type = attrs["type"]
        weight = attrs.get("weight", 1)
        facts.append(f"{source} -{relation_type}-> {target} (вес {weight})")
        relation_weights[relation_type] += weight
        if relation_type == "FAILED":
            failures_by_component[target] += weight
            failures_by_model[source] += weight

    sections = [
        "Сущности:\n" + "\n".join(sorted(subgraph.nodes)),
        "Связи и их веса:\n" + "\n".join(facts),
    ]
    for title, counts in (
        ("Суммы весов по типам связей", relation_weights),
        ("Отказы по узлам", failures_by_component),
        ("Отказы по моделям", failures_by_model),
    ):
        if counts:
            sections.append(title + ":\n" + "\n".join(f"{name}: {total}" for name, total in counts.most_common()))

    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Напиши сводку сообщества на русском языке объёмом до 150 слов. "
                    "Опиши сущности, важные связи и самые частые отказы, если они есть. "
                    "Сохраняй коды моделей и деталей. Используй только данные и готовые числа из запроса."
                ),
            },
            {"role": "user", "content": "\n\n".join(sections)},
        ]
    )
    return " ".join(response.content.split()[:150])