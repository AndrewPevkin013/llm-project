"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph()

    def add_entity(entity: Entity, chunk_id: str) -> None:
        node_id = entity.node_id
        if node_id not in graph:
            graph.add_node(node_id, type=entity.type, name=entity.name, sources=set())
        graph.nodes[node_id]["sources"].add(chunk_id)

    for result in results:
        for entity in result.entities:
            add_entity(entity, result.chunk_id)

        for relation in result.relations:
            if not relation.matches_schema():
                continue

            add_entity(relation.subject, result.chunk_id)
            add_entity(relation.object, result.chunk_id)
            subject, obj = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(subject, obj):
                graph.add_edge(subject, obj, type=relation.type, sources=set())
            graph.edges[subject, obj]["sources"].add(result.chunk_id)

    for attrs in graph.nodes.values():
        attrs["sources"] = sorted(attrs["sources"])
    for attrs in graph.edges.values():
        attrs["sources"] = sorted(attrs["sources"])
        attrs["weight"] = len(attrs["sources"])

    conflicts = 0
    for subject, obj, forward in list(graph.edges(data=True)):
        if subject >= obj or forward["type"] != "REPLACED_BY":
            continue
        backward = graph.get_edge_data(obj, subject)
        if backward is None or backward["type"] != "REPLACED_BY":
            continue

        conflicts += 1
        if forward["weight"] <= backward["weight"]:
            graph.remove_edge(subject, obj)
        if backward["weight"] <= forward["weight"]:
            graph.remove_edge(obj, subject)

    graph.graph["conflicts"] = conflicts
    return graph