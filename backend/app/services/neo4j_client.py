"""
Neo4j客户端封装
管理Neo4j数据库连接和基础操作
"""

import uuid as uuid_mod
from typing import Dict, Any, List, Optional
from datetime import datetime

from neo4j import GraphDatabase

from ..config import Config
from ..utils.logger import get_logger

logger = get_logger('mirofish.neo4j_client')


class Neo4jClient:
    """Neo4j数据库客户端"""

    _instance = None
    _driver = None

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None
    ):
        self.uri = uri or Config.NEO4J_URI
        self.user = user or Config.NEO4J_USER
        self.password = password or Config.NEO4J_PASSWORD

        if not self.uri:
            raise ValueError("NEO4J_URI 未配置")

        self._driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password)
        )
        logger.info(f"Neo4j客户端初始化完成: uri={self.uri}")

    def close(self):
        """关闭连接"""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j连接已关闭")

    def verify_connectivity(self):
        """验证连接"""
        self._driver.verify_connectivity()

    def ensure_schema(self):
        """创建索引和约束"""
        queries = [
            "CREATE INDEX idx_entity_graph_id IF NOT EXISTS FOR (n:Entity) ON (n.graph_id)",
            "CREATE INDEX idx_entity_uuid IF NOT EXISTS FOR (n:Entity) ON (n.uuid)",
            "CREATE INDEX idx_entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
            "CREATE INDEX idx_meta_graph_id IF NOT EXISTS FOR (n:GraphMeta) ON (n.graph_id)",
        ]

        with self._driver.session() as session:
            for query in queries:
                try:
                    session.run(query)
                except Exception as e:
                    logger.warning(f"创建索引失败（可能已存在）: {e}")

        logger.info("Neo4j schema 初始化完成")

    def run_query(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """执行Cypher查询并返回结果"""
        with self._driver.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]

    def run_write(self, cypher: str, params: Optional[Dict[str, Any]] = None):
        """执行写入操作"""
        with self._driver.session() as session:
            session.run(cypher, params or {})

    # ==================== Graph Management ====================

    def create_graph(self, graph_id: str, name: str, description: str = ""):
        """创建图谱元数据节点"""
        self.run_write(
            """
            MERGE (m:GraphMeta {graph_id: $graph_id})
            SET m.name = $name, m.description = $description, m.created_at = datetime()
            """,
            {"graph_id": graph_id, "name": name, "description": description}
        )
        logger.info(f"图谱元数据已创建: {graph_id}")

    def save_ontology(self, graph_id: str, ontology_json: str):
        """保存本体定义到图谱元数据"""
        self.run_write(
            """
            MATCH (m:GraphMeta {graph_id: $graph_id})
            SET m.ontology_json = $ontology_json
            """,
            {"graph_id": graph_id, "ontology_json": ontology_json}
        )

    def get_ontology(self, graph_id: str) -> Optional[str]:
        """获取图谱的本体定义JSON"""
        result = self.run_query(
            "MATCH (m:GraphMeta {graph_id: $graph_id}) RETURN m.ontology_json AS ontology_json",
            {"graph_id": graph_id}
        )
        if result:
            return result[0].get("ontology_json")
        return None

    def delete_graph(self, graph_id: str):
        """删除图谱的所有节点和边"""
        self.run_write(
            "MATCH (n {graph_id: $graph_id}) DETACH DELETE n",
            {"graph_id": graph_id}
        )
        logger.info(f"图谱已删除: {graph_id}")

    # ==================== Node Operations ====================

    def create_or_merge_node(
        self,
        graph_id: str,
        name: str,
        entity_type: str,
        summary: str = "",
        attributes: Optional[Dict[str, Any]] = None
    ) -> str:
        """创建或合并节点（按name+graph_id去重）"""
        node_uuid = uuid_mod.uuid4().hex[:16]

        import json
        attrs_json = json.dumps(attributes or {}, ensure_ascii=False)
        labels_json = json.dumps(["Entity", entity_type], ensure_ascii=False)

        result = self.run_query(
            """
            MERGE (n:Entity {name: $name, graph_id: $graph_id})
            ON CREATE SET
                n.uuid = $uuid,
                n.labels_json = $labels_json,
                n.summary = $summary,
                n.attributes_json = $attrs_json,
                n.created_at = datetime()
            ON MATCH SET
                n.summary = CASE WHEN $summary <> '' THEN $summary ELSE n.summary END,
                n.attributes_json = CASE WHEN $attrs_json <> '{}' THEN $attrs_json ELSE n.attributes_json END,
                n.labels_json = $labels_json
            RETURN n.uuid AS uuid
            """,
            {
                "graph_id": graph_id,
                "name": name,
                "uuid": node_uuid,
                "labels_json": labels_json,
                "summary": summary,
                "attrs_json": attrs_json,
            }
        )

        return result[0]["uuid"] if result else node_uuid

    def get_all_nodes(self, graph_id: str) -> List[Dict[str, Any]]:
        """获取图谱的所有节点"""
        import json
        results = self.run_query(
            """
            MATCH (n:Entity {graph_id: $graph_id})
            RETURN n.uuid AS uuid, n.name AS name, n.labels_json AS labels_json,
                   n.summary AS summary, n.attributes_json AS attributes_json,
                   n.created_at AS created_at
            """,
            {"graph_id": graph_id}
        )

        nodes = []
        for r in results:
            labels = json.loads(r.get("labels_json") or '["Entity"]')
            attributes = json.loads(r.get("attributes_json") or '{}')
            nodes.append({
                "uuid": r["uuid"] or "",
                "name": r["name"] or "",
                "labels": labels,
                "summary": r.get("summary") or "",
                "attributes": attributes,
                "created_at": str(r.get("created_at")) if r.get("created_at") else None,
            })

        return nodes

    def get_node_by_uuid(self, node_uuid: str) -> Optional[Dict[str, Any]]:
        """获取单个节点"""
        import json
        results = self.run_query(
            """
            MATCH (n:Entity {uuid: $uuid})
            RETURN n.uuid AS uuid, n.name AS name, n.labels_json AS labels_json,
                   n.summary AS summary, n.attributes_json AS attributes_json,
                   n.created_at AS created_at
            """,
            {"uuid": node_uuid}
        )

        if not results:
            return None

        r = results[0]
        labels = json.loads(r.get("labels_json") or '["Entity"]')
        attributes = json.loads(r.get("attributes_json") or '{}')
        return {
            "uuid": r["uuid"] or "",
            "name": r["name"] or "",
            "labels": labels,
            "summary": r.get("summary") or "",
            "attributes": attributes,
            "created_at": str(r.get("created_at")) if r.get("created_at") else None,
        }

    def get_node_by_name(self, graph_id: str, name: str) -> Optional[Dict[str, Any]]:
        """按名称获取节点"""
        import json
        results = self.run_query(
            """
            MATCH (n:Entity {graph_id: $graph_id, name: $name})
            RETURN n.uuid AS uuid, n.name AS name, n.labels_json AS labels_json,
                   n.summary AS summary, n.attributes_json AS attributes_json
            """,
            {"graph_id": graph_id, "name": name}
        )

        if not results:
            return None

        r = results[0]
        labels = json.loads(r.get("labels_json") or '["Entity"]')
        attributes = json.loads(r.get("attributes_json") or '{}')
        return {
            "uuid": r["uuid"] or "",
            "name": r["name"] or "",
            "labels": labels,
            "summary": r.get("summary") or "",
            "attributes": attributes,
        }

    # ==================== Edge Operations ====================

    def create_edge(
        self,
        graph_id: str,
        source_name: str,
        target_name: str,
        edge_name: str,
        fact: str = "",
        attributes: Optional[Dict[str, Any]] = None
    ) -> str:
        """创建边（关系）"""
        edge_uuid = uuid_mod.uuid4().hex[:16]

        import json
        attrs_json = json.dumps(attributes or {}, ensure_ascii=False)

        self.run_write(
            """
            MATCH (source:Entity {graph_id: $graph_id, name: $source_name})
            MATCH (target:Entity {graph_id: $graph_id, name: $target_name})
            CREATE (source)-[r:RELATES_TO {
                uuid: $uuid,
                graph_id: $graph_id,
                name: $edge_name,
                fact: $fact,
                attributes_json: $attrs_json,
                created_at: datetime()
            }]->(target)
            """,
            {
                "graph_id": graph_id,
                "source_name": source_name,
                "target_name": target_name,
                "uuid": edge_uuid,
                "edge_name": edge_name,
                "fact": fact,
                "attrs_json": attrs_json,
            }
        )

        return edge_uuid

    def get_all_edges(self, graph_id: str) -> List[Dict[str, Any]]:
        """获取图谱的所有边"""
        results = self.run_query(
            """
            MATCH (source:Entity {graph_id: $graph_id})-[r:RELATES_TO {graph_id: $graph_id}]->(target:Entity)
            RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                   source.uuid AS source_node_uuid, target.uuid AS target_node_uuid,
                   source.name AS source_node_name, target.name AS target_node_name,
                   r.attributes_json AS attributes_json,
                   r.created_at AS created_at, r.valid_at AS valid_at,
                   r.invalid_at AS invalid_at, r.expired_at AS expired_at
            """,
            {"graph_id": graph_id}
        )

        import json
        edges = []
        for r in results:
            attributes = {}
            if r.get("attributes_json"):
                try:
                    attributes = json.loads(r["attributes_json"])
                except:
                    pass

            edges.append({
                "uuid": r.get("uuid") or "",
                "name": r.get("name") or "",
                "fact": r.get("fact") or "",
                "source_node_uuid": r.get("source_node_uuid") or "",
                "target_node_uuid": r.get("target_node_uuid") or "",
                "source_node_name": r.get("source_node_name") or "",
                "target_node_name": r.get("target_node_name") or "",
                "attributes": attributes,
                "created_at": str(r["created_at"]) if r.get("created_at") else None,
                "valid_at": str(r["valid_at"]) if r.get("valid_at") else None,
                "invalid_at": str(r["invalid_at"]) if r.get("invalid_at") else None,
                "expired_at": str(r["expired_at"]) if r.get("expired_at") else None,
            })

        return edges

    def get_node_edges(self, node_uuid: str) -> List[Dict[str, Any]]:
        """获取指定节点的所有相关边"""
        results = self.run_query(
            """
            MATCH (n:Entity {uuid: $uuid})-[r:RELATES_TO]-(m:Entity)
            RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                   startNode(r).uuid AS source_node_uuid,
                   endNode(r).uuid AS target_node_uuid,
                   startNode(r).name AS source_node_name,
                   endNode(r).name AS target_node_name,
                   r.attributes_json AS attributes_json
            """,
            {"uuid": node_uuid}
        )

        import json
        edges = []
        for r in results:
            attributes = {}
            if r.get("attributes_json"):
                try:
                    attributes = json.loads(r["attributes_json"])
                except:
                    pass
            edges.append({
                "uuid": r.get("uuid") or "",
                "name": r.get("name") or "",
                "fact": r.get("fact") or "",
                "source_node_uuid": r.get("source_node_uuid") or "",
                "target_node_uuid": r.get("target_node_uuid") or "",
                "source_node_name": r.get("source_node_name") or "",
                "target_node_name": r.get("target_node_name") or "",
                "attributes": attributes,
            })

        return edges

    # ==================== Statistics ====================

    def get_graph_stats(self, graph_id: str) -> Dict[str, Any]:
        """获取图谱统计信息"""
        node_result = self.run_query(
            "MATCH (n:Entity {graph_id: $graph_id}) RETURN count(n) AS count",
            {"graph_id": graph_id}
        )
        edge_result = self.run_query(
            "MATCH ()-[r:RELATES_TO {graph_id: $graph_id}]->() RETURN count(r) AS count",
            {"graph_id": graph_id}
        )

        node_count = node_result[0]["count"] if node_result else 0
        edge_count = edge_result[0]["count"] if edge_result else 0

        # 获取实体类型统计
        import json
        nodes = self.get_all_nodes(graph_id)
        entity_types = set()
        for node in nodes:
            for label in node.get("labels", []):
                if label not in ["Entity", "Node"]:
                    entity_types.add(label)

        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "entity_types": list(entity_types),
        }

    # ==================== Search ====================

    def keyword_search_nodes(self, graph_id: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """基于关键词搜索节点"""
        results = self.run_query(
            """
            MATCH (n:Entity {graph_id: $graph_id})
            WHERE toLower(n.name) CONTAINS toLower($query)
               OR toLower(n.summary) CONTAINS toLower($query)
            RETURN n.uuid AS uuid, n.name AS name, n.labels_json AS labels_json,
                   n.summary AS summary, n.attributes_json AS attributes_json
            LIMIT $limit
            """,
            {"graph_id": graph_id, "query": query, "limit": limit}
        )

        import json
        nodes = []
        for r in results:
            labels = json.loads(r.get("labels_json") or '["Entity"]')
            attributes = json.loads(r.get("attributes_json") or '{}')
            nodes.append({
                "uuid": r["uuid"] or "",
                "name": r["name"] or "",
                "labels": labels,
                "summary": r.get("summary") or "",
                "attributes": attributes,
            })

        return nodes

    def keyword_search_edges(self, graph_id: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """基于关键词搜索边"""
        results = self.run_query(
            """
            MATCH (s:Entity)-[r:RELATES_TO {graph_id: $graph_id}]->(t:Entity)
            WHERE toLower(r.fact) CONTAINS toLower($query)
               OR toLower(r.name) CONTAINS toLower($query)
            RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                   s.uuid AS source_node_uuid, t.uuid AS target_node_uuid,
                   s.name AS source_node_name, t.name AS target_node_name,
                   r.created_at AS created_at, r.valid_at AS valid_at,
                   r.invalid_at AS invalid_at, r.expired_at AS expired_at
            LIMIT $limit
            """,
            {"graph_id": graph_id, "query": query, "limit": limit}
        )

        edges = []
        for r in results:
            edges.append({
                "uuid": r.get("uuid") or "",
                "name": r.get("name") or "",
                "fact": r.get("fact") or "",
                "source_node_uuid": r.get("source_node_uuid") or "",
                "target_node_uuid": r.get("target_node_uuid") or "",
                "source_node_name": r.get("source_node_name") or "",
                "target_node_name": r.get("target_node_name") or "",
                "created_at": str(r["created_at"]) if r.get("created_at") else None,
                "valid_at": str(r["valid_at"]) if r.get("valid_at") else None,
                "invalid_at": str(r["invalid_at"]) if r.get("invalid_at") else None,
                "expired_at": str(r["expired_at"]) if r.get("expired_at") else None,
            })

        return edges
