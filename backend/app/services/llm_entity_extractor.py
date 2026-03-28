"""
LLM实体提取服务
使用LLM从文本中提取实体和关系
"""

import json
from typing import Dict, Any, List, Optional

from ..utils.llm_client import LLMClient
from ..utils.logger import get_logger

logger = get_logger('mirofish.llm_entity_extractor')


class LLMEntityExtractor:
    """LLM实体提取器"""

    def __init__(self, llm_client: Optional[LLMClient] = None, ontology: Optional[Dict[str, Any]] = None):
        self.llm = llm_client or LLMClient()
        self.ontology = ontology or {}

    def extract(self, text: str) -> Dict[str, Any]:
        """
        从文本中提取实体和关系

        Args:
            text: 输入文本

        Returns:
            {"entities": [...], "relationships": [...]}
        """
        # 构建本体约束描述
        ontology_desc = self._build_ontology_description()

        system_prompt = """你是一个专业的知识图谱实体提取助手。从给定文本中提取实体和关系。

请以JSON格式返回结果：
{
    "entities": [
        {
            "name": "实体名称",
            "type": "实体类型",
            "summary": "实体的简要描述"
        }
    ],
    "relationships": [
        {
            "source": "源实体名称",
            "target": "目标实体名称",
            "name": "关系类型名称",
            "fact": "描述这个关系的自然语言句子"
        }
    ]
}

要求：
1. 提取所有重要的实体（人物、组织、地点、事件等）
2. 提取实体之间的关系
3. 实体名称要规范化（使用全名，保持一致）
4. 每个关系都要有清晰的fact描述
5. 如果文本信息不足以提取任何实体或关系，返回空列表"""

        if ontology_desc:
            system_prompt += f"\n\n本体约束（优先使用以下定义的类型）：\n{ontology_desc}"

        user_prompt = f"请从以下文本中提取实体和关系：\n\n{text}"

        try:
            result = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=4096
            )

            entities = result.get("entities", [])
            relationships = result.get("relationships", [])

            logger.info(f"LLM提取完成: {len(entities)} 个实体, {len(relationships)} 条关系")
            return {"entities": entities, "relationships": relationships}

        except Exception as e:
            logger.error(f"LLM实体提取失败: {e}")
            return {"entities": [], "relationships": []}

    def extract_and_store(self, text: str, graph_id: str, neo4j_client) -> Dict[str, int]:
        """
        提取实体和关系并存储到Neo4j

        Args:
            text: 输入文本
            graph_id: 图谱ID
            neo4j_client: Neo4jClient实例

        Returns:
            {"entities_count": int, "relationships_count": int}
        """
        result = self.extract(text)

        entities_count = 0
        relationships_count = 0

        # 存储实体
        for entity in result.get("entities", []):
            try:
                neo4j_client.create_or_merge_node(
                    graph_id=graph_id,
                    name=entity.get("name", ""),
                    entity_type=entity.get("type", "Entity"),
                    summary=entity.get("summary", ""),
                    attributes=entity.get("attributes", {})
                )
                entities_count += 1
            except Exception as e:
                logger.warning(f"存储实体失败 ({entity.get('name')}): {e}")

        # 存储关系
        for rel in result.get("relationships", []):
            try:
                source_name = rel.get("source", "")
                target_name = rel.get("target", "")

                if not source_name or not target_name:
                    continue

                # 确保源和目标节点存在
                if not neo4j_client.get_node_by_name(graph_id, source_name):
                    neo4j_client.create_or_merge_node(
                        graph_id=graph_id,
                        name=source_name,
                        entity_type="Entity"
                    )

                if not neo4j_client.get_node_by_name(graph_id, target_name):
                    neo4j_client.create_or_merge_node(
                        graph_id=graph_id,
                        name=target_name,
                        entity_type="Entity"
                    )

                neo4j_client.create_edge(
                    graph_id=graph_id,
                    source_name=source_name,
                    target_name=target_name,
                    edge_name=rel.get("name", "related_to"),
                    fact=rel.get("fact", "")
                )
                relationships_count += 1
            except Exception as e:
                logger.warning(f"存储关系失败 ({rel.get('source')} -> {rel.get('target')}): {e}")

        logger.info(f"实体提取并存储完成: {entities_count} 个实体, {relationships_count} 条关系")
        return {"entities_count": entities_count, "relationships_count": relationships_count}

    def _build_ontology_description(self) -> str:
        """构建本体描述字符串"""
        if not self.ontology:
            return ""

        parts = []

        entity_types = self.ontology.get("entity_types", [])
        if entity_types:
            parts.append("实体类型:")
            for et in entity_types:
                desc = et.get("description", "")
                parts.append(f"  - {et['name']}: {desc}")

        edge_types = self.ontology.get("edge_types", [])
        if edge_types:
            parts.append("\n关系类型:")
            for et in edge_types:
                desc = et.get("description", "")
                parts.append(f"  - {et['name']}: {desc}")

        return "\n".join(parts)
