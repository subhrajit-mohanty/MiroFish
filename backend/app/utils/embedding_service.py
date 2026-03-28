"""
Embedding生成服务
使用OpenAI兼容API生成文本向量
"""

from typing import List, Optional

from openai import OpenAI

from ..config import Config
from .logger import get_logger

logger = get_logger('mirofish.embedding_service')


class EmbeddingService:
    """Embedding生成服务"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = base_url or Config.LLM_BASE_URL
        self.model = model or Config.EMBEDDING_MODEL_NAME

        if not self.api_key:
            raise ValueError("LLM_API_KEY 未配置（用于Embedding生成）")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        logger.info(f"EmbeddingService 初始化完成: model={self.model}")

    def embed(self, text: str) -> List[float]:
        """生成单个文本的embedding"""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.warning(f"Embedding生成失败: {e}")
            return []

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成embedding"""
        if not texts:
            return []

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.warning(f"批量Embedding生成失败: {e}")
            return [[] for _ in texts]
