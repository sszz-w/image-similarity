"""image-sim: 高效图片相似度两两匹配引擎"""

__version__ = "0.1.0"

from .hash_engine import HashEngineConfig, HashResult, PairMatch, PerceptualHashEngine
from .vector_engine import (
    FeatureRecord,
    FeatureVectorEngine,
    VectorEngineConfig,
    VectorPairResult,
)
from .pipeline import PipelineConfig, SimilarityPipeline, SimilarityResult

__all__ = [
    # 方案一：感知哈希
    "HashEngineConfig",
    "HashResult",
    "PairMatch",
    "PerceptualHashEngine",
    # 方案二：特征向量
    "FeatureRecord",
    "FeatureVectorEngine",
    "VectorEngineConfig",
    "VectorPairResult",
    # 统一流水线
    "PipelineConfig",
    "SimilarityPipeline",
    "SimilarityResult",
]
