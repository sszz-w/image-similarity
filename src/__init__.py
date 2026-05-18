"""image-sim: 高效图片相似度两两匹配引擎

快速入门:
    >>> from src import find_similar
    >>> results = find_similar("./my_images/")
    >>> for r in results:
    ...     print(f"{r.path_a.name} ↔ {r.path_b.name}: {r.best_score:.4f}")
"""

from __future__ import annotations

__version__ = "0.1.0"

from pathlib import Path
from typing import Literal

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
    # 便捷函数
    "find_similar",
]


def find_similar(
    directory: str | Path,
    *,
    mode: Literal["hash_only", "vector_only", "hybrid"] = "hybrid",
    threshold: float = 0.8,
    hash_type: Literal["phash", "dhash", "ahash", "all"] = "dhash",
    hash_threshold: int = 20,
    feature_type: Literal["full", "color", "texture", "edge"] = "full",
    workers: int = 8,
    recursive: bool = True,
) -> list[SimilarityResult]:
    """
    一行调用：扫描目录中的图片，返回相似图片对列表。

    Args:
        directory: 图片目录路径
        mode: 检测模式
            - "hash_only": 仅哈希快速筛选+精细比对（最快）
            - "vector_only": 仅特征向量比对（最精确）
            - "hybrid": 哈希预筛+向量精细比对（推荐，兼顾速度和精度）
        threshold: 最终相似度阈值 (0~1)，越高越严格
        hash_type: 哈希算法类型
        hash_threshold: 汉明距离阈值，低于此值视为候选相似对
        feature_type: 特征提取类型
        workers: 并行线程数
        recursive: 是否递归搜索子目录

    Returns:
        按相似度从高到低排序的 SimilarityResult 列表

    Example:
        >>> from src import find_similar
        >>> # 快速扫描
        >>> results = find_similar("./photos", mode="hash_only", threshold=0.7)
        >>> # 精确扫描
        >>> results = find_similar("./photos", mode="hybrid", threshold=0.9)
    """
    directory = Path(directory)

    config = PipelineConfig(
        mode=mode,
        hash_config=HashEngineConfig(
            hash_type=hash_type,
            hamming_threshold=hash_threshold,
            max_workers=workers,
        ),
        vector_config=VectorEngineConfig(
            feature_type=feature_type,
            similarity_threshold=threshold,
            max_workers=workers,
            store_path=directory / ".image_sim_cache.pkl",
        ),
        final_threshold=threshold,
    )

    pipeline = SimilarityPipeline(config)
    return pipeline.run(directory=directory, recursive=recursive)
