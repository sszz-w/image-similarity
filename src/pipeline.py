"""
统一调度器：整合两种方案的混合引擎

支持：
- 仅使用哈希方案（快速但粗略）
- 仅使用特征向量方案（精确但较慢）
- 混合方案：哈希预筛 + 向量精细比对（兼顾速度和精度）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .hash_engine import HashEngineConfig, PerceptualHashEngine, PairMatch
from .vector_engine import VectorEngineConfig, FeatureVectorEngine, VectorPairResult


@dataclass
class SimilarityResult:
    """统一的相似度结果"""
    path_a: Path
    path_b: Path
    hash_distance: int | None = None
    cosine_similarity: float | None = None
    euclidean_distance: float | None = None
    refined_score: float | None = None
    method: str = ""

    @property
    def best_score(self) -> float:
        """返回最佳相似度评分"""
        if self.cosine_similarity is not None:
            return self.cosine_similarity
        if self.refined_score is not None:
            return self.refined_score
        if self.hash_distance is not None:
            # 将汉明距离转为 0~1 相似度（假设 hash_size=16，总位数=256）
            return 1.0 - self.hash_distance / 256.0
        return 0.0


@dataclass
class PipelineConfig:
    """流水线配置"""
    mode: Literal["hash_only", "vector_only", "hybrid"] = "hybrid"
    hash_config: HashEngineConfig = field(default_factory=HashEngineConfig)
    vector_config: VectorEngineConfig = field(default_factory=VectorEngineConfig)
    final_threshold: float = 0.8  # 最终输出阈值
    supported_extensions: tuple[str, ...] = (
        ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp",
    )


class SimilarityPipeline:
    """统一相似度检测流水线"""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._hash_engine: PerceptualHashEngine | None = None
        self._vector_engine: FeatureVectorEngine | None = None

    @property
    def hash_engine(self) -> PerceptualHashEngine:
        if self._hash_engine is None:
            self._hash_engine = PerceptualHashEngine(self.config.hash_config)
        return self._hash_engine

    @property
    def vector_engine(self) -> FeatureVectorEngine:
        if self._vector_engine is None:
            self._vector_engine = FeatureVectorEngine(self.config.vector_config)
        return self._vector_engine

    def discover_images(self, directory: Path, recursive: bool = True) -> list[Path]:
        """发现目录中的所有图片文件"""
        images: list[Path] = []
        pattern = "**/*" if recursive else "*"

        for ext in self.config.supported_extensions:
            images.extend(directory.glob(f"{pattern}{ext}"))
            images.extend(directory.glob(f"{pattern}{ext.upper()}"))

        # 去重并排序
        images = sorted(set(images))
        print(f"📁 发现 {len(images)} 张图片: {directory}")
        return images

    def run(
        self,
        image_paths: list[Path] | None = None,
        directory: Path | None = None,
        recursive: bool = True,
    ) -> list[SimilarityResult]:
        """
        执行相似度检测流水线

        Args:
            image_paths: 直接指定图片路径列表
            directory: 或指定目录自动发现图片
            recursive: 是否递归搜索子目录
        """
        # 获取图片列表
        if image_paths is None:
            if directory is None:
                raise ValueError("必须提供 image_paths 或 directory")
            image_paths = self.discover_images(directory, recursive)

        if len(image_paths) < 2:
            print("⚠️ 需要至少 2 张图片")
            return []

        print(f"\n{'='*60}")
        print(f"🚀 相似度检测流水线 (模式: {self.config.mode})")
        print(f"{'='*60}\n")

        if self.config.mode == "hash_only":
            return self._run_hash_only(image_paths)
        elif self.config.mode == "vector_only":
            return self._run_vector_only(image_paths)
        else:
            return self._run_hybrid(image_paths)

    def _run_hash_only(self, image_paths: list[Path]) -> list[SimilarityResult]:
        """仅哈希方案"""
        matches = self.hash_engine.run(image_paths)
        return [
            SimilarityResult(
                path_a=m.path_a,
                path_b=m.path_b,
                hash_distance=m.hamming_distance,
                refined_score=m.similarity_score if m.is_refined else None,
                method="hash",
            )
            for m in matches
            if not m.is_refined or m.similarity_score >= self.config.final_threshold
        ]

    def _run_vector_only(self, image_paths: list[Path]) -> list[SimilarityResult]:
        """仅特征向量方案"""
        results = self.vector_engine.run(image_paths)
        return [
            SimilarityResult(
                path_a=r.path_a,
                path_b=r.path_b,
                cosine_similarity=r.cosine_similarity,
                euclidean_distance=r.euclidean_distance,
                method="vector",
            )
            for r in results
            if r.cosine_similarity >= self.config.final_threshold
        ]

    def _run_hybrid(self, image_paths: list[Path]) -> list[SimilarityResult]:
        """混合方案：哈希预筛 + 向量精细比对"""
        print("📋 阶段 1/2: 感知哈希快速筛选")
        print("-" * 40)

        # Step 1: 哈希快速筛选（不做精细比对）
        hash_results = self.hash_engine.compute_hashes_parallel(image_paths)
        candidates = self.hash_engine.fast_filter(hash_results)
        print(f"\n🎯 哈希筛选通过: {len(candidates)} 对")

        if not candidates:
            print("✅ 未发现相似图片")
            return []

        # Step 2: 对候选对用特征向量做精细比对
        print(f"\n📋 阶段 2/2: 特征向量精细比对")
        print("-" * 40)

        # 收集需要提取特征的唯一图片
        unique_paths = set()
        for c in candidates:
            unique_paths.add(c.path_a)
            unique_paths.add(c.path_b)

        unique_paths_list = sorted(unique_paths)
        records = self.vector_engine.extract_features_batch(unique_paths_list)

        # 构建路径到特征的映射
        path_to_feature = {
            str(r.path.resolve()): r.feature_vector for r in records
        }

        # 对候选对计算向量相似度
        results: list[SimilarityResult] = []
        for c in candidates:
            key_a = str(c.path_a.resolve())
            key_b = str(c.path_b.resolve())

            if key_a not in path_to_feature or key_b not in path_to_feature:
                continue

            cos_sim, euc_dist = self.vector_engine.compute_similarity(
                path_to_feature[key_a], path_to_feature[key_b]
            )

            if cos_sim >= self.config.final_threshold:
                results.append(
                    SimilarityResult(
                        path_a=c.path_a,
                        path_b=c.path_b,
                        hash_distance=c.hamming_distance,
                        cosine_similarity=cos_sim,
                        euclidean_distance=euc_dist,
                        method="hybrid",
                    )
                )

        results.sort(key=lambda x: x.best_score, reverse=True)
        self.vector_engine.save_store()

        print(f"\n✅ 最终结果: {len(results)} 对相似图片 (阈值: {self.config.final_threshold})")
        return results

    def print_results(self, results: list[SimilarityResult]):
        """格式化打印结果"""
        if not results:
            print("\n📭 未发现相似图片")
            return

        print(f"\n{'='*70}")
        print(f"📊 相似图片检测结果 ({len(results)} 对)")
        print(f"{'='*70}")

        for i, r in enumerate(results, 1):
            print(f"\n  #{i}")
            print(f"    📄 A: {r.path_a.name}")
            print(f"    📄 B: {r.path_b.name}")
            if r.cosine_similarity is not None:
                print(f"    🎯 余弦相似度: {r.cosine_similarity:.4f}")
            if r.hash_distance is not None:
                print(f"    🔢 汉明距离: {r.hash_distance}")
            if r.refined_score is not None:
                print(f"    📐 精细评分: {r.refined_score:.4f}")
            print(f"    ⭐ 综合评分: {r.best_score:.4f}")
            print(f"    🏷️ 方法: {r.method}")

        print(f"\n{'='*70}")
