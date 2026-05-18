"""
方案一：感知哈希快速筛选引擎

使用 pHash/dHash 对所有图片计算哈希值，通过汉明距离快速筛选出
可能相似的图片对，只对哈希距离接近的再做精细比对。
引擎内部使用线程池并行处理多对文件。
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Literal

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm


@dataclass
class HashResult:
    """单张图片的哈希结果"""
    path: Path
    phash: imagehash.ImageHash
    dhash: imagehash.ImageHash
    ahash: imagehash.ImageHash


@dataclass
class PairMatch:
    """一对图片的匹配结果"""
    path_a: Path
    path_b: Path
    hamming_distance: int
    hash_type: str
    similarity_score: float = 0.0  # 精细比对分数 (0~1)
    is_refined: bool = False


@dataclass
class HashEngineConfig:
    """哈希引擎配置"""
    hash_size: int = 16  # 哈希尺寸，越大越精确
    hash_type: Literal["phash", "dhash", "ahash", "all"] = "phash"
    hamming_threshold: int = 10  # 汉明距离阈值，低于此值进入精细比对
    max_workers: int = 8  # 并行线程数
    refine_method: Literal["histogram", "ssim", "pixel"] = "histogram"
    batch_size: int = 100  # 批处理大小


class PerceptualHashEngine:
    """感知哈希快速筛选引擎"""

    def __init__(self, config: HashEngineConfig | None = None):
        self.config = config or HashEngineConfig()
        self._hash_cache: dict[str, HashResult] = {}

    def compute_hash(self, image_path: Path) -> HashResult:
        """计算单张图片的感知哈希"""
        cache_key = str(image_path.resolve())
        if cache_key in self._hash_cache:
            return self._hash_cache[cache_key]

        img = Image.open(image_path).convert("RGB")

        phash = imagehash.phash(img, hash_size=self.config.hash_size)
        dhash = imagehash.dhash(img, hash_size=self.config.hash_size)
        ahash = imagehash.average_hash(img, hash_size=self.config.hash_size)

        result = HashResult(path=image_path, phash=phash, dhash=dhash, ahash=ahash)
        self._hash_cache[cache_key] = result
        return result

    def compute_hashes_parallel(self, image_paths: list[Path]) -> list[HashResult]:
        """并行计算多张图片的哈希值"""
        results: list[HashResult] = []
        errors: list[tuple[Path, Exception]] = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            future_to_path = {
                executor.submit(self.compute_hash, path): path
                for path in image_paths
            }
            for future in tqdm(
                as_completed(future_to_path),
                total=len(image_paths),
                desc="计算哈希值",
            ):
                path = future_to_path[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    errors.append((path, e))

        if errors:
            print(f"\n⚠️ {len(errors)} 张图片处理失败:")
            for path, err in errors[:5]:
                print(f"  - {path.name}: {err}")

        return results

    def _get_hamming_distance(self, a: HashResult, b: HashResult) -> int:
        """根据配置的哈希类型计算汉明距离"""
        if self.config.hash_type == "phash":
            return a.phash - b.phash
        elif self.config.hash_type == "dhash":
            return a.dhash - b.dhash
        elif self.config.hash_type == "ahash":
            return a.ahash - b.ahash
        else:
            # 使用多种哈希的最小距离
            return min(a.phash - b.phash, a.dhash - b.dhash, a.ahash - b.ahash)

    def fast_filter(self, hash_results: list[HashResult]) -> list[PairMatch]:
        """快速筛选：对所有哈希结果进行两两比对，返回汉明距离低于阈值的图片对"""
        candidates: list[PairMatch] = []
        total_pairs = len(hash_results) * (len(hash_results) - 1) // 2

        for a, b in tqdm(
            combinations(hash_results, 2),
            total=total_pairs,
            desc="快速筛选",
        ):
            distance = self._get_hamming_distance(a, b)
            if distance <= self.config.hamming_threshold:
                candidates.append(
                    PairMatch(
                        path_a=a.path,
                        path_b=b.path,
                        hamming_distance=distance,
                        hash_type=self.config.hash_type,
                    )
                )

        return candidates

    def refine_pair(self, pair: PairMatch) -> PairMatch:
        """对单对图片进行精细比对"""
        img_a = Image.open(pair.path_a).convert("RGB")
        img_b = Image.open(pair.path_b).convert("RGB")

        if self.config.refine_method == "histogram":
            score = self._histogram_similarity(img_a, img_b)
        elif self.config.refine_method == "ssim":
            score = self._structural_similarity(img_a, img_b)
        else:
            score = self._pixel_similarity(img_a, img_b)

        pair.similarity_score = score
        pair.is_refined = True
        return pair

    def refine_parallel(self, candidates: list[PairMatch]) -> list[PairMatch]:
        """并行精细比对所有候选对"""
        refined: list[PairMatch] = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            future_to_pair = {
                executor.submit(self.refine_pair, pair): pair
                for pair in candidates
            }
            for future in tqdm(
                as_completed(future_to_pair),
                total=len(candidates),
                desc="精细比对",
            ):
                try:
                    refined.append(future.result())
                except Exception as e:
                    pair = future_to_pair[future]
                    print(f"  精细比对失败: {pair.path_a.name} vs {pair.path_b.name}: {e}")

        return sorted(refined, key=lambda x: x.similarity_score, reverse=True)

    def run(self, image_paths: list[Path]) -> list[PairMatch]:
        """
        完整流程：
        1. 并行计算所有图片哈希
        2. 快速筛选候选对
        3. 并行精细比对候选对
        """
        print(f"📸 输入图片: {len(image_paths)} 张")
        print(f"📊 总对数: {len(image_paths) * (len(image_paths) - 1) // 2}")
        print(f"🔧 哈希类型: {self.config.hash_type}, 阈值: {self.config.hamming_threshold}")
        print()

        # Step 1: 并行计算哈希
        hash_results = self.compute_hashes_parallel(image_paths)

        # Step 2: 快速筛选
        candidates = self.fast_filter(hash_results)
        print(f"\n🎯 候选对: {len(candidates)} 对 (通过哈希筛选)")

        if not candidates:
            print("✅ 未发现相似图片")
            return []

        # Step 3: 并行精细比对
        refined = self.refine_parallel(candidates)
        print(f"\n✅ 精细比对完成: {len(refined)} 对")

        return refined

    # ---- 精细比对方法 ----

    @staticmethod
    def _histogram_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
        """直方图相似度 (余弦相似度)"""
        # 统一尺寸
        size = (256, 256)
        img_a = img_a.resize(size)
        img_b = img_b.resize(size)

        # 计算颜色直方图
        hist_a = np.array(img_a.histogram(), dtype=np.float64)
        hist_b = np.array(img_b.histogram(), dtype=np.float64)

        # 归一化
        hist_a /= hist_a.sum() + 1e-10
        hist_b /= hist_b.sum() + 1e-10

        # 余弦相似度
        dot = np.dot(hist_a, hist_b)
        norm_a = np.linalg.norm(hist_a)
        norm_b = np.linalg.norm(hist_b)
        return float(dot / (norm_a * norm_b + 1e-10))

    @staticmethod
    def _structural_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
        """结构相似性 (简化版 SSIM)"""
        size = (256, 256)
        arr_a = np.array(img_a.resize(size), dtype=np.float64)
        arr_b = np.array(img_b.resize(size), dtype=np.float64)

        # 计算 SSIM 的简化版本
        mu_a = arr_a.mean()
        mu_b = arr_b.mean()
        sigma_a = arr_a.std()
        sigma_b = arr_b.std()
        sigma_ab = ((arr_a - mu_a) * (arr_b - mu_b)).mean()

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        ssim = ((2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (sigma_a**2 + sigma_b**2 + c2)
        )
        return float(max(0.0, ssim))

    @staticmethod
    def _pixel_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
        """像素级相似度 (MSE 反转)"""
        size = (128, 128)
        arr_a = np.array(img_a.resize(size), dtype=np.float64)
        arr_b = np.array(img_b.resize(size), dtype=np.float64)

        mse = np.mean((arr_a - arr_b) ** 2)
        # 将 MSE 转为 0~1 相似度
        max_mse = 255.0**2
        return float(1.0 - mse / max_mse)
