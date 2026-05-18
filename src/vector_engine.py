"""
方案二：特征向量存库引擎

使用多维特征（颜色直方图 + 纹理特征 + 边缘特征）提取图片特征向量，存入本地库。
比对时直接用特征向量计算余弦距离/欧氏距离，
省去重复的图片提取和编码开销。
支持增量更新和批量查询。

特征维度构成：
- 颜色直方图特征: 3通道 × 64bins = 192维
- 纹理特征 (LBP-like): 256维
- 边缘方向直方图: 36维
- 空间颜色分布 (4×4网格): 48维
总计: 532维 归一化后的特征向量
"""

from __future__ import annotations

import hashlib
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm


@dataclass
class FeatureRecord:
    """单张图片的特征记录"""
    path: Path
    feature_vector: np.ndarray  # 特征向量
    file_hash: str = ""  # 文件 MD5，用于检测变更


@dataclass
class VectorPairResult:
    """特征向量比对结果"""
    path_a: Path
    path_b: Path
    cosine_similarity: float
    euclidean_distance: float


@dataclass
class VectorEngineConfig:
    """特征向量引擎配置"""
    feature_type: Literal["full", "color", "texture", "edge"] = "full"
    similarity_threshold: float = 0.85  # 余弦相似度阈值
    distance_metric: Literal["cosine", "euclidean", "both"] = "cosine"
    max_workers: int = 8  # 特征提取并行数
    resize_to: int = 256  # 统一缩放尺寸
    store_path: Path = field(default_factory=lambda: Path("./feature_store.pkl"))


class FeatureVectorEngine:
    """特征向量存库引擎"""

    def __init__(self, config: VectorEngineConfig | None = None):
        self.config = config or VectorEngineConfig()
        self._store: dict[str, FeatureRecord] = {}

        # 加载已有特征库
        if self.config.store_path.exists():
            self._load_store()

    # ─── 特征提取方法 ───

    def _color_histogram_feature(self, img: Image.Image) -> np.ndarray:
        """颜色直方图特征 (192维)"""
        img_resized = img.resize((self.config.resize_to, self.config.resize_to))
        arr = np.array(img_resized, dtype=np.float64)

        features = []
        for channel in range(3):
            hist, _ = np.histogram(arr[:, :, channel], bins=64, range=(0, 256))
            hist = hist.astype(np.float64)
            hist /= hist.sum() + 1e-10
            features.append(hist)

        return np.concatenate(features)

    def _texture_feature(self, img: Image.Image) -> np.ndarray:
        """纹理特征 - 简化版 LBP (256维)"""
        img_gray = img.convert("L").resize((self.config.resize_to, self.config.resize_to))
        arr = np.array(img_gray, dtype=np.int16)

        h, w = arr.shape
        # 简化的 LBP: 比较中心像素与8邻域
        lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)

        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        for bit, (dy, dx) in enumerate(offsets):
            neighbor = arr[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            center = arr[1 : h - 1, 1 : w - 1]
            lbp |= ((neighbor >= center).astype(np.uint8) << bit)

        # LBP 直方图
        hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
        hist = hist.astype(np.float64)
        hist /= hist.sum() + 1e-10
        return hist

    def _edge_feature(self, img: Image.Image) -> np.ndarray:
        """边缘方向直方图 (36维)"""
        img_gray = img.convert("L").resize((self.config.resize_to, self.config.resize_to))
        arr = np.array(img_gray, dtype=np.float64)

        # Sobel 算子
        # Gx
        gx = np.zeros_like(arr)
        gx[:, 1:-1] = arr[:, 2:] - arr[:, :-2]
        # Gy
        gy = np.zeros_like(arr)
        gy[1:-1, :] = arr[2:, :] - arr[:-2, :]

        magnitude = np.sqrt(gx**2 + gy**2)
        angle = np.arctan2(gy, gx) * 180 / np.pi  # -180 ~ 180
        angle = (angle + 180) % 360  # 0 ~ 360

        # 加权方向直方图
        hist, _ = np.histogram(angle, bins=36, range=(0, 360), weights=magnitude)
        hist = hist.astype(np.float64)
        hist /= hist.sum() + 1e-10
        return hist

    def _spatial_color_feature(self, img: Image.Image) -> np.ndarray:
        """空间颜色分布特征 (4×4网格 × 3通道 = 48维)"""
        img_resized = img.resize((self.config.resize_to, self.config.resize_to))
        arr = np.array(img_resized, dtype=np.float64)

        grid_size = 4
        h, w = arr.shape[:2]
        cell_h, cell_w = h // grid_size, w // grid_size

        features = []
        for i in range(grid_size):
            for j in range(grid_size):
                cell = arr[
                    i * cell_h : (i + 1) * cell_h,
                    j * cell_w : (j + 1) * cell_w,
                ]
                # 每个网格取各通道均值
                features.extend(cell.mean(axis=(0, 1)) / 255.0)

        return np.array(features, dtype=np.float64)

    def extract_feature(self, image_path: Path) -> np.ndarray:
        """提取单张图片的完整特征向量"""
        img = Image.open(image_path).convert("RGB")

        parts = []
        if self.config.feature_type in ("full", "color"):
            parts.append(self._color_histogram_feature(img))
        if self.config.feature_type in ("full", "texture"):
            parts.append(self._texture_feature(img))
        if self.config.feature_type in ("full", "edge"):
            parts.append(self._edge_feature(img))
        if self.config.feature_type == "full":
            parts.append(self._spatial_color_feature(img))

        feature = np.concatenate(parts)
        # L2 归一化
        norm = np.linalg.norm(feature)
        if norm > 1e-10:
            feature = feature / norm
        return feature

    # ─── 批量处理 ───

    def _get_file_hash(self, path: Path) -> str:
        """计算文件 MD5"""
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def _extract_single(self, path: Path) -> FeatureRecord:
        """提取单张图片特征（带缓存检查）"""
        file_hash = self._get_file_hash(path)
        cache_key = str(path.resolve())

        if cache_key in self._store and self._store[cache_key].file_hash == file_hash:
            return self._store[cache_key]

        vec = self.extract_feature(path)
        record = FeatureRecord(path=path, feature_vector=vec, file_hash=file_hash)
        self._store[cache_key] = record
        return record

    def extract_features_batch(self, image_paths: list[Path]) -> list[FeatureRecord]:
        """并行批量提取特征向量"""
        records: list[FeatureRecord] = []
        errors: list[tuple[Path, Exception]] = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            future_to_path = {
                executor.submit(self._extract_single, path): path
                for path in image_paths
            }
            for future in tqdm(
                as_completed(future_to_path),
                total=len(image_paths),
                desc="提取特征向量",
            ):
                path = future_to_path[future]
                try:
                    records.append(future.result())
                except Exception as e:
                    errors.append((path, e))

        if errors:
            print(f"\n⚠️ {len(errors)} 张图片处理失败:")
            for path, err in errors[:5]:
                print(f"  - {path.name}: {err}")

        return records

    # ─── 相似度计算 ───

    def compute_similarity(
        self, vec_a: np.ndarray, vec_b: np.ndarray
    ) -> tuple[float, float]:
        """计算两个特征向量的相似度"""
        # 余弦相似度（已归一化，直接点积）
        cosine_sim = float(np.dot(vec_a, vec_b))
        # 欧氏距离
        euclidean_dist = float(np.linalg.norm(vec_a - vec_b))
        return cosine_sim, euclidean_dist

    def compare_all_pairs(self, records: list[FeatureRecord]) -> list[VectorPairResult]:
        """比对所有图片对的特征向量（使用矩阵加速）"""
        n = len(records)
        if n < 2:
            return []

        # 构建特征矩阵
        features = np.stack([r.feature_vector for r in records])  # (n, dim)

        # 余弦相似度矩阵 (特征已归一化，直接点积)
        print("⚡ 矩阵加速计算向量距离...")
        sim_matrix = features @ features.T  # (n, n)

        # 提取上三角（不含对角线）
        indices = np.triu_indices(n, k=1)
        similarities = sim_matrix[indices]

        # 欧氏距离 (归一化向量: ||a-b||^2 = 2 - 2*cos(a,b))
        distances = np.sqrt(np.clip(2.0 - 2.0 * similarities, 0, None))

        # 筛选超过阈值的对
        mask = similarities >= self.config.similarity_threshold
        matched_indices = np.where(mask)[0]

        results: list[VectorPairResult] = []
        for idx in matched_indices:
            i, j = int(indices[0][idx]), int(indices[1][idx])
            results.append(
                VectorPairResult(
                    path_a=records[i].path,
                    path_b=records[j].path,
                    cosine_similarity=float(similarities[idx]),
                    euclidean_distance=float(distances[idx]),
                )
            )

        return sorted(results, key=lambda x: x.cosine_similarity, reverse=True)

    # ─── 完整流程 ───

    def run(self, image_paths: list[Path]) -> list[VectorPairResult]:
        """
        完整流程：
        1. 并行提取特征向量（利用缓存）
        2. 矩阵加速计算所有对的向量距离
        3. 返回超过阈值的结果
        """
        print(f"📸 输入图片: {len(image_paths)} 张")
        print(f"📊 总对数: {len(image_paths) * (len(image_paths) - 1) // 2}")
        print(f"🔧 特征类型: {self.config.feature_type}, 阈值: {self.config.similarity_threshold}")
        print()

        # Step 1: 并行提取特征
        records = self.extract_features_batch(image_paths)

        if len(records) < 2:
            print("⚠️ 有效图片不足 2 张，无法比对")
            return []

        # Step 2: 矩阵加速比对
        print(f"\n🔍 比对 {len(records)} 张图片...")
        results = self.compare_all_pairs(records)
        print(f"\n✅ 发现 {len(results)} 对相似图片")

        # Step 3: 保存特征库
        self.save_store()

        return results

    # ─── 持久化 ───

    def save_store(self):
        """保存特征库到磁盘"""
        with open(self.config.store_path, "wb") as f:
            pickle.dump(self._store, f)
        print(f"💾 特征库已保存: {self.config.store_path} ({len(self._store)} 条记录)")

    def _load_store(self):
        """从磁盘加载特征库"""
        try:
            with open(self.config.store_path, "rb") as f:
                self._store = pickle.load(f)
            print(f"📂 特征库已加载: {len(self._store)} 条记录")
        except Exception as e:
            print(f"⚠️ 特征库加载失败: {e}")
            self._store = {}

    def clear_store(self):
        """清空特征库"""
        self._store = {}
        if self.config.store_path.exists():
            self.config.store_path.unlink()
        print("🗑️ 特征库已清空")
