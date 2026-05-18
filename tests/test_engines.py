"""
测试套件：覆盖哈希引擎、向量引擎、流水线三大模块
使用 Pillow 动态生成测试图片，无需额外资源文件。
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter


# ─── 测试用图片生成工具 ───


def _make_solid(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (256, 256)):
    """生成纯色图片"""
    img = Image.new("RGB", size, color)
    img.save(path)


def _make_gradient(path: Path, direction: str = "horizontal", size: tuple[int, int] = (256, 256)):
    """生成渐变图片"""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    if direction == "horizontal":
        for x in range(size[0]):
            arr[:, x, 0] = int(255 * x / size[0])
        for y in range(size[1]):
            arr[y, :, 1] = int(128 * y / size[1])
        arr[:, :, 2] = 100
    else:
        arr[:, :, 0] = 100
        for y in range(size[1]):
            arr[y, :, 1] = int(255 * y / size[1])
        for x in range(size[0]):
            arr[:, x, 2] = int(128 * x / size[0])
    Image.fromarray(arr).save(path)


def _make_noisy_copy(src_path: Path, dst_path: Path, noise_level: int = 5):
    """对图片添加轻微噪声，生成近似副本"""
    img = Image.open(src_path)
    arr = np.array(img, dtype=np.int16)
    rng = np.random.RandomState(123)
    noise = rng.randint(-noise_level, noise_level + 1, arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(dst_path)


def _make_resized_copy(src_path: Path, dst_path: Path, scale: float = 0.8):
    """缩放图片生成近似副本"""
    img = Image.open(src_path)
    w, h = img.size
    new_size = (int(w * scale), int(h * scale))
    img.resize(new_size, Image.LANCZOS).resize((w, h), Image.LANCZOS).save(dst_path)


def _make_blurred_copy(src_path: Path, dst_path: Path, radius: int = 2):
    """模糊图片生成近似副本"""
    img = Image.open(src_path)
    img.filter(ImageFilter.GaussianBlur(radius=radius)).save(dst_path)


def _make_shapes(path: Path, seed: int = 42, size: tuple[int, int] = (256, 256)):
    """生成带随机几何图形的图片"""
    rng = np.random.RandomState(seed)
    img = Image.new("RGB", size, (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for _ in range(10):
        x1, y1 = rng.randint(0, size[0]), rng.randint(0, size[1])
        x2, y2 = x1 + rng.randint(20, 80), y1 + rng.randint(20, 80)
        color = tuple(rng.randint(0, 256, 3).tolist())
        if rng.random() > 0.5:
            draw.rectangle([x1, y1, x2, y2], fill=color)
        else:
            draw.ellipse([x1, y1, x2, y2], fill=color)
    img.save(path)


# ─── Fixtures ───


@pytest.fixture
def tmp_image_dir():
    """创建包含多种测试图片的临时目录"""
    tmpdir = Path(tempfile.mkdtemp(prefix="image_sim_test_"))
    try:
        # 1. 原图 A：渐变
        _make_gradient(tmpdir / "gradient_h.png", "horizontal")
        # 2. A 的噪声副本 → 应被检测为相似
        _make_noisy_copy(tmpdir / "gradient_h.png", tmpdir / "gradient_h_noisy.png", noise_level=3)
        # 3. A 的模糊副本 → 应被检测为相似
        _make_blurred_copy(tmpdir / "gradient_h.png", tmpdir / "gradient_h_blur.png", radius=2)
        # 4. 完全不同的渐变
        _make_gradient(tmpdir / "gradient_v.png", "vertical")
        # 5. 纯色图
        _make_solid(tmpdir / "red.png", (255, 0, 0))
        _make_solid(tmpdir / "blue.png", (0, 0, 255))
        # 6. 几何图形
        _make_shapes(tmpdir / "shapes_1.png", seed=42)
        _make_shapes(tmpdir / "shapes_2.png", seed=42)  # 相同种子 → 完全相同
        _make_shapes(tmpdir / "shapes_3.png", seed=99)  # 不同种子 → 不同

        yield tmpdir
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def all_images(tmp_image_dir: Path) -> list[Path]:
    return sorted(tmp_image_dir.glob("*.png"))


# ─── 测试: 哈希引擎 ───


class TestHashEngine:

    def test_compute_hash_single(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(hash_size=8))
        result = engine.compute_hash(tmp_image_dir / "red.png")

        assert result.phash is not None
        assert result.dhash is not None
        assert result.ahash is not None
        assert result.path == tmp_image_dir / "red.png"

    def test_compute_hashes_parallel(self, all_images: list[Path]):
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(max_workers=4))
        results = engine.compute_hashes_parallel(all_images)

        assert len(results) == len(all_images)

    def test_identical_images_zero_distance(self, tmp_image_dir: Path):
        """相同种子生成的相同图片，哈希距离应为 0"""
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(hash_size=8))
        h1 = engine.compute_hash(tmp_image_dir / "shapes_1.png")
        h2 = engine.compute_hash(tmp_image_dir / "shapes_2.png")

        assert h1.phash - h2.phash == 0
        assert h1.dhash - h2.dhash == 0

    def test_different_images_high_distance(self, tmp_image_dir: Path):
        """完全不同的图片（有纹理），哈希距离应较大"""
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(hash_size=8))
        # 纯色图的 phash 几乎相同（缺少纹理），改用有内容的图
        h_shapes1 = engine.compute_hash(tmp_image_dir / "shapes_1.png")
        h_shapes3 = engine.compute_hash(tmp_image_dir / "shapes_3.png")

        assert h_shapes1.phash - h_shapes3.phash > 10

    def test_noisy_copy_low_distance(self, tmp_image_dir: Path):
        """添加轻微噪声的副本，dhash 距离应很小（dhash 对噪声更鲁棒）"""
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(hash_size=8))
        h_orig = engine.compute_hash(tmp_image_dir / "gradient_h.png")
        h_noisy = engine.compute_hash(tmp_image_dir / "gradient_h_noisy.png")

        # dhash 基于相邻像素差异，对轻微噪声鲁棒
        distance = h_orig.dhash - h_noisy.dhash
        assert distance <= 5  # 轻微噪声应产生很小的 dhash 距离

    def test_fast_filter_finds_similar_pairs(self, all_images: list[Path]):
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(
            hash_size=8,
            hamming_threshold=5,
            hash_type="phash",
        ))
        hashes = engine.compute_hashes_parallel(all_images)
        candidates = engine.fast_filter(hashes)

        # 至少应找到 shapes_1 vs shapes_2 (完全相同)
        pair_names = {
            (c.path_a.name, c.path_b.name) for c in candidates
        }
        assert ("shapes_1.png", "shapes_2.png") in pair_names or \
               ("shapes_2.png", "shapes_1.png") in pair_names

    def test_full_run(self, all_images: list[Path]):
        from src.hash_engine import PerceptualHashEngine, HashEngineConfig

        engine = PerceptualHashEngine(HashEngineConfig(
            hash_size=8,
            hamming_threshold=10,
            refine_method="histogram",
        ))
        results = engine.run(all_images)

        # 应至少有一些匹配结果
        assert len(results) >= 1
        # 每个结果都应经过精细比对
        for r in results:
            assert r.is_refined
            assert 0 <= r.similarity_score <= 1

    def test_hash_cache(self, tmp_image_dir: Path):
        """验证哈希缓存有效"""
        from src.hash_engine import PerceptualHashEngine

        engine = PerceptualHashEngine()
        path = tmp_image_dir / "red.png"

        r1 = engine.compute_hash(path)
        r2 = engine.compute_hash(path)
        assert r1 is r2  # 应返回同一个对象


# ─── 测试: 精细比对方法 ───


class TestRefineMethods:

    def test_histogram_similarity_identical(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine

        img = Image.open(tmp_image_dir / "red.png").convert("RGB")
        score = PerceptualHashEngine._histogram_similarity(img, img)
        assert score > 0.99

    def test_histogram_similarity_different(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine

        img_r = Image.open(tmp_image_dir / "red.png").convert("RGB")
        img_b = Image.open(tmp_image_dir / "blue.png").convert("RGB")
        score = PerceptualHashEngine._histogram_similarity(img_r, img_b)
        assert score < 0.8

    def test_structural_similarity_identical(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine

        img = Image.open(tmp_image_dir / "red.png").convert("RGB")
        score = PerceptualHashEngine._structural_similarity(img, img)
        assert score > 0.99

    def test_pixel_similarity_identical(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine

        img = Image.open(tmp_image_dir / "red.png").convert("RGB")
        score = PerceptualHashEngine._pixel_similarity(img, img)
        assert score > 0.99

    def test_pixel_similarity_different(self, tmp_image_dir: Path):
        from src.hash_engine import PerceptualHashEngine

        img_r = Image.open(tmp_image_dir / "red.png").convert("RGB")
        img_b = Image.open(tmp_image_dir / "blue.png").convert("RGB")
        score = PerceptualHashEngine._pixel_similarity(img_r, img_b)
        assert score < 0.9


# ─── 测试: 特征向量引擎 ───


class TestVectorEngine:

    def test_extract_feature_shape(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec = engine.extract_feature(tmp_image_dir / "red.png")

        assert vec.ndim == 1
        # full: 192 (color) + 256 (texture) + 36 (edge) + 48 (spatial) = 532
        assert vec.shape[0] == 532
        # 归一化检查
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5

    def test_extract_feature_color_only(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="color",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec = engine.extract_feature(tmp_image_dir / "red.png")

        assert vec.ndim == 1
        assert vec.shape[0] == 192  # 3 channels × 64 bins
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5

    def test_extract_feature_texture_only(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="texture",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec = engine.extract_feature(tmp_image_dir / "shapes_1.png")

        assert vec.ndim == 1
        assert vec.shape[0] == 256  # LBP histogram
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5

    def test_extract_feature_edge_only(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="edge",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec = engine.extract_feature(tmp_image_dir / "shapes_1.png")

        assert vec.ndim == 1
        assert vec.shape[0] == 36  # edge direction histogram
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5

    def test_batch_extraction(self, all_images: list[Path], tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        records = engine.extract_features_batch(all_images)

        assert len(records) == len(all_images)
        for r in records:
            assert r.feature_vector.ndim == 1
            assert r.file_hash != ""

    def test_identical_images_high_similarity(self, tmp_image_dir: Path, tmp_path: Path):
        """完全相同的图片，余弦相似度应为 1.0"""
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec1 = engine.extract_feature(tmp_image_dir / "shapes_1.png")
        vec2 = engine.extract_feature(tmp_image_dir / "shapes_2.png")

        cos_sim, euc_dist = engine.compute_similarity(vec1, vec2)
        assert cos_sim > 0.999
        assert euc_dist < 0.05

    def test_different_images_lower_similarity(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec_red = engine.extract_feature(tmp_image_dir / "red.png")
        vec_shapes = engine.extract_feature(tmp_image_dir / "shapes_1.png")

        cos_sim, _ = engine.compute_similarity(vec_red, vec_shapes)
        assert cos_sim < 0.95

    def test_noisy_copy_high_similarity(self, tmp_image_dir: Path, tmp_path: Path):
        """轻微噪声的副本，特征向量相似度应很高"""
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        vec_orig = engine.extract_feature(tmp_image_dir / "gradient_h.png")
        vec_noisy = engine.extract_feature(tmp_image_dir / "gradient_h_noisy.png")

        cos_sim, _ = engine.compute_similarity(vec_orig, vec_noisy)
        assert cos_sim > 0.95

    def test_feature_cache(self, tmp_image_dir: Path, tmp_path: Path):
        """验证特征缓存：第二次批量提取应命中缓存"""
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        store_path = tmp_path / "test_store.pkl"
        config = VectorEngineConfig(
            feature_type="full",
            store_path=store_path,
        )
        engine = FeatureVectorEngine(config)
        paths = [tmp_image_dir / "red.png", tmp_image_dir / "blue.png"]

        # 第一次提取
        records1 = engine.extract_features_batch(paths)
        engine.save_store()

        # 创建新引擎实例，加载缓存
        engine2 = FeatureVectorEngine(config)
        records2 = engine2.extract_features_batch(paths)

        assert len(records2) == len(records1)
        # 验证特征向量一致（来自缓存）
        for r1, r2 in zip(
            sorted(records1, key=lambda r: str(r.path)),
            sorted(records2, key=lambda r: str(r.path)),
        ):
            np.testing.assert_array_almost_equal(r1.feature_vector, r2.feature_vector)

    def test_store_save_and_load(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        store_path = tmp_path / "test_store.pkl"
        config = VectorEngineConfig(
            feature_type="full",
            store_path=store_path,
        )
        engine = FeatureVectorEngine(config)
        engine.extract_features_batch([tmp_image_dir / "red.png"])
        engine.save_store()

        assert store_path.exists()

        engine2 = FeatureVectorEngine(config)
        assert len(engine2._store) == 1

    def test_clear_store(self, tmp_image_dir: Path, tmp_path: Path):
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        store_path = tmp_path / "test_store.pkl"
        config = VectorEngineConfig(store_path=store_path)
        engine = FeatureVectorEngine(config)
        engine.extract_features_batch([tmp_image_dir / "red.png"])
        engine.save_store()
        assert store_path.exists()

        engine.clear_store()
        assert not store_path.exists()
        assert len(engine._store) == 0

    def test_matrix_comparison(self, all_images: list[Path], tmp_path: Path):
        """测试矩阵加速比对"""
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            similarity_threshold=0.9,
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        records = engine.extract_features_batch(all_images)

        results = engine.compare_all_pairs(records)
        assert isinstance(results, list)

        # shapes_1 和 shapes_2 应在结果中
        pair_names = {
            (r.path_a.name, r.path_b.name) for r in results
        }
        assert ("shapes_1.png", "shapes_2.png") in pair_names or \
               ("shapes_2.png", "shapes_1.png") in pair_names

    def test_full_run(self, all_images: list[Path], tmp_path: Path):
        """测试完整流程"""
        from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

        config = VectorEngineConfig(
            feature_type="full",
            similarity_threshold=0.9,
            store_path=tmp_path / "test_store.pkl",
        )
        engine = FeatureVectorEngine(config)
        results = engine.run(all_images)

        assert isinstance(results, list)
        for r in results:
            assert r.cosine_similarity >= 0.9


# ─── 测试: 流水线 ───


class TestPipeline:

    def test_discover_images(self, tmp_image_dir: Path):
        from src.pipeline import SimilarityPipeline

        pipeline = SimilarityPipeline()
        images = pipeline.discover_images(tmp_image_dir)
        assert len(images) == 9  # 我们创建了 9 张图片

    def test_hash_only_mode(self, all_images: list[Path]):
        from src.pipeline import SimilarityPipeline, PipelineConfig
        from src.hash_engine import HashEngineConfig

        config = PipelineConfig(
            mode="hash_only",
            hash_config=HashEngineConfig(hash_size=8, hamming_threshold=10),
            final_threshold=0.5,
        )
        pipeline = SimilarityPipeline(config)
        results = pipeline.run(image_paths=all_images)

        assert isinstance(results, list)
        for r in results:
            assert r.method == "hash"

    def test_vector_only_mode(self, all_images: list[Path], tmp_path: Path):
        from src.pipeline import SimilarityPipeline, PipelineConfig
        from src.vector_engine import VectorEngineConfig

        config = PipelineConfig(
            mode="vector_only",
            vector_config=VectorEngineConfig(
                feature_type="full",
                similarity_threshold=0.9,
                store_path=tmp_path / "test_store.pkl",
            ),
            final_threshold=0.9,
        )
        pipeline = SimilarityPipeline(config)
        results = pipeline.run(image_paths=all_images)

        assert isinstance(results, list)
        for r in results:
            assert r.method == "vector"
            assert r.cosine_similarity is not None
            assert r.cosine_similarity >= 0.9

    def test_hybrid_mode(self, all_images: list[Path], tmp_path: Path):
        from src.pipeline import SimilarityPipeline, PipelineConfig
        from src.hash_engine import HashEngineConfig
        from src.vector_engine import VectorEngineConfig

        config = PipelineConfig(
            mode="hybrid",
            hash_config=HashEngineConfig(hash_size=8, hamming_threshold=15),
            vector_config=VectorEngineConfig(
                feature_type="full",
                similarity_threshold=0.8,
                store_path=tmp_path / "test_store.pkl",
            ),
            final_threshold=0.8,
        )
        pipeline = SimilarityPipeline(config)
        results = pipeline.run(image_paths=all_images)

        assert isinstance(results, list)
        for r in results:
            assert r.method == "hybrid"
            assert r.hash_distance is not None
            assert r.cosine_similarity is not None

    def test_print_results(self, all_images: list[Path], capsys):
        from src.pipeline import SimilarityPipeline, PipelineConfig
        from src.hash_engine import HashEngineConfig

        config = PipelineConfig(
            mode="hash_only",
            hash_config=HashEngineConfig(hash_size=8, hamming_threshold=10),
            final_threshold=0.5,
        )
        pipeline = SimilarityPipeline(config)
        results = pipeline.run(image_paths=all_images)
        pipeline.print_results(results)

        captured = capsys.readouterr()
        assert "相似图片检测结果" in captured.out or "未发现相似图片" in captured.out

    def test_empty_directory(self, tmp_path: Path):
        from src.pipeline import SimilarityPipeline

        pipeline = SimilarityPipeline()
        results = pipeline.run(directory=tmp_path)
        assert results == []

    def test_similarity_result_best_score(self):
        from src.pipeline import SimilarityResult

        r1 = SimilarityResult(
            path_a=Path("a.png"), path_b=Path("b.png"),
            cosine_similarity=0.95, method="vector"
        )
        assert r1.best_score == 0.95

        r2 = SimilarityResult(
            path_a=Path("a.png"), path_b=Path("b.png"),
            hash_distance=10, method="hash"
        )
        assert abs(r2.best_score - (1.0 - 10 / 256)) < 1e-6

        r3 = SimilarityResult(
            path_a=Path("a.png"), path_b=Path("b.png"),
            refined_score=0.88, method="hash"
        )
        assert r3.best_score == 0.88

    def test_no_error_with_missing_args(self):
        from src.pipeline import SimilarityPipeline

        pipeline = SimilarityPipeline()
        with pytest.raises(ValueError, match="必须提供"):
            pipeline.run()

    def test_single_image(self, tmp_image_dir: Path):
        """只有1张图时应返回空列表"""
        from src.pipeline import SimilarityPipeline

        pipeline = SimilarityPipeline()
        results = pipeline.run(image_paths=[tmp_image_dir / "red.png"])
        assert results == []


# ─── 测试: find_similar 便捷函数 ───


class TestFindSimilar:

    def test_find_similar_basic(self, tmp_image_dir: Path):
        """find_similar 基本调用"""
        from src import find_similar

        results = find_similar(tmp_image_dir, mode="vector_only", threshold=0.95)
        assert isinstance(results, list)
        # shapes_1 和 shapes_2 完全相同，应被检出
        pair_names = {
            (r.path_a.name, r.path_b.name) for r in results
        }
        assert ("shapes_1.png", "shapes_2.png") in pair_names or \
               ("shapes_2.png", "shapes_1.png") in pair_names

    def test_find_similar_hash_only(self, tmp_image_dir: Path):
        from src import find_similar

        results = find_similar(
            tmp_image_dir,
            mode="hash_only",
            threshold=0.5,
            hash_type="dhash",
            hash_threshold=10,
        )
        assert isinstance(results, list)

    def test_find_similar_hybrid(self, tmp_image_dir: Path):
        from src import find_similar

        results = find_similar(
            tmp_image_dir,
            mode="hybrid",
            threshold=0.8,
            hash_threshold=20,
        )
        assert isinstance(results, list)

    def test_find_similar_string_path(self, tmp_image_dir: Path):
        """支持字符串路径"""
        from src import find_similar

        results = find_similar(str(tmp_image_dir), mode="vector_only", threshold=0.99)
        assert isinstance(results, list)

    def test_find_similar_empty_dir(self, tmp_path: Path):
        from src import find_similar

        results = find_similar(tmp_path, mode="hash_only", threshold=0.5)
        assert results == []

    def test_find_similar_creates_cache(self, tmp_image_dir: Path):
        """find_similar 应在目录内创建缓存文件"""
        from src import find_similar

        cache_path = tmp_image_dir / ".image_sim_cache.pkl"
        assert not cache_path.exists()

        find_similar(tmp_image_dir, mode="vector_only", threshold=0.95)
        assert cache_path.exists()
