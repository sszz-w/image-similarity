"""
性能基准测试脚本

测量不同规模图片集在三种模式下的耗时，评估：
- 哈希计算吞吐量
- 特征提取吞吐量
- 两两比对吞吐量
- 缓存加速效果

用法:
    python examples/benchmark.py [--sizes 10,50,100,200]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def generate_images(output_dir: Path, count: int) -> list[Path]:
    """生成指定数量的随机测试图片"""
    paths: list[Path] = []
    rng = np.random.RandomState(42)

    for i in range(count):
        img = Image.new("RGB", (256, 256))
        arr = rng.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

        # 添加一些结构化内容
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(3, 10)):
            x1 = rng.randint(0, 200)
            y1 = rng.randint(0, 200)
            x2 = x1 + rng.randint(20, 56)
            y2 = y1 + rng.randint(20, 56)
            color = tuple(rng.randint(0, 256, 3).tolist())
            draw.rectangle([x1, y1, x2, y2], fill=color)

        path = output_dir / f"img_{i:04d}.png"
        img.save(path)
        paths.append(path)

    # 添加一些"相似"图片 (前10%图片的轻微变体)
    similar_count = max(1, count // 10)
    for i in range(similar_count):
        src = Image.open(paths[i])
        arr = np.array(src, dtype=np.int16)
        noise = rng.randint(-5, 6, arr.shape, dtype=np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        path = output_dir / f"img_{i:04d}_similar.png"
        Image.fromarray(arr).save(path)
        paths.append(path)

    return paths


def benchmark_hash_engine(images: list[Path]) -> dict:
    """基准测试：哈希引擎"""
    from src.hash_engine import PerceptualHashEngine, HashEngineConfig

    config = HashEngineConfig(
        hash_size=16,
        hash_type="dhash",
        hamming_threshold=20,
        max_workers=8,
        refine_method="histogram",
    )
    engine = PerceptualHashEngine(config)

    # 哈希计算
    t0 = time.perf_counter()
    hashes = engine.compute_hashes_parallel(images)
    t_hash = time.perf_counter() - t0

    # 快速筛选
    t0 = time.perf_counter()
    candidates = engine.fast_filter(hashes)
    t_filter = time.perf_counter() - t0

    # 精细比对
    t0 = time.perf_counter()
    if candidates:
        refined = engine.refine_parallel(candidates)
    else:
        refined = []
    t_refine = time.perf_counter() - t0

    total = t_hash + t_filter + t_refine
    return {
        "mode": "hash_only",
        "images": len(images),
        "pairs": len(images) * (len(images) - 1) // 2,
        "hash_time": round(t_hash, 4),
        "filter_time": round(t_filter, 4),
        "refine_time": round(t_refine, 4),
        "total_time": round(total, 4),
        "candidates": len(candidates),
        "refined": len(refined),
        "hash_throughput": round(len(images) / max(t_hash, 1e-6), 1),
        "pairs_per_sec": round(
            len(images) * (len(images) - 1) // 2 / max(t_filter, 1e-6), 1
        ),
    }


def benchmark_vector_engine(images: list[Path], store_path: Path) -> dict:
    """基准测试：特征向量引擎"""
    from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

    config = VectorEngineConfig(
        feature_type="full",
        similarity_threshold=0.9,
        max_workers=8,
        store_path=store_path,
    )

    # 清空缓存，冷启动
    if store_path.exists():
        store_path.unlink()

    engine = FeatureVectorEngine(config)

    # 特征提取（冷启动）
    t0 = time.perf_counter()
    records = engine.extract_features_batch(images)
    t_extract_cold = time.perf_counter() - t0
    engine.save_store()

    # 向量比对
    t0 = time.perf_counter()
    results = engine.compare_all_pairs(records)
    t_compare = time.perf_counter() - t0

    # 特征提取（热缓存）
    engine2 = FeatureVectorEngine(config)
    t0 = time.perf_counter()
    records2 = engine2.extract_features_batch(images)
    t_extract_hot = time.perf_counter() - t0

    total_cold = t_extract_cold + t_compare
    total_hot = t_extract_hot + t_compare

    return {
        "mode": "vector_only",
        "images": len(images),
        "pairs": len(images) * (len(images) - 1) // 2,
        "extract_cold": round(t_extract_cold, 4),
        "extract_hot": round(t_extract_hot, 4),
        "compare_time": round(t_compare, 4),
        "total_cold": round(total_cold, 4),
        "total_hot": round(total_hot, 4),
        "matches": len(results),
        "extract_throughput_cold": round(len(images) / max(t_extract_cold, 1e-6), 1),
        "extract_throughput_hot": round(len(images) / max(t_extract_hot, 1e-6), 1),
        "cache_speedup": round(t_extract_cold / max(t_extract_hot, 1e-6), 1),
        "feature_dim": records[0].feature_vector.shape[0] if records else 0,
    }


def benchmark_hybrid(images: list[Path], store_path: Path) -> dict:
    """基准测试：混合模式"""
    from src.pipeline import SimilarityPipeline, PipelineConfig
    from src.hash_engine import HashEngineConfig
    from src.vector_engine import VectorEngineConfig

    config = PipelineConfig(
        mode="hybrid",
        hash_config=HashEngineConfig(
            hash_size=16,
            hash_type="dhash",
            hamming_threshold=20,
            max_workers=8,
        ),
        vector_config=VectorEngineConfig(
            feature_type="full",
            similarity_threshold=0.85,
            max_workers=8,
            store_path=store_path,
        ),
        final_threshold=0.8,
    )

    pipeline = SimilarityPipeline(config)

    t0 = time.perf_counter()
    results = pipeline.run(image_paths=images)
    total = time.perf_counter() - t0

    return {
        "mode": "hybrid",
        "images": len(images),
        "pairs": len(images) * (len(images) - 1) // 2,
        "total_time": round(total, 4),
        "matches": len(results),
    }


def print_report(results: list[dict]):
    """打印基准测试报告"""
    print("\n" + "=" * 80)
    print("📊 性能基准测试报告")
    print("=" * 80)

    # 按规模分组
    sizes = sorted(set(r["images"] for r in results))

    for size in sizes:
        subset = [r for r in results if r["images"] == size]
        pairs = size * (size - 1) // 2
        print(f"\n{'─'*80}")
        print(f"📸 图片数: {size}  |  总对数: {pairs}")
        print(f"{'─'*80}")

        for r in subset:
            mode = r["mode"]
            if mode == "hash_only":
                print(f"\n  🔹 哈希模式:")
                print(f"     哈希计算: {r['hash_time']:.4f}s  ({r['hash_throughput']:.0f} img/s)")
                print(f"     快速筛选: {r['filter_time']:.4f}s  ({r['pairs_per_sec']:.0f} pairs/s)")
                print(f"     精细比对: {r['refine_time']:.4f}s  (候选: {r['candidates']})")
                print(f"     总计: {r['total_time']:.4f}s")

            elif mode == "vector_only":
                print(f"\n  🔸 向量模式 (特征维度: {r['feature_dim']}):")
                print(f"     冷提取: {r['extract_cold']:.4f}s  ({r['extract_throughput_cold']:.0f} img/s)")
                print(f"     热提取: {r['extract_hot']:.4f}s  ({r['extract_throughput_hot']:.0f} img/s)")
                print(f"     缓存加速: {r['cache_speedup']:.1f}x")
                print(f"     向量比对: {r['compare_time']:.4f}s")
                print(f"     总计 (冷): {r['total_cold']:.4f}s  |  (热): {r['total_hot']:.4f}s")

            elif mode == "hybrid":
                print(f"\n  🔶 混合模式:")
                print(f"     总计: {r['total_time']:.4f}s  (匹配: {r['matches']})")

    print(f"\n{'='*80}")


def main():
    parser = argparse.ArgumentParser(description="图片相似度引擎性能基准测试")
    parser.add_argument(
        "--sizes",
        default="10,30,60,100",
        help="测试规模列表，逗号分隔 (默认: 10,30,60,100)",
    )
    args = parser.parse_args()

    sizes = [int(s.strip()) for s in args.sizes.split(",")]
    all_results: list[dict] = []

    tmpdir = Path(tempfile.mkdtemp(prefix="image_sim_bench_"))
    print(f"📁 临时目录: {tmpdir}")

    for size in sizes:
        print(f"\n{'='*80}")
        print(f"🔄 基准测试: {size} 张图片")
        print(f"{'='*80}")

        img_dir = tmpdir / f"size_{size}"
        img_dir.mkdir(exist_ok=True)
        images = generate_images(img_dir, size)
        print(f"  生成图片: {len(images)} 张 (含 {len(images) - size} 张相似变体)")

        store_path = img_dir / "feature_store.pkl"

        # 哈希模式
        print(f"\n  ⏳ 测试哈希模式...")
        r1 = benchmark_hash_engine(images)
        all_results.append(r1)

        # 向量模式
        print(f"  ⏳ 测试向量模式...")
        r2 = benchmark_vector_engine(images, store_path)
        all_results.append(r2)

        # 混合模式
        print(f"  ⏳ 测试混合模式...")
        r3 = benchmark_hybrid(images, store_path)
        all_results.append(r3)

    print_report(all_results)

    # 清理
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
