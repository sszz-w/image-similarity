"""
示例脚本：展示如何使用图片相似度匹配引擎

用法:
    python examples/demo.py [图片目录]

如果不提供目录，会自动生成测试图片进行演示。
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_demo_images(output_dir: Path) -> list[Path]:
    """生成演示用的测试图片集"""
    print("🎨 生成测试图片...")
    images = []

    # 1. 风景照模拟（渐变 + 噪声变体）
    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    # 天空渐变
    for y in range(256):
        arr[y, :, 0] = 100 + int(50 * y / 256)
        arr[y, :, 1] = 150 + int(80 * y / 256)
        arr[y, :, 2] = 200 + int(55 * y / 256)
    # 地面
    for y in range(256, 512):
        arr[y, :, 0] = 80 + int(40 * (y - 256) / 256)
        arr[y, :, 1] = 120 + int(30 * (y - 256) / 256)
        arr[y, :, 2] = 50
    landscape = Image.fromarray(arr)
    p = output_dir / "landscape_original.png"
    landscape.save(p)
    images.append(p)

    # 1b. 轻微裁剪的版本
    cropped = landscape.crop((10, 10, 502, 502)).resize((512, 512))
    p = output_dir / "landscape_cropped.png"
    cropped.save(p)
    images.append(p)

    # 1c. 加噪声
    rng = np.random.RandomState(42)
    noisy = np.clip(arr.astype(np.int16) + rng.randint(-8, 9, arr.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    p = output_dir / "landscape_noisy.png"
    Image.fromarray(noisy).save(p)
    images.append(p)

    # 1d. 模糊版本
    p = output_dir / "landscape_blurred.png"
    landscape.filter(ImageFilter.GaussianBlur(3)).save(p)
    images.append(p)

    # 2. 几何图案 A
    img_geo = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img_geo)
    draw.rectangle([50, 50, 200, 200], fill=(255, 0, 0))
    draw.ellipse([250, 100, 450, 300], fill=(0, 0, 255))
    draw.polygon([(256, 350), (150, 480), (362, 480)], fill=(0, 180, 0))
    p = output_dir / "geometric_a.png"
    img_geo.save(p)
    images.append(p)

    # 2b. 几何图案 A 的色彩调整版
    arr_geo = np.array(img_geo).astype(np.float64)
    arr_geo *= 0.9  # 稍微暗一点
    p = output_dir / "geometric_a_dark.png"
    Image.fromarray(arr_geo.astype(np.uint8)).save(p)
    images.append(p)

    # 3. 完全不同的图案 B
    img_diff = Image.new("RGB", (512, 512), (20, 20, 20))
    draw2 = ImageDraw.Draw(img_diff)
    for i in range(0, 512, 32):
        draw2.line([(i, 0), (0, i)], fill=(0, 255, 255), width=2)
        draw2.line([(512, i), (i, 512)], fill=(255, 255, 0), width=2)
    p = output_dir / "pattern_lines.png"
    img_diff.save(p)
    images.append(p)

    # 4. 另一个不同的图案 C
    img_dots = Image.new("RGB", (512, 512), (200, 200, 200))
    draw3 = ImageDraw.Draw(img_dots)
    rng2 = np.random.RandomState(77)
    for _ in range(100):
        x, y = rng2.randint(0, 512), rng2.randint(0, 512)
        r = rng2.randint(5, 20)
        color = tuple(rng2.randint(0, 256, 3).tolist())
        draw3.ellipse([x - r, y - r, x + r, y + r], fill=color)
    p = output_dir / "random_dots.png"
    img_dots.save(p)
    images.append(p)

    # 5. 复制一份完全相同的图
    import shutil
    src = output_dir / "random_dots.png"
    dst = output_dir / "random_dots_copy.png"
    shutil.copy2(src, dst)
    images.append(dst)

    print(f"  ✅ 生成了 {len(images)} 张测试图片\n")
    return images


def demo_hash_only(images: list[Path]):
    """演示方案一：哈希快速筛选"""
    from src.hash_engine import PerceptualHashEngine, HashEngineConfig

    print("\n" + "=" * 60)
    print("📋 方案一：感知哈希快速筛选 + 精细比对")
    print("=" * 60)

    config = HashEngineConfig(
        hash_size=16,
        hash_type="dhash",  # dhash 对噪声更鲁棒
        hamming_threshold=30,
        max_workers=8,
        refine_method="histogram",
    )

    engine = PerceptualHashEngine(config)
    start = time.time()
    results = engine.run(images)
    elapsed = time.time() - start

    print(f"\n📊 结果 ({len(results)} 对):")
    for i, r in enumerate(results[:10], 1):
        print(f"  #{i} {r.path_a.name} ↔ {r.path_b.name}")
        print(f"      汉明距离: {r.hamming_distance}, 精细评分: {r.similarity_score:.4f}")

    print(f"\n⏱️ 耗时: {elapsed:.3f}s")


def demo_vector_only(images: list[Path], store_path: Path):
    """演示方案二：特征向量存库"""
    from src.vector_engine import FeatureVectorEngine, VectorEngineConfig

    print("\n" + "=" * 60)
    print("📋 方案二：特征向量存库 + 向量距离计算")
    print("=" * 60)

    config = VectorEngineConfig(
        feature_type="full",
        similarity_threshold=0.85,
        max_workers=8,
        store_path=store_path,
    )

    engine = FeatureVectorEngine(config)
    start = time.time()
    results = engine.run(images)
    elapsed = time.time() - start

    print(f"\n📊 结果 ({len(results)} 对):")
    for i, r in enumerate(results[:10], 1):
        print(f"  #{i} {r.path_a.name} ↔ {r.path_b.name}")
        print(f"      余弦相似度: {r.cosine_similarity:.4f}, 欧氏距离: {r.euclidean_distance:.4f}")

    print(f"\n⏱️ 耗时: {elapsed:.3f}s")

    # 演示缓存效果
    print("\n🔄 第二次运行（利用缓存）...")
    engine2 = FeatureVectorEngine(config)
    start2 = time.time()
    results2 = engine2.run(images)
    elapsed2 = time.time() - start2
    print(f"⏱️ 缓存加速后耗时: {elapsed2:.3f}s (加速 {elapsed / max(elapsed2, 0.001):.1f}x)")


def demo_hybrid(images: list[Path], store_path: Path):
    """演示混合方案"""
    from src.pipeline import SimilarityPipeline, PipelineConfig
    from src.hash_engine import HashEngineConfig
    from src.vector_engine import VectorEngineConfig

    print("\n" + "=" * 60)
    print("📋 混合方案：哈希预筛 → 特征向量精细比对")
    print("=" * 60)

    config = PipelineConfig(
        mode="hybrid",
        hash_config=HashEngineConfig(
            hash_size=16,
            hash_type="dhash",
            hamming_threshold=30,
            max_workers=8,
        ),
        vector_config=VectorEngineConfig(
            feature_type="full",
            similarity_threshold=0.8,
            max_workers=8,
            store_path=store_path,
        ),
        final_threshold=0.8,
    )

    pipeline = SimilarityPipeline(config)
    start = time.time()
    results = pipeline.run(image_paths=images)
    elapsed = time.time() - start

    pipeline.print_results(results)
    print(f"\n⏱️ 混合方案总耗时: {elapsed:.3f}s")


def main():
    # 确定图片目录
    if len(sys.argv) > 1:
        img_dir = Path(sys.argv[1])
        if not img_dir.exists():
            print(f"❌ 目录不存在: {img_dir}")
            sys.exit(1)
        from src.pipeline import SimilarityPipeline
        pipeline = SimilarityPipeline()
        images = pipeline.discover_images(img_dir)
    else:
        img_dir = Path(tempfile.mkdtemp(prefix="image_sim_demo_"))
        images = generate_demo_images(img_dir)

    store_path = img_dir / "feature_store.pkl"

    print(f"📁 图片目录: {img_dir}")
    print(f"📸 图片数量: {len(images)}")
    print(f"📊 总对数: {len(images) * (len(images) - 1) // 2}")

    # 运行三种模式的演示
    demo_hash_only(images)
    demo_vector_only(images, store_path)
    demo_hybrid(images, store_path)

    print("\n" + "=" * 60)
    print("✅ 演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
