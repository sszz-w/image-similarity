"""
命令行入口

用法:
    image-sim <directory> [options]
    python -m src.cli <directory> [options]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .hash_engine import HashEngineConfig
from .vector_engine import VectorEngineConfig
from .pipeline import PipelineConfig, SimilarityPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="image-sim",
        description="高效图片相似度两两匹配引擎",
    )

    parser.add_argument(
        "directory",
        type=Path,
        help="图片目录路径",
    )
    parser.add_argument(
        "--mode",
        choices=["hash_only", "vector_only", "hybrid"],
        default="hybrid",
        help="检测模式 (默认: hybrid)",
    )
    parser.add_argument(
        "--hash-type",
        choices=["phash", "dhash", "ahash", "all"],
        default="phash",
        help="哈希算法类型 (默认: phash)",
    )
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=10,
        help="汉明距离阈值 (默认: 10)",
    )
    parser.add_argument(
        "--feature-type",
        choices=["full", "color", "texture", "edge"],
        default="full",
        help="特征类型 (默认: full)",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.85,
        help="余弦相似度阈值 (默认: 0.85)",
    )
    parser.add_argument(
        "--final-threshold",
        type=float,
        default=0.8,
        help="最终输出阈值 (默认: 0.8)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="并行线程数 (默认: 8)",
    )
    parser.add_argument(
        "--resize-to",
        type=int,
        default=256,
        help="图片缩放尺寸 (默认: 256)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="不递归搜索子目录",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=Path("./feature_store.pkl"),
        help="特征库存储路径 (默认: ./feature_store.pkl)",
    )
    parser.add_argument(
        "--refine-method",
        choices=["histogram", "ssim", "pixel"],
        default="histogram",
        help="精细比对方法 (默认: histogram)",
    )
    parser.add_argument(
        "--clear-store",
        action="store_true",
        help="清空特征库后重新计算",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="将结果导出为 JSON 文件",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # 验证目录
    if not args.directory.exists():
        print(f"❌ 目录不存在: {args.directory}")
        sys.exit(1)

    # 构建配置
    hash_config = HashEngineConfig(
        hash_type=args.hash_type,
        hamming_threshold=args.hash_threshold,
        max_workers=args.workers,
        refine_method=args.refine_method,
    )

    vector_config = VectorEngineConfig(
        feature_type=args.feature_type,
        similarity_threshold=args.similarity_threshold,
        max_workers=args.workers,
        resize_to=args.resize_to,
        store_path=args.store_path,
    )

    pipeline_config = PipelineConfig(
        mode=args.mode,
        hash_config=hash_config,
        vector_config=vector_config,
        final_threshold=args.final_threshold,
    )

    # 初始化流水线
    pipeline = SimilarityPipeline(pipeline_config)

    # 清空特征库
    if args.clear_store and args.store_path.exists():
        pipeline.vector_engine.clear_store()

    # 执行
    start_time = time.time()
    results = pipeline.run(
        directory=args.directory,
        recursive=not args.no_recursive,
    )
    elapsed = time.time() - start_time

    # 打印结果
    pipeline.print_results(results)
    print(f"\n⏱️ 总耗时: {elapsed:.2f} 秒")

    # 导出 JSON
    if args.output_json:
        export_data = {
            "mode": args.mode,
            "total_images": len(pipeline.discover_images(args.directory, not args.no_recursive)),
            "elapsed_seconds": round(elapsed, 3),
            "results": [
                {
                    "path_a": str(r.path_a),
                    "path_b": str(r.path_b),
                    "hash_distance": r.hash_distance,
                    "cosine_similarity": round(r.cosine_similarity, 6) if r.cosine_similarity is not None else None,
                    "euclidean_distance": round(r.euclidean_distance, 6) if r.euclidean_distance is not None else None,
                    "refined_score": round(r.refined_score, 6) if r.refined_score is not None else None,
                    "best_score": round(r.best_score, 6),
                    "method": r.method,
                }
                for r in results
            ],
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        print(f"\n📄 结果已导出: {args.output_json}")


if __name__ == "__main__":
    main()
