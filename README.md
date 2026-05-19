# image-sim

高效图片相似度两两匹配引擎。支持大规模图片集的快速相似度检测，内部并行处理多对文件。

## 方案概述

### 方案一：感知哈希快速筛选 + 精细比对

使用 pHash/dHash/aHash 对所有图片计算感知哈希值，通过汉明距离快速筛选出可能相似的图片对，只对哈希距离接近的候选对再做精细比对。

**流程：**

1. 线程池并行计算所有图片的感知哈希（pHash/dHash/aHash）
2. 两两比对汉明距离，筛选低于阈值的候选对
3. 对候选对并行执行精细比对（直方图余弦相似度 / 简化 SSIM / 像素级 MSE）

**特点：**
- 速度极快，适合大规模初筛
- 哈希计算吞吐量 ~700 img/s，筛选吞吐量 ~300K pairs/s
- dHash 对噪声、模糊、轻微裁剪鲁棒

### 方案二：特征向量存库 + 向量距离计算

提取图片的多维特征向量（532维）存入本地库，比对时直接用特征向量计算余弦距离，省去重复的图片提取和编码开销。

**特征维度构成：**
- 颜色直方图特征：3通道 x 64bins = 192维
- 纹理特征（简化版 LBP）：256维
- 边缘方向直方图：36维
- 空间颜色分布（4x4网格）：48维

**流程：**

1. 线程池并行提取所有图片的特征向量（带 MD5 缓存检测）
2. 矩阵加速计算所有对的余弦相似度（`features @ features.T`）
3. 筛选超过阈值的结果

**特点：**
- 精度高，能区分颜色/纹理/结构差异
- 特征库持久化缓存，第二次运行加速约 15x
- 矩阵运算高效处理大规模比对

### 混合方案（推荐）

哈希预筛减少候选对数量 → 特征向量精细比对确认相似度。兼顾速度和精度。

## 部署与启动

### 环境要求

- Python >= 3.10
- 操作系统：macOS / Linux / Windows

### 安装

```bash
# 克隆项目
git clone <repo-url>
cd image-sim

# 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -e .

# 安装开发依赖（可选，用于运行测试）
pip install -e ".[dev]"
```

### 命令行使用

```bash
# 默认混合模式扫描目录
python -m src ./photos

# 仅哈希快速筛选
python -m src ./photos --mode hash_only --hash-type dhash --hash-threshold 20

# 仅特征向量比对
python -m src ./photos --mode vector_only --similarity-threshold 0.9

# 混合模式 + 导出 JSON 结果
python -m src ./photos --mode hybrid --final-threshold 0.85 --output-json results.json

# 指定并行线程数和精细比对方法
python -m src ./photos --workers 16 --refine-method ssim

# 清空特征缓存后重新计算
python -m src ./photos --clear-store
```

### CLI 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `directory` | (必填) | 图片目录路径 |
| `--mode` | hybrid | 检测模式：hash_only / vector_only / hybrid |
| `--hash-type` | phash | 哈希算法：phash / dhash / ahash / all |
| `--hash-threshold` | 10 | 汉明距离阈值，低于此值进入精细比对 |
| `--feature-type` | full | 特征类型：full / color / texture / edge |
| `--similarity-threshold` | 0.85 | 余弦相似度阈值 |
| `--final-threshold` | 0.8 | 最终输出阈值 |
| `--workers` | 8 | 并行线程数 |
| `--resize-to` | 256 | 图片统一缩放尺寸 |
| `--no-recursive` | false | 不递归搜索子目录 |
| `--store-path` | ./feature_store.pkl | 特征库存储路径 |
| `--refine-method` | histogram | 精细比对方法：histogram / ssim / pixel |
| `--clear-store` | false | 清空特征库后重新计算 |
| `--output-json` | (无) | 将结果导出为 JSON 文件 |

### Python API 使用

```python
from src import find_similar

# 一行调用（推荐）
results = find_similar("./photos", mode="hybrid", threshold=0.85)

for r in results:
    print(f"{r.path_a.name} ↔ {r.path_b.name}: {r.best_score:.4f}")
```

**`find_similar()` 参数：**

```python
find_similar(
    directory,              # 图片目录路径（str 或 Path）
    mode="hybrid",          # 检测模式
    threshold=0.8,          # 相似度阈值 (0~1)
    hash_type="dhash",      # 哈希算法类型
    hash_threshold=20,      # 汉明距离阈值
    feature_type="full",    # 特征提取类型
    workers=8,              # 并行线程数
    recursive=True,         # 是否递归搜索子目录
)
```

**高级用法（自定义配置）：**

```python
from src import (
    SimilarityPipeline,
    PipelineConfig,
    HashEngineConfig,
    VectorEngineConfig,
)

config = PipelineConfig(
    mode="hybrid",
    hash_config=HashEngineConfig(
        hash_size=16,
        hash_type="dhash",
        hamming_threshold=25,
        max_workers=16,
        refine_method="ssim",
    ),
    vector_config=VectorEngineConfig(
        feature_type="full",
        similarity_threshold=0.9,
        max_workers=16,
        store_path="./my_cache.pkl",
    ),
    final_threshold=0.85,
)

pipeline = SimilarityPipeline(config)
results = pipeline.run(directory="./photos")
pipeline.print_results(results)
```

### 运行测试

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

### 运行演示

```bash
# 自动生成测试图片并演示三种模式
python examples/demo.py

# 对指定目录运行演示
python examples/demo.py ./my_photos
```

### 运行性能基准测试

```bash
# 默认测试 10/30/60/100 张图片
python examples/benchmark.py

# 自定义测试规模
python examples/benchmark.py --sizes 50,200,500
```

## 项目结构

```
image-sim/
├── pyproject.toml          # 项目配置与依赖
├── src/
│   ├── __init__.py         # 公共 API + find_similar() 便捷函数
│   ├── __main__.py         # python -m src 入口
│   ├── cli.py              # 命令行入口
│   ├── hash_engine.py      # 方案一：感知哈希引擎
│   ├── vector_engine.py    # 方案二：特征向量引擎
│   ├── pipeline.py         # 统一流水线调度器
│   └── py.typed            # 类型检查标记
├── tests/
│   ├── test_engines.py     # 单元测试（41 个）
│   └── test_cli.py         # CLI 集成测试（9 个）
└── examples/
    ├── demo.py             # 端到端演示脚本
    └── benchmark.py        # 性能基准测试
```

## 支持的图片格式

jpg, jpeg, png, bmp, gif, tiff, webp

## 性能参考

| 图片数 | 总对数 | 哈希模式 | 向量模式(冷) | 向量模式(热) | 混合模式 |
|--------|--------|----------|-------------|-------------|----------|
| 11 | 55 | 0.27s | 0.09s | 0.007s | 0.02s |
| 33 | 528 | 0.05s | 0.27s | 0.017s | 0.06s |

- 特征缓存加速约 15x
- 哈希筛选吞吐量 ~300K pairs/s
- 特征提取吞吐量 ~125 img/s（冷）/ ~2000 img/s（热缓存）
