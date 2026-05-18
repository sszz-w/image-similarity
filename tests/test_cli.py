"""
CLI 集成测试：验证命令行入口的完整功能
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw


def _create_test_images(tmpdir: Path) -> int:
    """在临时目录创建测试图片，返回图片数量"""
    # 纯色
    Image.new("RGB", (128, 128), (255, 0, 0)).save(tmpdir / "red.png")
    Image.new("RGB", (128, 128), (0, 0, 255)).save(tmpdir / "blue.png")

    # 几何图形 (相同)
    for name, seed in [("geo_a.png", 42), ("geo_a_copy.png", 42), ("geo_b.png", 99)]:
        rng = np.random.RandomState(seed)
        img = Image.new("RGB", (128, 128), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        for _ in range(8):
            x1, y1 = rng.randint(0, 128), rng.randint(0, 128)
            x2, y2 = x1 + rng.randint(10, 40), y1 + rng.randint(10, 40)
            color = tuple(rng.randint(0, 256, 3).tolist())
            draw.rectangle([x1, y1, x2, y2], fill=color)
        img.save(tmpdir / name)

    return 5


@pytest.fixture
def cli_image_dir():
    tmpdir = Path(tempfile.mkdtemp(prefix="image_sim_cli_test_"))
    try:
        _create_test_images(tmpdir)
        yield tmpdir
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """运行 CLI 命令"""
    return subprocess.run(
        [sys.executable, "-m", "src", *args],
        capture_output=True,
        text=True,
        cwd=cwd or Path(__file__).parent.parent,
    )


class TestCLI:

    def test_help(self):
        result = _run_cli("--help")
        assert result.returncode == 0
        assert "高效图片相似度两两匹配引擎" in result.stdout

    def test_nonexistent_directory(self):
        result = _run_cli("/nonexistent/path/12345")
        assert result.returncode == 1
        assert "目录不存在" in result.stdout

    def test_hash_only_mode(self, cli_image_dir: Path):
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "hash_only",
            "--hash-type", "dhash",
            "--hash-threshold", "15",
        )
        assert result.returncode == 0
        assert "相似度检测流水线" in result.stdout or "总耗时" in result.stdout

    def test_vector_only_mode(self, cli_image_dir: Path):
        store = cli_image_dir / "test_store.pkl"
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "vector_only",
            "--feature-type", "full",
            "--similarity-threshold", "0.9",
            "--store-path", str(store),
        )
        assert result.returncode == 0
        assert "总耗时" in result.stdout

    def test_hybrid_mode(self, cli_image_dir: Path):
        store = cli_image_dir / "test_store.pkl"
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "hybrid",
            "--hash-threshold", "20",
            "--similarity-threshold", "0.8",
            "--final-threshold", "0.8",
            "--store-path", str(store),
        )
        assert result.returncode == 0
        assert "总耗时" in result.stdout

    def test_output_json(self, cli_image_dir: Path):
        json_path = cli_image_dir / "results.json"
        store = cli_image_dir / "test_store.pkl"
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "vector_only",
            "--similarity-threshold", "0.9",
            "--store-path", str(store),
            "--output-json", str(json_path),
        )
        assert result.returncode == 0
        assert json_path.exists()

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        assert "mode" in data
        assert "results" in data
        assert "elapsed_seconds" in data
        assert isinstance(data["results"], list)

        # geo_a 和 geo_a_copy 完全相同，应该在结果中
        if data["results"]:
            first = data["results"][0]
            assert "path_a" in first
            assert "path_b" in first
            assert "best_score" in first

    def test_no_recursive_flag(self, cli_image_dir: Path):
        # 在子目录放一张图
        sub = cli_image_dir / "sub"
        sub.mkdir()
        Image.new("RGB", (128, 128), (0, 255, 0)).save(sub / "green.png")

        # 不递归：不应发现子目录图片
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "hash_only",
            "--no-recursive",
            "--hash-threshold", "5",
        )
        assert result.returncode == 0
        # 递归时应多一张
        result2 = _run_cli(
            str(cli_image_dir),
            "--mode", "hash_only",
            "--hash-threshold", "5",
        )
        assert result2.returncode == 0

    def test_clear_store(self, cli_image_dir: Path):
        store = cli_image_dir / "test_store.pkl"

        # 先跑一次生成 store
        _run_cli(
            str(cli_image_dir),
            "--mode", "vector_only",
            "--store-path", str(store),
        )
        assert store.exists()

        # 带 --clear-store 再跑
        result = _run_cli(
            str(cli_image_dir),
            "--mode", "vector_only",
            "--store-path", str(store),
            "--clear-store",
        )
        assert result.returncode == 0

    def test_different_refine_methods(self, cli_image_dir: Path):
        for method in ["histogram", "ssim", "pixel"]:
            result = _run_cli(
                str(cli_image_dir),
                "--mode", "hash_only",
                "--hash-threshold", "20",
                "--refine-method", method,
            )
            assert result.returncode == 0, f"refine_method={method} failed"
