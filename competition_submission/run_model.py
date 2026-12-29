# -*- coding: utf-8 -*-
"""模型入口（60 分：4 盒药 x 15 分，3 个隐藏场景平均，每项限时 180 秒）。

模型必须参与抓取/转运/放置的决策或控制；仅识别定位则模型项 0 分。
权重放在 model/weights/，缺失时直接报错，禁止回退纯脚本。

用法（在提交包根目录下，路径全部相对）：
    python run_model.py --robot g1
    python run_model.py --robot g1 --dry-run   # 只检查目录结构

场景默认加载 scene_mjcf/scene.xml；日志写入 logs/；超时、异常或收到
SIGINT/SIGTERM 时执行安全停机。机器人型号须与 ZIP 命名中的型号一致
（g1=Galbot G1，gr3=傅利叶 GR-3，二选一）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.model_policy import ModelPolicy
from src.task_common import run_entry


def main() -> int:
    return run_entry(
        "run_model",
        lambda root, logger: ModelPolicy(root, logger),
    )


if __name__ == "__main__":
    raise SystemExit(main())
