# -*- coding: utf-8 -*-
"""运控入口与模型入口共用的运行骨架：相对路径、日志、时限与安全停机。"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict

from .sim_adapter import MotrixSimAdapter, validate_submission_layout

# 比赛任务：从备货区抓取 4 盒药，放入 4 个指定收纳格。
# 名称与收纳格的对应关系以 2027-01-01 官方资产/公开基础场景为准，
# 资产发布后在此核对场景中的实际 body 命名，不要凭中文名猜测标识符。
MEDICINE_BOXES = ("退热贴", "999感冒灵", "感冒灵颗粒", "创可贴")
TIME_LIMIT_S = 180.0  # 每项限时 180 秒仿真时间


def submission_root() -> Path:
    """提交包根目录（本文件位于 <root>/src/）。所有路径以此为基准，
    禁止写本机绝对路径，保证解压到任意目录可运行。"""
    return Path(__file__).resolve().parents[1]


def build_parser(entry_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{entry_name} 比赛入口")
    parser.add_argument(
        "--scene",
        default="scene_mjcf/scene.xml",
        help="场景文件相对路径（默认 scene_mjcf/scene.xml）",
    )
    parser.add_argument(
        "--robot",
        choices=("g1", "gr3"),
        default="g1",
        help="机器人型号：g1=Galbot G1，gr3=傅利叶 GR-3（与 ZIP 命名一致）",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=TIME_LIMIT_S,
        help="仿真时间上限，单位秒（比赛每项 180 秒）",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="日志目录相对路径（默认 logs/，运行时自动创建）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查提交目录结构与场景文件存在性，不导入/启动仿真器",
    )
    return parser


def setup_logging(root: Path, log_dir: str, entry_name: str) -> logging.Logger:
    log_path = (root / log_dir).resolve()
    log_path.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"{entry_name}_{stamp}.log"

    logger = logging.getLogger(entry_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("日志文件: %s", log_file)
    return logger


def run_entry(
    entry_name: str,
    policy_factory: Callable[[Path, logging.Logger], Any],
    argv=None,
) -> int:
    """统一入口流程。

    policy_factory(root, logger) 返回策略对象，须提供
    ``act(snapshot) -> command | None``（返回 None 表示任务结束）。
    """
    root = submission_root()
    args = build_parser(entry_name).parse_args(argv)
    logger = setup_logging(root, args.log_dir, entry_name)
    scene_xml = (root / args.scene).resolve()

    layout = validate_submission_layout(root)
    missing = [name for name, ok in layout.items() if not ok]
    logger.info("提交结构检查: %s", json.dumps(layout, ensure_ascii=False))
    if args.dry_run:
        # v9: dry-run must FAIL on missing parts. v8 only warned and
        # returned 0, so packaging self-tests passed a fake-complete
        # submission (no scene.xml / empty weights) -- exactly the
        # failure dry-run exists to catch.
        if missing:
            logger.error("dry-run: 提交结构不完整，缺失: %s", missing)
            return 2
        if not scene_xml.is_file() or scene_xml.stat().st_size == 0:
            logger.error("dry-run: 场景文件不存在或为空: %s", scene_xml)
            return 2
        logger.info("dry-run: 提交结构完整")
        return 0
    if missing:
        logger.error("提交结构不完整，缺失: %s", missing)
        return 2
    if not scene_xml.is_file():
        logger.error("场景文件不存在: %s", scene_xml)
        return 2

    adapter = MotrixSimAdapter()
    stop_requested = {"flag": False}

    def _on_signal(signum, _frame):
        stop_requested["flag"] = True
        logger.warning("收到信号 %s，准备安全停机", signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass  # 非主线程等场景下忽略，靠时限与异常路径停机

    summary: Dict[str, Any] = {
        "entry": entry_name,
        "robot": args.robot,
        "scene": args.scene,
        "time_limit_s": args.time_limit,
        "finished": False,
        "reason": "",
    }
    try:
        policy = policy_factory(root, logger)
        adapter.load_scene(scene_xml, args.robot)
        while not stop_requested["flag"]:
            snapshot = adapter.snapshot()
            if snapshot.sim_time_s >= args.time_limit:
                summary["reason"] = "time_limit"
                logger.warning("达到仿真时间上限 %.1f 秒，停机", args.time_limit)
                break
            command = policy.act(snapshot)
            if command is None:
                summary["finished"] = True
                summary["reason"] = "policy_done"
                break
            adapter.apply_command(command)
            adapter.step()
        else:
            summary["reason"] = "signal"
    except NotImplementedError as exc:
        # 资产未发布/适配层未完成时给出明确原因，而不是堆栈噪声。
        summary["reason"] = "adapter_not_implemented"
        logger.error("%s", exc)
        return 3
    except Exception:
        summary["reason"] = "exception"
        logger.exception("运行异常，执行安全停机")
        return 1
    finally:
        try:
            adapter.stop()
        finally:
            summary_path = (root / args.log_dir / f"{entry_name}_summary.json").resolve()
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.info("运行摘要: %s", summary)
    return 0
