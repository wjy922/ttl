# -*- coding: utf-8 -*-
"""两次评估结果的配对比较：差值的 bootstrap 置信区间 + Wilcoxon 符号秩检验。

为什么必须配对：
    两次评估跑的是同一批测试图，逐图误差是成对数据。
    分别看两个 MAE 各自的置信区间会高估重叠，只有配对差值才能回答
    "新配置是否真的更好、好了多少"。

输入是 src.evaluate --dump-per-image 导出的两份 CSV，按 image 对齐后比较
count_abs_err（人数绝对误差）与 rate_abs_err（抬头率绝对误差），
并按人数密度分桶各算一遍。

用法：
    python -m src.tools.compare_runs --a outputs/eval/base_per_image.csv \
        --b outputs/eval/tile2_per_image.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.config import EVAL_BOOTSTRAP, EVAL_SEED, OUTPUTS_DIR

METRICS = {"count_abs_err": "人数绝对误差", "rate_abs_err": "抬头率绝对误差"}


def load(path: Path) -> dict[str, dict]:
    """读 per_image.csv，返回 {image: row}。"""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    """b 相对 a 的差值统计：均值、bootstrap 95% CI、Wilcoxon 符号秩检验 p 值。"""
    d = b - a
    samples = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[samples].mean(1), [2.5, 97.5])
    p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
    return {
        "n": int(len(d)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(d.mean()),
        "ci": [float(lo), float(hi)],
        "p_wilcoxon": p,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="两次评估结果的配对比较")
    parser.add_argument("--a", required=True, help="基线 per_image.csv")
    parser.add_argument("--b", required=True, help="对比 per_image.csv")
    parser.add_argument("--boot", type=int, default=EVAL_BOOTSTRAP, help="bootstrap 重采样次数")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="随机种子")
    args = parser.parse_args()

    a_rows, b_rows = load(Path(args.a)), load(Path(args.b))
    images = sorted(set(a_rows) & set(b_rows))
    if not images:
        raise SystemExit("两份 CSV 没有共同的 image")
    unpaired = len(set(a_rows) ^ set(b_rows))
    rng = np.random.default_rng(args.seed)

    report: dict = {"a": args.a, "b": args.b, "n_paired": len(images),
                    "n_unpaired": unpaired, "groups": {}}
    for group in ["全部", "高", "中", "低"]:
        subset = [im for im in images if group == "全部" or a_rows[im].get("density") == group]
        if not subset:
            continue
        entry = {}
        for col, name in METRICS.items():
            if col not in a_rows[images[0]] or col not in b_rows[images[0]]:
                continue
            a = np.array([float(a_rows[im][col]) for im in subset])
            b = np.array([float(b_rows[im][col]) for im in subset])
            entry[name] = paired_stats(a, b, rng, args.boot)
        report["groups"]["全部" if group == "全部" else f"密度-{group}"] = entry

    print(f"配对样本 {len(images)} 张（未配对 {unpaired} 张）；差值 = B - A，负数表示 B 更好")
    print(f"{'分组':10s} {'指标':12s} {'A均值':>8s} {'B均值':>8s} {'差值':>8s} {'95%CI':>20s} {'p':>8s}")
    for group, entry in report["groups"].items():
        for name, s in entry.items():
            print(f"{group:10s} {name:12s} {s['mean_a']:8.3f} {s['mean_b']:8.3f} {s['mean_diff']:8.3f} "
                  f"[{s['ci'][0]:7.3f},{s['ci'][1]:7.3f}] {s['p_wilcoxon']:8.4f}")

    out = OUTPUTS_DIR / "eval" / f"compare_{Path(args.a).stem}_vs_{Path(args.b).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入：{out}")


if __name__ == "__main__":
    main()
