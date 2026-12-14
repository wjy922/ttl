# -*- coding: utf-8 -*-
"""抬头率 / 到课率统计。

口径（与项目大纲一致）：
    抬头率 = 抬头人数 / 到课总人数
    到课率 = 到课人数 / 应到人数

两种统计粒度：
    * 帧级（瞬时）：当前帧检测到的 up / no_up / unknown 数量。
    * 累计（去重）：视频/实时模式下按 ByteTrack 的 track_id 去重，
      同一个人的抬头状态用"多数投票"决定，避免逐帧闪烁。

抬头率同时给三个口径（unknown 不参与投票，但会拉宽区间）：
    head_up_rate       下界：unknown 全算未抬头
    head_up_rate_upper 上界：unknown 全算抬头
    head_up_rate_valid 可判定样本上的点估计；coverage 是可判定覆盖率
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class HeadUpStats:
    """累计统计器。"""

    expected: int = 60                      # 应到人数
    min_frames: int = 3                      # 轨迹至少命中多少帧才计入人数

    # 累计（按 track_id 去重）
    track_frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    track_votes: dict[int, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    track_last: dict[int, str] = field(default_factory=dict)
    label_flips: int = 0                     # 同一轨迹相邻两帧标签发生变化的次数

    # 帧级序列
    history: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------
    def update(self, labels: list[str], track_ids: list[int] | None, frame_index: int = 0) -> dict:
        """用一帧的检测结果更新统计，返回该帧的帧级统计。"""
        n_up = sum(1 for x in labels if x == "up")
        n_no_up = sum(1 for x in labels if x == "no_up")
        n_unknown = sum(1 for x in labels if x == "unknown")
        n_total = len(labels)

        if track_ids is not None:
            for lab, tid in zip(labels, track_ids):
                if tid is None or tid < 0:
                    continue
                tid = int(tid)
                self.track_frames[tid] += 1
                self.track_votes[tid][lab] += 1
                last = self.track_last.get(tid)
                if last is not None and last != lab:
                    self.label_flips += 1
                self.track_last[tid] = lab

        frame_stat = {
            "frame": frame_index,
            "total": n_total,
            "up": n_up,
            "no_up": n_no_up,
            "unknown": n_unknown,
            "head_up_rate": (n_up / n_total) if n_total else 0.0,
        }
        self.history.append(frame_stat)
        return frame_stat

    # ------------------------------------------------------------------
    def _valid_tracks(self) -> list[int]:
        """命中帧数达标的轨迹 id。"""
        return [tid for tid, n in self.track_frames.items() if n >= self.min_frames]

    def track_label(self, tid: int) -> str:
        """单个轨迹的最终标签（多数投票；unknown 不参与投票）。"""
        votes = self.track_votes.get(tid, {})
        up, no_up = votes.get("up", 0), votes.get("no_up", 0)
        if up == 0 and no_up == 0:
            return "unknown"
        return "up" if up >= no_up else "no_up"

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """汇总结果：累计去重口径 + 帧级平均口径。"""
        valid = self._valid_tracks()
        if valid:
            labels = [self.track_label(t) for t in valid]
            n_up = sum(1 for x in labels if x == "up")
            n_no_up = sum(1 for x in labels if x == "no_up")
            n_unknown = sum(1 for x in labels if x == "unknown")
            n_attend = len(valid)
        elif self.history:
            # 图片模式不做跟踪（没有 track_id），直接用最后一帧的检测结果
            last = self.history[-1]
            n_up, n_no_up, n_unknown = last["up"], last["no_up"], last["unknown"]
            n_attend = last["total"]
        else:
            n_up = n_no_up = n_unknown = n_attend = 0

        if self.history:
            avg_total = sum(f["total"] for f in self.history) / len(self.history)
            avg_up = sum(f["up"] for f in self.history) / len(self.history)
            avg_rate = sum(f["head_up_rate"] for f in self.history) / len(self.history)
        else:
            avg_total = avg_up = avg_rate = 0.0

        return {
            "expected": self.expected,
            "attend": n_attend,                              # 到课人数（去重）
            "attend_rate": (n_attend / self.expected) if self.expected else 0.0,
            "up": n_up,
            "no_up": n_no_up,
            "unknown": n_unknown,
            "head_up_rate": (n_up / n_attend) if n_attend else 0.0,          # 抬头率下界：unknown 全算未抬头
            "head_up_rate_upper": ((n_up + n_unknown) / n_attend) if n_attend else 0.0,   # 上界：unknown 全算抬头
            "coverage": ((n_up + n_no_up) / n_attend) if n_attend else 0.0,  # 可判定覆盖率
            "head_up_rate_valid": (n_up / (n_up + n_no_up)) if (n_up + n_no_up) else 0.0,   # 可判定样本上的点估计
            "label_flips": self.label_flips,                 # 逐帧标签翻转次数（时序平滑的量化指标）
            "frames": len(self.history),
            "frame_avg_total": avg_total,
            "frame_avg_up": avg_up,
            "frame_avg_head_up_rate": avg_rate,
        }

    def reset(self) -> None:
        """清空累计（切换视频/摄像头时调用）。"""
        self.track_frames.clear()
        self.track_votes.clear()
        self.track_last.clear()
        self.label_flips = 0
        self.history.clear()
