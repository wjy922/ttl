# -*- coding: utf-8 -*-
"""全局配置：路径、类别定义、抬头判定阈值、模型与推理参数。

所有脚本（数据转换 / 训练 / 推理 / 网页）都从这里读取配置，
需要调整口径时只改这一个文件即可。
"""
from pathlib import Path

# --------------------------------------------------------------------------
# 1. 路径
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # 工程根目录

RAW_ROOT = ROOT / "datasets" / "raw" / "SCUT_HEAD_Part_A"   # 原始 VOC 数据集
YOLO_HEAD_ROOT = ROOT / "datasets" / "yolo_head"            # 单类头部检测数据集
YOLO_UPDOWN_ROOT = ROOT / "datasets" / "yolo_updown"        # 两类 up/no_up 数据集

WEIGHTS_DIR = ROOT / "weights"                      # 预训练与训练产出权重
RUNS_DIR = ROOT / "runs"                            # 训练过程输出
OUTPUTS_DIR = ROOT / "outputs"                      # 推理结果输出
REVIEW_DIR = ROOT / "outputs" / "review"            # 伪标签人工复核清单

REP6D_DIR = ROOT / "third_party" / "6DRepNet"       # 6DRepNet 源码
REP6D_WEIGHT = WEIGHTS_DIR / "6DRepNet_300W_LP_AFLW2000.pth"

# 训练产出权重（推理默认加载）
HEAD_WEIGHT = WEIGHTS_DIR / "head_yolo11n.pt"       # 单类头部检测
UPDOWN_WEIGHT = WEIGHTS_DIR / "updown_yolo11n.pt"   # 两类抬头/未抬头
PRETRAINED = WEIGHTS_DIR / "yolo11n.pt"             # COCO 预训练

# --------------------------------------------------------------------------
# 2. 类别
# --------------------------------------------------------------------------
HEAD_CLASSES = ["head"]                    # SCUT_HEAD 只有 person(头部) 一类
UPDOWN_CLASSES = ["up", "no_up"]           # 0=up(抬头) 1=no_up(未抬头)

# --------------------------------------------------------------------------
# 3. 抬头判定口径（6DRepNet 头部姿态分支使用）
# --------------------------------------------------------------------------
# 6DRepNet 输出欧拉角 pitch(俯仰) / yaw(偏航) / roll(滚转)，单位：度。
# 记 pitch_down 为"低头"方向的正值（符号在 calibrate 时已标定）。
#   up  :  pitch_down <= PITCH_DOWN_MAX  且  |yaw| <= YAW_MAX  且  |roll| <= ROLL_MAX
#   no_up: 低头 / 左右扭头 / 严重歪头
PITCH_DOWN_MAX = 20.0      # 低头俯仰角阈值（度）
YAW_MAX = 45.0             # 扭头偏航角阈值（度）
ROLL_MAX = 45.0            # 歪头滚转角阈值（度）

# 6DRepNet 输出的 pitch 符号与"低头为正"的约定可能相反，
# 该系数由 src/tools/calibrate_pose.py 标定后填写（+1 或 -1）。
# 本工程标定结论（见 outputs/analysis/calib2_*.jpg）：
#   pitch 数值大的一侧能看到完整正脸（抬头），数值小的一侧只能看到头顶/后脑（低头），
#   因此 pitch 越大越像抬头，pitch_down = -pitch。
PITCH_DOWN_SIGN = -1.0

# 置信区间：落在阈值 ±UNCERTAIN_MARGIN 内的样本视为"不确定"，进入人工复核清单
UNCERTAIN_MARGIN = 8.0

# 头部框尺寸过小时姿态估计不可靠，直接标为 unknown（不参与伪标签统计）
# 依据 src/tools/measure_pose_size_bias.py 的受控实验：
#   尺寸 >= 28px 时 pitch 偏差约 +5°、MAE 约 23°；<= 20px 时偏差 >= 10°、MAE 约 30°，
#   且 roll 出现 -10° ~ -25° 的系统偏移（真实数据里小框 roll 中位数同样是 -19°）。
MIN_HEAD_SIZE_FOR_POSE = 28      # 像素，框的宽或高小于该值视为过小

# 头部尺寸对 6DRepNet 的系统偏差（单位：度），由 measure_pose_size_bias.py 实测得到。
# 键 = 头部小图的最小边长（像素），值 = (pitch, yaw, roll) 相对高分辨率参考的偏差中位数。
# 预测时按尺寸线性插值并减去，用于消除"远距离小目标看起来更抬头、更歪"的系统偏差。
# 56px 以上即参考分辨率本身，偏差记为 0。
POSE_SIZE_BIAS = {
    8: (8.9, 1.6, -24.7),
    12: (7.8, -0.4, -18.9),
    16: (9.9, -8.4, -14.7),
    20: (10.9, -12.9, -10.5),
    24: (8.8, -8.9, -6.7),
    28: (5.0, -4.7, -5.9),
    32: (3.0, -3.5, -2.6),
    40: (0.8, -0.9, -2.3),
    48: (-1.3, 2.7, -2.6),
    56: (0.0, 0.0, 0.0),
}

# --------------------------------------------------------------------------
# 4. 检测 / 跟踪 / 统计
# --------------------------------------------------------------------------
IMGSZ = 1280               # 输入尺寸：SCUT_HEAD 头部中位宽度仅 18px，需保持高分辨率
CONF_THR = 0.35            # 检测置信度阈值（测试集扫描：0.35 的计数误差最小，0.25 假阳性偏多）
IOU_THR = 0.5              # NMS IoU 阈值（测试集扫描：0.5 比 0.6/0.7 的重复框更少）
MAX_DET = 300              # 单帧最大检测数（教室人数多）

TRACK_MIN_FRAMES = 3       # 轨迹至少命中多少帧才计入人数（过滤闪烁误检）

EXPECTED_STUDENTS = 60     # 应到人数（到课率分母），命令行/网页可覆盖

# 两类模型给"已检出的头部框"打标签时的参数（检测与判定解耦后使用）
CLS_CONF_THR = 0.25        # 两类模型的置信度阈值
CLS_MATCH_IOU = 0.5        # 两类模型的框与头部框的匹配 IoU 阈值，匹配不上 → unknown

# 时序平滑（视频 / 实时模式，按 track_id）
POSE_SMOOTH_ALPHA = 0.3    # 角度指数滑动平均系数
POSE_HYSTERESIS = 4.0      # 阈值滞回余量（度）：已判 no_up 后，角度需回到阈值以下这么多才改判 up

# 评估的 bootstrap 置信区间
EVAL_BOOTSTRAP = 2000      # 按图重采样次数
EVAL_SEED = 20261213       # 固定随机种子，保证置信区间可复现

# --------------------------------------------------------------------------
# 5. 训练超参
# --------------------------------------------------------------------------
TRAIN = dict(
    model="yolo11n.pt",
    epochs=60,
    batch=8,
    imgsz=IMGSZ,
    lr0=0.01,
    lrf=0.01,
    optimizer="SGD",
    weight_decay=0.0005,
    dropout=0.0,
    patience=20,
    # 数据增强：远距离小目标对几何/色彩扰动敏感，mosaic 后期关闭
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=5.0, translate=0.1, scale=0.5, shear=0.0,
    fliplr=0.5, mosaic=1.0, close_mosaic=10,
    erasing=0.0,
)
