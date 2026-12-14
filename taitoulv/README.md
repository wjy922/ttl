# 基于 YOLOv11 的课堂抬头率检测系统

对教室监控画面做学生头部检测与抬头/未抬头判定，统计：

```
抬头率 = 抬头人数 / 到课总人数
到课率 = 到课人数 / 应到人数
```

支持三种检测方式：**图片检测 / 视频检测 / 实时摄像头检测**，并提供 Flask 网页版。

---

## 一、指标口径

| 项目 | 约定 |
| --- | --- |
| 检测对象 | 学生头部（脸部所在的头部区域） |
| 类别 | `0 = up`（抬头），`1 = no_up`（未抬头） |
| 抬头判定 | 由 6DRepNet 输出的头部欧拉角判定，见下表 |
| 人数去重 | 视频/实时模式用 ByteTrack 的 `track_id` 去重，同一人多帧只计一次 |
| 统计口径 | 帧级（瞬时）与累计（去重）两套，见 `src/core/stats.py` |

抬头判定阈值（`src/config.py` 可改）：

| 姿态 | 判定条件 | 结果 |
| --- | --- | --- |
| 正向抬头 | `pitch_down ≤ 20°` 且 `\|yaw\| ≤ 45°` 且 `\|roll\| ≤ 45°` | `up` |
| 低头 | `pitch_down > 20°` | `no_up` |
| 左右扭头 | `\|yaw\| > 45°` | `no_up` |
| 严重歪头 | `\|roll\| > 45°` | `no_up` |
| 姿态不可靠 | 头部框宽或高 < 28px | `unknown`（计入到课人数，不计入抬头/未抬头） |

落在阈值 ±8° 内的样本会进入人工复核清单。

---

## 二、数据可行性判断（结论）

本工程使用公开数据集 **SCUT_HEAD Part A**（2000 张教室监控图，67318 个头部框）：

| 指标 | 数值 | 影响 |
| --- | --- | --- |
| 标注类别 | 只有 `person`（头部）**一类** | 没有 up / no_up 标签，无法直接训练两类模型 |
| 头部框宽度中位数 | 19 px（27% 小于 16 px） | 远距离小目标，6DRepNet 在该尺度下姿态估计噪声大 |
| 每图人数 | 平均 33.7 人，最多 88 人 | 密集场景，重叠多 |
| 图像亮度 | 均值 101，P10~P90 仅 92~109 | 光照变化很小，缺少阴天/逆光样本 |
| 遮挡代理（框间最大 IoU） | 6.3% 的图片 > 0.3 | 中度遮挡 |

结论：

1. 该数据集**可以**支撑「头部检测 + 到课人数统计」。
2. 该数据集**不能**直接支撑「抬头/未抬头分类」，因此本工程用 6DRepNet 生成 **up / no_up 伪标签**，并保留人工复核流程。
3. 场景短板：远距离小目标、密集重叠、极端光照。改进方案见 `docs/REPORT.md`。

运行 `python -m src.data.analyze_dataset` 可复现上述统计（输出 `outputs/analysis/`）。

---

## 三、目录结构

```
taitoulv/
├── app.py                     Flask 网页版（图片 / 视频 / 实时）
├── requirements.txt           依赖清单
├── configs/bytetrack.yaml     ByteTrack 跟踪参数
├── src/
│   ├── config.py              全局配置：路径、类别、阈值、训练超参
│   ├── train.py               训练（单类头部 / 两类抬头）
│   ├── evaluate.py            测试集评估 + 分场景短板分析
│   ├── infer_image.py         图片检测
│   ├── infer_video.py         视频检测
│   ├── infer_camera.py        实时摄像头检测
│   ├── core/
│   │   ├── pipeline.py        检测管线（单类头部检测 + 抬头判定 + 画框）
│   │   ├── detect.py          头部检测统一入口（整图 / 切片推理 + NMS 合并）
│   │   ├── smoother.py        按 track_id 的姿态时序平滑与阈值滞回
│   │   ├── runner.py          视频/摄像头统一流程
│   │   ├── stats.py           抬头率 / 到课率统计
│   ├── models/head_pose.py    6DRepNet 封装 + 姿态阈值判定
│   ├── data/
│   │   ├── voc2yolo.py        VOC → YOLO 转换与划分
│   │   ├── analyze_dataset.py 数据可行性分析
│   │   ├── pseudo_label.py    6DRepNet 伪标签生成
│   │   └── apply_review.py    人工复核结果回写
│   ├── tools/
│   │   ├── calibrate_pose.py        标定 pitch 符号
│   │   ├── measure_pose_size_bias.py 测量头部尺寸对姿态估计的影响
│   │   ├── make_review_sheets.py    生成人工复核拼图与待标注 CSV
│   │   ├── eval_human_labels.py     用人工标注集评估伪标签与两类模型（含 Wilson CI 与 McNemar 检验）
│   │   └── compare_runs.py          两次评估逐图结果的配对比较（bootstrap CI + Wilcoxon）
│   │   └── make_demo_video.py       图片合成伪视频（无真实视频时做冒烟测试）
│   └── utils/                 中文路径兼容封装、中文绘制
├── templates/index.html       网页前端
├── datasets/
│   ├── raw/SCUT_HEAD_Part_A/  原始 VOC 数据
│   ├── yolo_head/             单类头部检测数据集
│   └── yolo_updown/           两类伪标签数据集
├── weights/                   预训练与训练产出权重
├── third_party/6DRepNet/      6DRepNet 源码
├── outputs/                   推理结果、评估指标、复核清单
└── docs/REPORT.md             项目报告
```

---

## 四、环境搭建

```bash
# 1) 创建虚拟环境（可选）
python -m venv venv
venv\Scripts\activate

# 2) 安装 CUDA 版 PyTorch（RTX 50 系需 cu128）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 国内网络可用镜像：
# pip install torch torchvision --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128

# 3) 安装其余依赖
pip install -r requirements.txt

# 4) 6DRepNet 源码与权重
#    源码已放在 third_party/6DRepNet；权重放在 weights/6DRepNet_300W_LP_AFLW2000.pth
#    官方权重地址：https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth
```

> **注意**：工程路径含中文时，Windows 的 `cv2.imread` 会失败。
> 本工程已通过 `src/utils/cv_io.py` 的 `patch_cv2()` 统一兼容，训练/推理脚本都已自动调用。

---

## 五、数据准备

```bash
# 1) 数据可行性分析
python -m src.data.analyze_dataset

# 2) VOC → YOLO（单类 head），沿用官方 train/val/test 划分
python -m src.data.voc2yolo

# 3) 标定 6DRepNet 的 pitch 符号（首次必做）
python -m src.tools.calibrate_pose --num-images 400 --topk 40 --min-size 34
#    查看 outputs/analysis/calib_pitch_high.jpg 与 calib_pitch_low.jpg，
#    确认「pitch 大 = 低头」后，把 src/config.py 的 PITCH_DOWN_SIGN 设为 +1，否则 -1
#    本工程标定结论：pitch 大 = 抬头（能看到正脸），因此 PITCH_DOWN_SIGN = -1

# 4) 测量头部尺寸对姿态估计的影响（决定 MIN_HEAD_SIZE_FOR_POSE 与去偏表）
python -m src.tools.measure_pose_size_bias --num-heads 300

# 5) 生成 up / no_up 伪标签 + 人工复核清单
python -m src.data.pseudo_label --split all
#    只保留可信标签（剔除 <28px 的头部框）：
#    python -m src.data.pseudo_label --split all --min-size 28

# 6) 人工复核：抽样出图 → 人工填 label 列 → 评估伪标签与模型
python -m src.tools.make_review_sheets --split test --big 160 --small 80
#    打开 outputs/review/sheets/sheet_*.jpg 逐个判断，在 outputs/review/human_labels.csv
#    的 label 列填 up / no_up / unknown，然后：
python -m src.tools.eval_human_labels
python -m src.tools.eval_human_labels --model weights/updown_yolo11n.pt

# 7) 把复核后的 CSV 回写为标签（可选）
python -m src.data.apply_review --csv outputs/review/pseudo_labels.csv
```

### 数据集配置说明

`datasets/yolo_head/dataset.yaml`（单类）：

```yaml
path: <工程根目录>/datasets/yolo_head
train: images/train
val: images/val
test: images/test
nc: 1
names: ['head']
```

`datasets/yolo_updown/dataset.yaml`（两类）：

```yaml
path: <工程根目录>/datasets/yolo_updown
train: images/train
val: images/val
test: images/test
nc: 2
names: ['up', 'no_up']
```

标签格式为 YOLO 归一化格式：`类别 中心x 中心y 宽 高`。

### 自己采集数据时

按大纲用 LabelImg / Labelme / CVAT / Roboflow 标注两类（up / no_up），导出 YOLO 格式后放到
`datasets/yolo_updown/images/{train,val,test}` 与 `labels/{train,val,test}` 即可直接训练；
遮挡超过 30% 的头部不标。

---

## 六、模型训练与调参

```bash
# 单类头部检测（到课人数）
python -m src.train --task head --epochs 60 --batch 4 --imgsz 1280 --workers 0

# 换更大的 YOLO11s（权重与训练目录都要另起名字，避免覆盖 n 版）
python -m src.train --task head --model weights/yolo11s.pt --out weights/head_yolo11s.pt \
  --name head_yolo11s --epochs 30 --batch 4 --imgsz 1280 --workers 0

# 两类抬头检测（抬头率）
python -m src.train --task updown --epochs 40 --batch 4 --imgsz 1280 --workers 0
```

> 本机实测：8GB 显存 + 内存紧张，必须 `--batch 4 --workers 0`
> （batch 8 会 OOM，workers>0 会报 `DataLoader worker exited unexpectedly`）。
> 训练/推理都需在非沙箱环境下运行。

当前配置（`src/config.py` 的 `TRAIN`）：

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 模型 | YOLO11n | 轻量，适合实时 |
| 类别数 | 1（head）/ 2（up, no_up） | |
| 输入尺寸 | 1280 | 头部中位宽度仅 19px，需保持高分辨率 |
| batch | 4 | 8GB 显存 + 1280 输入的安全值 |
| 学习率 | lr0=0.01, lrf=0.01 | SGD |
| 正则 | weight_decay=5e-4, dropout=0.0 | |
| 增强 | HSV、±5° 旋转、平移 0.1、缩放 0.5、水平翻转、Mosaic（最后 10 轮关闭） | |

调优入口（效果不好时）：

```bash
python -m src.train --task updown --imgsz 1536 --batch 4          # 提分辨率抓小目标
python -m src.train --task updown --dropout 0.2 --weight-decay 0.001   # 过拟合时加正则
python -m src.train --task updown --optimizer AdamW --lr0 0.001        # 换优化器
python -m src.train --task updown --resume                              # 断点续训
```

训练输出在 `runs/<任务名>/`，最佳权重自动复制到 `weights/head_yolo11n.pt` 与 `weights/updown_yolo11n.pt`。

---

## 七、测试集验证

```bash
python -m src.evaluate --task head
python -m src.evaluate --task head --weight weights/head_yolo11s.pt --name eval_head_s
python -m src.evaluate --task updown

# 只做分场景分析（跳过 ultralytics val），并导出逐图明细
python -m src.evaluate --task head --weight weights/head_yolo11s.pt --skip-val --dump-per-image --name eval_head_s_base
# 切片推理（高密度场景）
python -m src.evaluate --task head --weight weights/head_yolo11s.pt --skip-val --dump-per-image --tile 2 --name eval_head_s_tile2
# 配对比较两个配置（差值 = B - A，负数表示 B 更好）
python -m src.tools.compare_runs --a outputs/eval/eval_head_s_base_per_image.csv \
  --b outputs/eval/eval_head_s_tile2_per_image.csv
```

输出：

* `runs/eval_<任务>/`：PR 曲线、F1 曲线、混淆矩阵、loss 曲线
* `outputs/eval/<任务>_metrics.json`：P / R / mAP50 / mAP50-95 与各类别 AP
* 分场景表：按亮度、目标尺度、人数密度分桶的精确率/召回率、人数 MAE、抬头率 MAE，
  误差指标附按图 bootstrap 的 95% 置信区间（`EVAL_BOOTSTRAP` 次，种子 `EVAL_SEED`）
* `outputs/eval/<名称>_per_image.csv`：`--dump-per-image` 时导出的逐图明细

---

## 八、推理与部署

```bash
# 图片
python -m src.infer_image --source test.jpg --mode yolo2
python -m src.infer_image --source datasets/yolo_head/images/test --mode pose --limit 20
# 高密度场景：切片推理（仅图片模式，跟踪模式下不支持）
python -m src.infer_image --source datasets/yolo_head/images/test --mode yolo2 --tile 2 --limit 20

# 视频（ByteTrack 去重）
python -m src.infer_video --source class.mp4 --mode yolo2 --expected 60
# pose 模式每隔 3 帧估一次姿态，其余帧复用轨迹上一次的标签
python -m src.infer_video --source class.mp4 --mode pose --pose-interval 3

# 实时摄像头
python -m src.infer_camera --cam 0 --mode yolo2 --show

# 网页版
python app.py --host 127.0.0.1 --port 5000
```

两种模式（检测都交给单类头部模型，到课人数以它为准，区别只在怎么判抬头）：

| 模式 | 说明 |
| --- | --- |
| `yolo2` | 两类 YOLO11n 整帧再跑一次，按 IoU 匹配到头部框；头部过小或没匹配上的记为 `unknown` |
| `pose` | 裁脸 + 6DRepNet 姿态阈值判定（视频模式带时序平滑与阈值滞回），可解释性更强 |

统计口径：抬头率同时输出下界 `head_up_rate`（unknown 全算未抬头）、上界 `head_up_rate_upper`
（unknown 全算抬头）、可判定样本上的点估计 `head_up_rate_valid` 与可判定覆盖率 `coverage`。

检测逻辑：`up` 画绿色框 + “抬头”；`no_up` 画红色框 + “违规”；`unknown` 画灰色框 + “未知”。

---

## 九、结果分析

完整报告见 [docs/REPORT.md](file:///d:/develop/新建文件夹/taitoulv/docs/REPORT.md)：检测率汇总、PR 曲线与混淆矩阵解读、分场景短板、误差来源与改进方案。

### 本机实测结果摘要（RTX 5060 8GB）

| 任务 | 测试集指标 | 备注 |
| --- | --- | --- |
| 单类头部检测 `head_yolo11n.pt` | P=0.942 / R=0.937 / mAP50=0.937 / mAP50-95=0.435 | 人数计数 MAE 1.81 人/图；5.5 ms/图，可实时 |
| 单类头部检测 `head_yolo11s.pt` | P=0.946 / R=0.950 / mAP50=0.949 / mAP50-95=0.452 | 人数 MAE 1.63；13.3 ms/图，慢 2.4 倍 |
| 两类抬头检测 `updown_yolo11n.pt` | P=0.525 / R=0.650 / mAP50=0.439 | `up` 类 AP50 仅 0.162，模型几乎全判 `no_up` |

在 129 个人工可判定的头部上（`outputs/review/human_labels.csv`）：

| 方法 | 准确率 | up 召回率 |
| --- | --- | --- |
| 6DRepNet 阈值规则 | 53.5% | 33.3% |
| 两类 YOLO 模型 | 62.8% | **9.8%** |
| 基线：全判 `no_up` | 60.5% | 0% |

**核心结论**：SCUT_HEAD 只有头部框、没有姿态标注，up/no_up 只能靠 6DRepNet 伪标签；
而 6DRepNet 在这种 19px 量级的头部小图上角度误差（MAE 23°~34°）已超过 20° 的判定阈值，
伪标签准确率低于多数类基线，三个角度的 AUC 均接近 0.5。
因此**本数据集上无法得到可信的抬头率**，头部检测与到课人数统计是可靠的，抬头判定需要按报告第九节重新采集正面机位数据并人工标注。
