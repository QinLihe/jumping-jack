# 开合跳计数器

这是一个基于 YOLOv8 Pose、OpenCV 和 PyQt5 的桌面端开合跳计数软件。程序使用摄像头检测人体关键点，通过状态机判断一次完整开合跳，并在界面中实时显示计数。

## 功能

- 使用摄像头实时采集画面
- 使用 `yolov8n-pose.pt` 轻量姿态模型，适合无 GPU 的电脑
- 自动识别人体关键点并绘制骨架
- 点击“开始”后进行开合跳计数
- 支持停止、重置和切换摄像头编号

## 安装依赖

在当前目录执行：

```powershell
python -m pip install -r requirements.txt
```

依赖包括：

- `opencv-python`
- `PyQt5`
- `ultralytics`
- `numpy`

## 运行

```powershell
python main.py
```

首次运行时，如果本地没有 `yolov8n-pose.pt`，`ultralytics` 会自动下载该模型。

## 项目结构

```text
.
├─ main.py
├─ requirements.txt
├─ README.md
├─ yolov8n-pose.pt
└─ app
   ├─ main_window.py
   ├─ camera_thread.py
   ├─ yolo_pose_detector.py
   ├─ jumping_jack_counter.py
   ├─ utils.py
   └─ __init__.py
```

## 核心模块说明

- `main.py`：程序入口。
- `app/main_window.py`：PyQt 主窗口，负责按钮、画面显示和计数显示。
- `app/camera_thread.py`：摄像头线程，负责采集画面、调用 YOLO、调用计数器。
- `app/yolo_pose_detector.py`：YOLO 姿态检测封装，默认使用 CPU 推理。
- `app/jumping_jack_counter.py`：开合跳计数状态机。
- `app/utils.py`：OpenCV 图像和 PyQt 图像之间的转换，以及画面状态绘制。

## 计数逻辑

程序使用 YOLOv8 Pose 的 COCO 17 点人体关键点，主要用到：

- 左右肩膀
- 左右手腕
- 左右脚踝

计数器采用状态机：

```text
CLOSED -> OPEN -> CLOSED = 计数 +1
```

判断标准：

- `OPEN`：双手腕高于肩膀，且两脚踝距离明显大于肩宽。
- `CLOSED`：双手放下，且两脚踝距离接近肩宽。

如果计数偏灵敏或偏迟钝，可以调整 `app/jumping_jack_counter.py` 中这些参数：

- `open_leg_ratio`：进入张开状态的腿部分开阈值。
- `closed_leg_ratio`：回到合拢状态的腿部阈值。
- `arm_raise_margin`：手腕高过肩膀的像素余量。
- `min_keypoint_confidence`：关键点最低置信度。

## 使用建议

- 尽量让全身进入摄像头画面。
- 面对摄像头做动作。
- 背景尽量简单，光线充足。
- 如果打开失败，可以把界面中的摄像头编号从 `0` 改成 `1` 或其他编号再开始。
