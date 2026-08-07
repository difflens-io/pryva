# Pryva 落地执行计划

## 目标

Pryva 的目标是做一个本地运行的“防偷窥视觉助手”：用户打开电脑摄像头后，在自己圈定的监测区域内快速发现未知人脸或可疑人影，并通过本机提醒用户。

## MVP 范围

第一阶段先交付可以实际运行的桌面 MVP：

1. 摄像头采集。
2. ROI 区域选择和持久化配置。
3. 授权人脸登记。
4. 本地人脸检测和 embedding 比对。
5. 未知人脸连续出现后提醒。
6. 人影检测降级提醒。
7. 本地配置、模型和授权人脸库管理。

不做：

1. 不绕过 macOS 摄像头指示灯。
2. 不隐藏摄像头使用状态。
3. 不上传云端识别。
4. 不保存陌生人照片、视频或人脸库。
5. 不接入公共身份库识别陌生人身份。

## 技术选型

### 人脸检测

首版使用 OpenCV Zoo 的 YuNet：

- 轻量。
- CPU 运行可接受。
- 有 OpenCV 原生 Python API。
- 模型文件小，方便本地分发。

### 人脸识别

首版使用 OpenCV Zoo 的 SFace：

- CPU 可运行。
- OpenCV 原生 Python API 支持 alignCrop 和 feature。
- 与 YuNet 配合简单。

### 人影检测

首版使用 OpenCV HOG person detector 作为降级方案：

- 不需要额外模型。
- 只在没有检测到人脸时辅助判断。
- 后续可替换为 YOLO11n、RT-DETR 或 Apple Vision。

### UI

首版使用 OpenCV 窗口：

- `selectROI` 选择区域。
- 预览窗口展示 ROI、人脸框、状态。
- 按 `q` 或 `Esc` 退出。

后续可以升级为 SwiftUI + AVFoundation + Vision/Core ML 的 macOS 原生应用。

## 架构

```text
pryva/
  cli.py          命令入口
  config.py       配置读写
  model_store.py  模型下载和路径管理
  registry.py     授权人脸库
  vision.py       YuNet/SFace 封装
  person.py       人影检测封装
  alert.py        本机提醒
  runtime.py      主检测循环
```

## 命令设计

```bash
python -m pryva download-models
python -m pryva init
python -m pryva select-roi
python -m pryva enroll --name me
python -m pryva profiles
python -m pryva run
```

## 配置项

```json
{
  "camera_index": 0,
  "frame_width": 1280,
  "frame_height": 720,
  "mirror_preview": true,
  "roi": null,
  "face_score_threshold": 0.85,
  "recognition_threshold": 0.363,
  "min_face_size": 48,
  "detect_every_n_frames": 2,
  "unknown_frames_to_alert": 8,
  "person_only_frames_to_alert": 12,
  "alert_cooldown_seconds": 10
}
```

## 检测策略

### 状态分类

- `known`: ROI 内出现已授权人脸。
- `unknown`: ROI 内出现未匹配的人脸。
- `person_only`: ROI 内出现人影，但没有可识别人脸。
- `clear`: ROI 内没有发现可疑目标。

### 防抖

单帧误报不立即提醒。只有连续多次检测到可疑状态才触发提醒：

- 未知人脸默认连续 8 次检测后提醒。
- 人影无脸默认连续 12 次检测后提醒。
- 每次提醒后进入冷却时间，默认 10 秒。

## 后续增强

1. 替换 HOG 为 YOLO11n person detector。
2. 增加 Apple Vision/Core ML 后端。
3. 授权人脸 embedding 加密存储。
4. 增加菜单栏常驻应用。
5. 增加隐私模式：只展示状态，不显示摄像头画面。
6. 增加多 ROI。
7. 增加声音、屏幕闪烁、锁屏、暂停快捷键。
8. 增加测试视频回放和阈值标定工具。

