# Qt YOLO 多线程目标检测系统

## 项目简介

这是一个基于 Qt 框架和 YOLOv5 的多线程目标检测应用程序。项目采用了多线程架构，将 UI 界面和深度学习推理任务分离，确保界面流畅响应的同时高效完成目标检测任务。

### 主要特性

- ✅ **多线程架构**：主线程负责 UI 维护，子线程运行 YOLOv5 推理
- ✅ **实时检测**：支持图像和视频的实时目标检测
- ✅ **参数调节**：可动态调整置信度阈值和 NMS 阈值
- ✅ **友好界面**：基于 Qt Widgets 的直观用户界面
- ✅ **详细注释**：代码包含完整的中文注释

## 系统架构

```
┌─────────────────────────────────────────┐
│         主线程 (Main Thread)            │
│                                         │
│  ┌────────────────────────────────┐    │
│  │      MainWindow (UI)           │    │
│  │  - 按钮控制                     │    │
│  │  - 参数设置                     │    │
│  │  - 图像显示                     │    │
│  └────────────┬───────────────────┘    │
│               │ 信号/槽                 │
│               ▼                         │
└───────────────┼─────────────────────────┘
                │
                │ Qt 信号/槽机制
                │
┌───────────────▼─────────────────────────┐
│       子线程 (Worker Thread)            │
│                                         │
│  ┌────────────────────────────────┐    │
│  │    YoloThread (检测引擎)        │    │
│  │  - 加载 YOLOv5 模型            │    │
│  │  - 预处理图像                   │    │
│  │  - 执行推理                     │    │
│  │  - 后处理结果                   │    │
│  └────────────────────────────────┘    │
│                                         │
└─────────────────────────────────────────┘
```

### 线程分工

#### 主线程 (Main Thread)
- 运行 Qt 事件循环
- 处理用户输入（按钮点击、滑块调节等）
- 更新 UI 显示（显示检测结果、更新状态栏）
- 不执行任何耗时操作，保证界面流畅

#### 子线程 (YoloThread)
- 加载和管理 YOLOv5 模型
- 执行图像预处理
- 运行深度学习推理（前向传播）
- 后处理检测结果（NMS、绘制边界框）
- 通过信号通知主线程更新显示

## 文件结构

```
QT_YOLO/
├── QT_YOLO.pro          # Qt 项目配置文件
├── main.cpp             # 程序入口
├── mainwindow.h         # 主窗口头文件
├── mainwindow.cpp       # 主窗口实现
├── mainwindow.ui        # UI 界面设计文件
├── yolothread.h         # YOLO 线程头文件
├── yolothread.cpp       # YOLO 线程实现
└── README.md            # 说明文档
```

## 依赖环境

### 必需依赖

1. **Qt 5.12+**
   - Qt Core
   - Qt GUI
   - Qt Widgets

2. **OpenCV 4.x**
   - opencv_core
   - opencv_imgproc
   - opencv_imgcodecs
   - opencv_videoio
   - opencv_highgui
   - opencv_dnn

3. **C++17** 编译器

### 可选依赖

- **CUDA 10.2+**（用于 GPU 加速）
- **cuDNN 8.x**（用于 GPU 加速）

## 编译安装

### Ubuntu/Debian

```bash
# 1. 安装 Qt
sudo apt-get install qt5-default qtcreator

# 2. 安装 OpenCV
sudo apt-get install libopencv-dev

# 3. 克隆项目
git clone <repository_url>
cd QT_YOLO

# 4. 使用 qmake 编译
qmake QT_YOLO.pro
make

# 5. 运行程序
./QT_YOLO
```

### 使用 Qt Creator

1. 打开 Qt Creator
2. 选择 "打开项目"，选择 `QT_YOLO.pro`
3. 配置编译器和 Qt 版本
4. 点击 "构建" 按钮
5. 点击 "运行" 按钮启动程序

## 使用说明

### 准备模型文件

1. **YOLOv5 ONNX 模型**
   - 从 [YOLOv5 官方仓库](https://github.com/ultralytics/yolov5) 导出 ONNX 格式模型
   - 或使用预训练模型：`yolov5s.onnx`

   ```bash
   # 导出 ONNX 模型示例
   python export.py --weights yolov5s.pt --include onnx
   ```

2. **类别名称文件**
   - 准备 `coco.names` 文件，包含检测类别名称
   - COCO 数据集包含 80 个类别

### 运行步骤

1. **加载模型**
   - 点击 "加载模型" 按钮
   - 选择 YOLOv5 ONNX 模型文件（例如：`yolov5s.onnx`）
   - 选择类别名称文件（例如：`coco.names`）

2. **打开图像或视频**
   - 点击 "打开图像" 加载单张图片
   - 或点击 "打开视频" 加载视频文件

3. **调整参数**（可选）
   - 拖动 "置信度阈值" 滑块调整检测敏感度（默认 0.5）
   - 拖动 "NMS 阈值" 滑块调整重叠框过滤程度（默认 0.4）

4. **开始检测**
   - 点击 "开始检测" 按钮
   - 检测结果会实时显示在右侧区域

5. **保存结果**
   - 检测完成后，点击 "保存结果" 保存标注后的图像

## 代码说明

### 核心类说明

#### YoloThread (子线程类)

```cpp
// yolothread.h/cpp
// 继承自 QThread，在独立线程中运行
class YoloThread : public QThread {
    // 主要功能：
    // 1. loadModel()     - 加载 ONNX 模型
    // 2. setImage()      - 设置待检测图像
    // 3. detectObjects() - 执行检测
    // 4. run()           - 线程主循环

    // 信号：
    // - detectionFinished() - 检测完成
    // - errorOccurred()     - 错误发生
    // - statusUpdate()      - 状态更新
};
```

#### MainWindow (主窗口类)

```cpp
// mainwindow.h/cpp
// 管理 UI 和用户交互
class MainWindow : public QMainWindow {
    // 主要功能：
    // 1. 响应按钮点击事件
    // 2. 接收子线程信号，更新 UI
    // 3. 管理视频播放定时器

    // 槽函数：
    // - onLoadModelClicked()     - 加载模型
    // - onStartDetectionClicked() - 开始检测
    // - onDetectionFinished()     - 显示结果
};
```

### 线程通信机制

使用 Qt 的信号/槽机制实现线程间通信：

```cpp
// 主线程 -> 子线程
mainWindow->yoloThread->setImage(image);      // 传递图像
mainWindow->yoloThread->startDetection();     // 启动检测

// 子线程 -> 主线程
emit detectionFinished(resultImage, info);    // 返回结果
emit errorOccurred(errorMsg);                 // 报告错误
```

## 性能优化建议

### GPU 加速

在 `yolothread.cpp` 中启用 CUDA：

```cpp
// 修改 loadModel() 函数
m_net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
m_net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
```

### 多线程优化

- 使用 `QMutex` 保护共享数据
- 避免在子线程中调用 UI 更新函数
- 使用 `QMetaObject::invokeMethod` 跨线程调用

## 常见问题

### Q1: 模型加载失败
**A:** 检查以下几点：
- ONNX 模型文件路径是否正确
- OpenCV 是否编译了 DNN 模块
- 模型是否为 YOLOv5 导出的标准格式

### Q2: 检测速度慢
**A:** 可以尝试：
- 启用 GPU 加速（CUDA）
- 降低输入图像分辨率（修改 `m_inputSize`）
- 使用更小的模型（yolov5n 或 yolov5s）

### Q3: UI 卡顿
**A:** 检查：
- 确保耗时操作在子线程中执行
- 避免在主线程中进行图像处理
- 使用信号/槽机制更新 UI

## 许可证

MIT License

## 参考资料

- [Qt 官方文档](https://doc.qt.io/)
- [OpenCV DNN 模块](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
- [YOLOv5 官方仓库](https://github.com/ultralytics/yolov5)

## 联系方式

如有问题或建议，欢迎提交 Issue 或 Pull Request。
