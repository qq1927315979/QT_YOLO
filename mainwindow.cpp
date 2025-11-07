#include "mainwindow.h"
#include "ui_mainwindow.h"
#include <QTimer>
#include <QDebug>

// 构造函数
MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent),
      ui(new Ui::MainWindow),
      m_yoloThread(nullptr),
      m_videoTimer(nullptr),
      m_isProcessingVideo(false),
      m_modelLoaded(false),
      m_imageLoaded(false),
      m_isDetecting(false)
{
    ui->setupUi(this);

    // 设置窗口标题
    setWindowTitle("Qt YOLO 多线程目标检测系统");

    // 创建 YOLO 工作线程
    m_yoloThread = new YoloThread(this);

    // 连接信号和槽
    connect(ui->btnLoadModel, &QPushButton::clicked,
            this, &MainWindow::onLoadModelClicked);
    connect(ui->btnOpenImage, &QPushButton::clicked,
            this, &MainWindow::onOpenImageClicked);
    connect(ui->btnOpenVideo, &QPushButton::clicked,
            this, &MainWindow::onOpenVideoClicked);
    connect(ui->btnStartDetection, &QPushButton::clicked,
            this, &MainWindow::onStartDetectionClicked);
    connect(ui->btnStopDetection, &QPushButton::clicked,
            this, &MainWindow::onStopDetectionClicked);
    connect(ui->btnSaveResult, &QPushButton::clicked,
            this, &MainWindow::onSaveResultClicked);

    // 连接滑块信号
    connect(ui->sliderConfidence, &QSlider::valueChanged,
            this, &MainWindow::onConfidenceSliderChanged);
    connect(ui->sliderNMS, &QSlider::valueChanged,
            this, &MainWindow::onNMSSliderChanged);

    // 连接 YOLO 线程信号
    connect(m_yoloThread, &YoloThread::detectionFinished,
            this, &MainWindow::onDetectionFinished);
    connect(m_yoloThread, &YoloThread::errorOccurred,
            this, &MainWindow::onErrorOccurred);
    connect(m_yoloThread, &YoloThread::statusUpdate,
            this, &MainWindow::onStatusUpdate);

    // 创建视频定时器
    m_videoTimer = new QTimer(this);
    connect(m_videoTimer, &QTimer::timeout,
            this, &MainWindow::onVideoTimerTimeout);

    // 初始化 UI 状态
    updateUIState();

    qDebug() << "MainWindow 初始化完成";
}

// 析构函数
MainWindow::~MainWindow()
{
    // 停止视频处理
    if (m_videoTimer->isActive()) {
        m_videoTimer->stop();
    }

    // 停止线程
    if (m_yoloThread) {
        m_yoloThread->stop();
        m_yoloThread->wait();
    }

    // 释放视频捕获资源
    if (m_videoCapture.isOpened()) {
        m_videoCapture.release();
    }

    delete ui;
    qDebug() << "MainWindow 销毁";
}

// 加载模型
void MainWindow::onLoadModelClicked()
{
    // 选择模型文件（ONNX 格式）
    QString modelPath = QFileDialog::getOpenFileName(
        this,
        "选择 YOLOv5 模型文件",
        "",
        "ONNX 模型 (*.onnx);;所有文件 (*.*)"
    );

    if (modelPath.isEmpty()) {
        return;
    }

    // 选择类别文件
    QString classNamesPath = QFileDialog::getOpenFileName(
        this,
        "选择类别名称文件",
        "",
        "文本文件 (*.txt *.names);;所有文件 (*.*)"
    );

    if (classNamesPath.isEmpty()) {
        return;
    }

    // 加载模型（在主线程中加载，但模型使用在子线程）
    ui->statusBar->showMessage("正在加载模型...");
    bool success = m_yoloThread->loadModel(modelPath, classNamesPath);

    if (success) {
        m_modelLoaded = true;
        QMessageBox::information(this, "成功", "模型加载成功！");
        ui->statusBar->showMessage("模型加载成功", 3000);

        // 设置默认参数
        m_yoloThread->setConfidenceThreshold(
            ui->sliderConfidence->value() / 100.0f);
        m_yoloThread->setNMSThreshold(
            ui->sliderNMS->value() / 100.0f);
    } else {
        m_modelLoaded = false;
        QMessageBox::critical(this, "错误", "模型加载失败！");
        ui->statusBar->showMessage("模型加载失败", 3000);
    }

    updateUIState();
}

// 打开图像
void MainWindow::onOpenImageClicked()
{
    QString imagePath = QFileDialog::getOpenFileName(
        this,
        "选择图像文件",
        "",
        "图像文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)"
    );

    if (imagePath.isEmpty()) {
        return;
    }

    // 使用 OpenCV 读取图像
    m_currentImage = cv::imread(imagePath.toStdString());

    if (m_currentImage.empty()) {
        QMessageBox::warning(this, "警告", "无法读取图像文件！");
        return;
    }

    m_imageLoaded = true;
    m_isProcessingVideo = false;

    // 显示原始图像
    cv::Mat rgb;
    cv::cvtColor(m_currentImage, rgb, cv::COLOR_BGR2RGB);
    QImage qImage(rgb.data, rgb.cols, rgb.rows, rgb.step,
                  QImage::Format_RGB888);
    displayImage(qImage.copy());

    ui->statusBar->showMessage("图像加载成功", 3000);
    updateUIState();
}

// 打开视频
void MainWindow::onOpenVideoClicked()
{
    QString videoPath = QFileDialog::getOpenFileName(
        this,
        "选择视频文件",
        "",
        "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*.*)"
    );

    if (videoPath.isEmpty()) {
        return;
    }

    // 打开视频文件
    m_videoCapture.open(videoPath.toStdString());

    if (!m_videoCapture.isOpened()) {
        QMessageBox::warning(this, "警告", "无法打开视频文件！");
        return;
    }

    m_imageLoaded = true;
    m_isProcessingVideo = true;

    ui->statusBar->showMessage("视频加载成功", 3000);
    updateUIState();
}

// 开始检测
void MainWindow::onStartDetectionClicked()
{
    if (!m_modelLoaded) {
        QMessageBox::warning(this, "警告", "请先加载模型！");
        return;
    }

    if (!m_imageLoaded) {
        QMessageBox::warning(this, "警告", "请先加载图像或视频！");
        return;
    }

    m_isDetecting = true;
    updateUIState();

    if (m_isProcessingVideo) {
        // 视频模式：启动定时器
        m_videoTimer->start(30);  // 约 33 FPS
        ui->statusBar->showMessage("视频检测中...");
    } else {
        // 图像模式：单次检测
        m_yoloThread->setImage(m_currentImage);
        m_yoloThread->startDetection();
        ui->statusBar->showMessage("图像检测中...");
    }
}

// 停止检测
void MainWindow::onStopDetectionClicked()
{
    m_isDetecting = false;

    if (m_videoTimer->isActive()) {
        m_videoTimer->stop();
    }

    m_yoloThread->stop();

    ui->statusBar->showMessage("检测已停止", 3000);
    updateUIState();
}

// 保存结果
void MainWindow::onSaveResultClicked()
{
    if (m_currentResult.isNull()) {
        QMessageBox::warning(this, "警告", "没有可保存的结果！");
        return;
    }

    QString savePath = QFileDialog::getSaveFileName(
        this,
        "保存检测结果",
        m_lastSavePath,
        "图像文件 (*.jpg *.png);;所有文件 (*.*)"
    );

    if (savePath.isEmpty()) {
        return;
    }

    if (m_currentResult.save(savePath)) {
        m_lastSavePath = savePath;
        QMessageBox::information(this, "成功", "结果保存成功！");
        ui->statusBar->showMessage("结果保存成功: " + savePath, 3000);
    } else {
        QMessageBox::critical(this, "错误", "结果保存失败！");
    }
}

// 置信度滑块改变
void MainWindow::onConfidenceSliderChanged(int value)
{
    float confidence = value / 100.0f;
    ui->labelConfidenceValue->setText(QString::number(confidence, 'f', 2));
    m_yoloThread->setConfidenceThreshold(confidence);
}

// NMS 滑块改变
void MainWindow::onNMSSliderChanged(int value)
{
    float nms = value / 100.0f;
    ui->labelNMSValue->setText(QString::number(nms, 'f', 2));
    m_yoloThread->setNMSThreshold(nms);
}

// 检测完成
void MainWindow::onDetectionFinished(const QImage &result, const QString &info)
{
    // 在主线程中更新 UI（显示检测结果）
    m_currentResult = result;
    displayImage(result);

    ui->labelInfo->setText(info);

    if (!m_isProcessingVideo) {
        // 单张图像检测完成后停止
        m_isDetecting = false;
        updateUIState();
    }
}

// 错误发生
void MainWindow::onErrorOccurred(const QString &errorMsg)
{
    // 在主线程中显示错误信息
    QMessageBox::critical(this, "错误", errorMsg);
    ui->statusBar->showMessage("错误: " + errorMsg, 5000);
}

// 状态更新
void MainWindow::onStatusUpdate(const QString &statusMsg)
{
    // 在主线程中更新状态栏
    ui->statusBar->showMessage(statusMsg, 2000);
}

// 视频帧定时器超时
void MainWindow::onVideoTimerTimeout()
{
    if (!m_videoCapture.isOpened()) {
        m_videoTimer->stop();
        return;
    }

    cv::Mat frame;
    m_videoCapture >> frame;

    if (frame.empty()) {
        // 视频结束，循环播放
        m_videoCapture.set(cv::CAP_PROP_POS_FRAMES, 0);
        return;
    }

    // 发送帧到 YOLO 线程处理
    m_yoloThread->setImage(frame);

    // 如果线程未运行，启动它
    if (!m_yoloThread->isRunning()) {
        m_yoloThread->startDetection();
    }
}

// 显示图像
void MainWindow::displayImage(const QImage &image)
{
    if (image.isNull()) {
        return;
    }

    // 缩放图像以适应标签大小，保持纵横比
    QPixmap pixmap = QPixmap::fromImage(image);
    pixmap = pixmap.scaled(ui->labelDisplay->size(),
                          Qt::KeepAspectRatio,
                          Qt::SmoothTransformation);

    ui->labelDisplay->setPixmap(pixmap);
}

// 更新 UI 按钮状态
void MainWindow::updateUIState()
{
    // 根据当前状态启用/禁用按钮
    ui->btnStartDetection->setEnabled(m_modelLoaded && m_imageLoaded && !m_isDetecting);
    ui->btnStopDetection->setEnabled(m_isDetecting);
    ui->btnSaveResult->setEnabled(!m_currentResult.isNull());
    ui->btnOpenImage->setEnabled(!m_isDetecting);
    ui->btnOpenVideo->setEnabled(!m_isDetecting);
    ui->btnLoadModel->setEnabled(!m_isDetecting);
}
