#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QFileDialog>
#include <QMessageBox>
#include <opencv2/opencv.hpp>
#include "yolothread.h"

QT_BEGIN_NAMESPACE
namespace Ui { class MainWindow; }
QT_END_NAMESPACE

/**
 * @brief 主窗口类
 *
 * 负责管理 UI 界面和用户交互
 * 在主线程中运行，不执行耗时的检测任务
 */
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    /**
     * @brief 构造函数
     * @param parent 父控件指针
     */
    MainWindow(QWidget *parent = nullptr);

    /**
     * @brief 析构函数
     */
    ~MainWindow();

private slots:
    /**
     * @brief 加载模型按钮点击槽函数
     */
    void onLoadModelClicked();

    /**
     * @brief 打开图像按钮点击槽函数
     */
    void onOpenImageClicked();

    /**
     * @brief 打开视频按钮点击槽函数
     */
    void onOpenVideoClicked();

    /**
     * @brief 开始检测按钮点击槽函数
     */
    void onStartDetectionClicked();

    /**
     * @brief 停止检测按钮点击槽函数
     */
    void onStopDetectionClicked();

    /**
     * @brief 保存结果按钮点击槽函数
     */
    void onSaveResultClicked();

    /**
     * @brief 置信度滑块值改变槽函数
     * @param value 滑块值
     */
    void onConfidenceSliderChanged(int value);

    /**
     * @brief NMS 滑块值改变槽函数
     * @param value 滑块值
     */
    void onNMSSliderChanged(int value);

    /**
     * @brief 处理检测完成信号
     * @param result 检测结果图像
     * @param info 检测信息
     */
    void onDetectionFinished(const QImage &result, const QString &info);

    /**
     * @brief 处理错误信号
     * @param errorMsg 错误信息
     */
    void onErrorOccurred(const QString &errorMsg);

    /**
     * @brief 处理状态更新信号
     * @param statusMsg 状态信息
     */
    void onStatusUpdate(const QString &statusMsg);

    /**
     * @brief 视频帧定时器超时槽函数
     */
    void onVideoTimerTimeout();

private:
    /**
     * @brief 显示图像到标签控件
     * @param image Qt 图像
     */
    void displayImage(const QImage &image);

    /**
     * @brief 更新 UI 按钮状态
     */
    void updateUIState();

private:
    Ui::MainWindow *ui;           // UI 界面指针

    YoloThread *m_yoloThread;     // YOLO 工作线程

    cv::Mat m_currentImage;       // 当前图像
    QImage m_currentResult;       // 当前检测结果

    // 视频处理相关
    cv::VideoCapture m_videoCapture;  // 视频捕获对象
    QTimer *m_videoTimer;             // 视频帧定时器
    bool m_isProcessingVideo;         // 是否正在处理视频

    // 状态标志
    bool m_modelLoaded;           // 模型是否已加载
    bool m_imageLoaded;           // 图像是否已加载
    bool m_isDetecting;           // 是否正在检测

    QString m_lastSavePath;       // 上次保存路径
};

#endif // MAINWINDOW_H
