#ifndef YOLOTHREAD_H
#define YOLOTHREAD_H

#include <QThread>
#include <QImage>
#include <QMutex>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

/**
 * @brief YOLOv5 工作线程类
 *
 * 该类继承自 QThread，用于在独立线程中运行 YOLOv5 目标检测模型
 * 避免阻塞主线程的 UI 界面，保证界面流畅响应
 */
class YoloThread : public QThread
{
    Q_OBJECT

public:
    /**
     * @brief 构造函数
     * @param parent 父对象指针
     */
    explicit YoloThread(QObject *parent = nullptr);

    /**
     * @brief 析构函数
     * 停止线程并清理资源
     */
    ~YoloThread();

    /**
     * @brief 加载 YOLOv5 模型
     * @param modelPath 模型文件路径（.onnx 格式）
     * @param classNamesPath 类别名称文件路径
     * @return 成功返回 true，失败返回 false
     */
    bool loadModel(const QString &modelPath, const QString &classNamesPath);

    /**
     * @brief 设置置信度阈值
     * @param confidence 置信度阈值（0.0-1.0）
     */
    void setConfidenceThreshold(float confidence);

    /**
     * @brief 设置 NMS（非极大值抑制）阈值
     * @param nms NMS 阈值（0.0-1.0）
     */
    void setNMSThreshold(float nms);

    /**
     * @brief 设置输入图像尺寸
     * @param size 图像尺寸（如 640）
     */
    void setInputSize(int size);

    /**
     * @brief 设置待处理的图像
     * @param image 输入图像
     */
    void setImage(const cv::Mat &image);

    /**
     * @brief 停止线程运行
     */
    void stop();

    /**
     * @brief 启动检测
     */
    void startDetection();

signals:
    /**
     * @brief 检测完成信号
     * @param result 检测结果图像（带标注框）
     * @param detectionInfo 检测信息文本
     */
    void detectionFinished(const QImage &result, const QString &detectionInfo);

    /**
     * @brief 错误信号
     * @param errorMsg 错误信息
     */
    void errorOccurred(const QString &errorMsg);

    /**
     * @brief 状态信息信号
     * @param statusMsg 状态信息
     */
    void statusUpdate(const QString &statusMsg);

protected:
    /**
     * @brief 线程运行函数（重写 QThread::run）
     * 在独立线程中循环处理图像检测任务
     */
    void run() override;

private:
    /**
     * @brief 执行 YOLO 检测
     * @param image 输入图像
     * @return 检测结果图像
     */
    cv::Mat detectObjects(const cv::Mat &image);

    /**
     * @brief 预处理图像
     * @param image 原始图像
     * @return 预处理后的 Blob
     */
    cv::Mat preprocessImage(const cv::Mat &image);

    /**
     * @brief 后处理检测结果
     * @param image 原始图像
     * @param outputs 模型输出
     * @return 带标注框的结果图像
     */
    cv::Mat postprocessImage(cv::Mat &image, const std::vector<cv::Mat> &outputs);

    /**
     * @brief 将 cv::Mat 转换为 QImage
     * @param mat OpenCV 图像
     * @return Qt 图像
     */
    QImage mat2QImage(const cv::Mat &mat);

private:
    // YOLOv5 模型相关
    cv::dnn::Net m_net;                  // OpenCV DNN 网络对象
    std::vector<std::string> m_classNames; // 类别名称列表

    // 检测参数
    float m_confidenceThreshold;         // 置信度阈值，默认 0.5
    float m_nmsThreshold;                // NMS 阈值，默认 0.4
    int m_inputSize;                     // 输入尺寸，默认 640

    // 线程控制
    bool m_isRunning;                    // 线程运行标志
    bool m_hasNewImage;                  // 是否有新图像待处理
    QMutex m_mutex;                      // 互斥锁，保护共享数据

    // 图像数据
    cv::Mat m_inputImage;                // 输入图像
    cv::Mat m_resultImage;               // 结果图像

    // 模型状态
    bool m_modelLoaded;                  // 模型是否已加载
};

#endif // YOLOTHREAD_H
