#include "yolothread.h"
#include <QDebug>
#include <fstream>

// 构造函数
YoloThread::YoloThread(QObject *parent)
    : QThread(parent),
      m_confidenceThreshold(0.5f),
      m_nmsThreshold(0.4f),
      m_inputSize(640),
      m_isRunning(false),
      m_hasNewImage(false),
      m_modelLoaded(false)
{
    qDebug() << "YoloThread 创建";
}

// 析构函数
YoloThread::~YoloThread()
{
    // 停止线程
    stop();
    // 等待线程结束
    wait();
    qDebug() << "YoloThread 销毁";
}

// 加载 YOLOv5 模型
bool YoloThread::loadModel(const QString &modelPath, const QString &classNamesPath)
{
    try {
        // 加载类别名称
        std::ifstream ifs(classNamesPath.toStdString());
        if (!ifs.is_open()) {
            emit errorOccurred("无法打开类别文件: " + classNamesPath);
            return false;
        }

        std::string line;
        m_classNames.clear();
        while (std::getline(ifs, line)) {
            if (!line.empty()) {
                m_classNames.push_back(line);
            }
        }
        ifs.close();

        qDebug() << "加载了" << m_classNames.size() << "个类别";

        // 加载 ONNX 模型
        m_net = cv::dnn::readNetFromONNX(modelPath.toStdString());
        if (m_net.empty()) {
            emit errorOccurred("无法加载模型文件: " + modelPath);
            return false;
        }

        // 设置计算后端和目标设备
        // 可以尝试使用 CUDA 加速（如果可用）
        m_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        m_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

        // 如果有 CUDA，可以取消下面的注释
        // m_net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        // m_net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);

        m_modelLoaded = true;
        emit statusUpdate("模型加载成功");
        qDebug() << "YOLOv5 模型加载成功";

        return true;

    } catch (const cv::Exception &e) {
        emit errorOccurred("OpenCV 异常: " + QString::fromStdString(e.what()));
        return false;
    } catch (const std::exception &e) {
        emit errorOccurred("标准异常: " + QString::fromStdString(e.what()));
        return false;
    }
}

// 设置置信度阈值
void YoloThread::setConfidenceThreshold(float confidence)
{
    QMutexLocker locker(&m_mutex);
    m_confidenceThreshold = confidence;
    qDebug() << "置信度阈值设置为:" << confidence;
}

// 设置 NMS 阈值
void YoloThread::setNMSThreshold(float nms)
{
    QMutexLocker locker(&m_mutex);
    m_nmsThreshold = nms;
    qDebug() << "NMS 阈值设置为:" << nms;
}

// 设置输入尺寸
void YoloThread::setInputSize(int size)
{
    QMutexLocker locker(&m_mutex);
    m_inputSize = size;
    qDebug() << "输入尺寸设置为:" << size;
}

// 设置待处理的图像
void YoloThread::setImage(const cv::Mat &image)
{
    QMutexLocker locker(&m_mutex);
    m_inputImage = image.clone();  // 深拷贝图像
    m_hasNewImage = true;          // 标记有新图像
}

// 停止线程
void YoloThread::stop()
{
    QMutexLocker locker(&m_mutex);
    m_isRunning = false;
    qDebug() << "YoloThread 停止信号发出";
}

// 启动检测
void YoloThread::startDetection()
{
    if (!m_modelLoaded) {
        emit errorOccurred("模型尚未加载");
        return;
    }

    if (!isRunning()) {
        m_isRunning = true;
        start();  // 启动线程
        qDebug() << "YoloThread 启动检测";
    }
}

// 线程运行函数
void YoloThread::run()
{
    qDebug() << "YoloThread 线程开始运行";

    while (m_isRunning) {
        // 检查是否有新图像需要处理
        bool hasImage = false;
        cv::Mat imageCopy;

        {
            QMutexLocker locker(&m_mutex);
            if (m_hasNewImage) {
                imageCopy = m_inputImage.clone();
                m_hasNewImage = false;
                hasImage = true;
            }
        }

        if (hasImage) {
            // 执行检测
            emit statusUpdate("正在检测...");
            cv::Mat result = detectObjects(imageCopy);

            // 转换为 QImage 并发送信号
            QImage qImage = mat2QImage(result);

            QString info = QString("检测完成 - 图像尺寸: %1x%2")
                               .arg(result.cols)
                               .arg(result.rows);

            emit detectionFinished(qImage, info);
            emit statusUpdate("检测完成");
        }

        // 短暂休眠，避免 CPU 占用过高
        msleep(10);
    }

    qDebug() << "YoloThread 线程结束运行";
}

// 执行 YOLO 检测
cv::Mat YoloThread::detectObjects(const cv::Mat &image)
{
    if (image.empty()) {
        emit errorOccurred("输入图像为空");
        return image;
    }

    try {
        // 1. 预处理图像
        cv::Mat blob = preprocessImage(image);

        // 2. 设置网络输入
        m_net.setInput(blob);

        // 3. 前向传播，获取输出
        std::vector<cv::Mat> outputs;
        m_net.forward(outputs, m_net.getUnconnectedOutLayersNames());

        // 4. 后处理，绘制检测框
        cv::Mat resultImage = image.clone();
        resultImage = postprocessImage(resultImage, outputs);

        return resultImage;

    } catch (const cv::Exception &e) {
        emit errorOccurred("检测异常: " + QString::fromStdString(e.what()));
        return image;
    }
}

// 预处理图像
cv::Mat YoloThread::preprocessImage(const cv::Mat &image)
{
    // 将图像转换为 Blob（YOLO 输入格式）
    // YOLOv5 输入: [batch_size, channels, height, width]
    // 归一化到 [0, 1]，不减均值，不除标准差
    cv::Mat blob;
    cv::dnn::blobFromImage(image, blob, 1.0 / 255.0,
                           cv::Size(m_inputSize, m_inputSize),
                           cv::Scalar(0, 0, 0),
                           true,  // swapRB: BGR -> RGB
                           false); // crop
    return blob;
}

// 后处理检测结果
cv::Mat YoloThread::postprocessImage(cv::Mat &image, const std::vector<cv::Mat> &outputs)
{
    // YOLOv5 输出格式: [1, 25200, 85] (COCO 数据集 80 个类)
    // 85 = 4(bbox) + 1(confidence) + 80(classes)

    std::vector<int> classIds;           // 类别 ID
    std::vector<float> confidences;      // 置信度
    std::vector<cv::Rect> boxes;         // 检测框

    float confThreshold, nmsThreshold;
    int inputSize;

    {
        QMutexLocker locker(&m_mutex);
        confThreshold = m_confidenceThreshold;
        nmsThreshold = m_nmsThreshold;
        inputSize = m_inputSize;
    }

    // 计算缩放比例
    float xFactor = static_cast<float>(image.cols) / inputSize;
    float yFactor = static_cast<float>(image.rows) / inputSize;

    // 遍历检测结果
    for (size_t i = 0; i < outputs.size(); i++) {
        // 输出格式: [1, 25200, 85]
        float* data = (float*)outputs[i].data;
        const int rows = outputs[i].size[1];  // 25200
        const int dimensions = outputs[i].size[2];  // 85

        for (int j = 0; j < rows; ++j) {
            float* rowPtr = data + j * dimensions;

            // 获取置信度（第 5 列）
            float confidence = rowPtr[4];

            // 过滤低置信度
            if (confidence >= confThreshold) {
                // 获取类别分数（从第 6 列开始）
                float* classScores = rowPtr + 5;

                // 找到最大分数的类别
                cv::Mat scores(1, m_classNames.size(), CV_32FC1, classScores);
                cv::Point classIdPoint;
                double maxClassScore;
                cv::minMaxLoc(scores, 0, &maxClassScore, 0, &classIdPoint);

                // 综合置信度 = objectness * class_score
                float finalConfidence = confidence * maxClassScore;

                if (finalConfidence > confThreshold) {
                    // 获取边界框坐标（中心点格式）
                    float cx = rowPtr[0];
                    float cy = rowPtr[1];
                    float w = rowPtr[2];
                    float h = rowPtr[3];

                    // 转换为左上角坐标格式，并缩放到原图尺寸
                    int left = static_cast<int>((cx - w / 2.0) * xFactor);
                    int top = static_cast<int>((cy - h / 2.0) * yFactor);
                    int width = static_cast<int>(w * xFactor);
                    int height = static_cast<int>(h * yFactor);

                    // 保存结果
                    classIds.push_back(classIdPoint.x);
                    confidences.push_back(finalConfidence);
                    boxes.push_back(cv::Rect(left, top, width, height));
                }
            }
        }
    }

    // 执行 NMS（非极大值抑制）去除重叠框
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

    // 绘制检测结果
    int detectionCount = 0;
    for (int idx : indices) {
        cv::Rect box = boxes[idx];
        int classId = classIds[idx];
        float confidence = confidences[idx];

        // 随机颜色（根据类别 ID）
        cv::Scalar color = cv::Scalar(
            (classId * 123) % 255,
            (classId * 234) % 255,
            (classId * 345) % 255
        );

        // 绘制矩形框
        cv::rectangle(image, box, color, 2);

        // 准备标签文本
        std::string label;
        if (classId < m_classNames.size()) {
            label = m_classNames[classId] + ": " +
                    cv::format("%.2f", confidence);
        } else {
            label = "Unknown: " + cv::format("%.2f", confidence);
        }

        // 绘制文本背景
        int baseLine;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                              0.5, 1, &baseLine);
        int top = std::max(box.y, labelSize.height);

        cv::rectangle(image,
                      cv::Point(box.x, top - labelSize.height),
                      cv::Point(box.x + labelSize.width, top + baseLine),
                      color, cv::FILLED);

        // 绘制文本
        cv::putText(image, label, cv::Point(box.x, top),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

        detectionCount++;
    }

    qDebug() << "检测到" << detectionCount << "个对象";

    return image;
}

// 将 cv::Mat 转换为 QImage
QImage YoloThread::mat2QImage(const cv::Mat &mat)
{
    switch (mat.type()) {
    // 8-bit, 3 channels (BGR)
    case CV_8UC3: {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        QImage img(rgb.data, rgb.cols, rgb.rows,
                   static_cast<int>(rgb.step),
                   QImage::Format_RGB888);
        return img.copy();  // 深拷贝
    }
    // 8-bit, 1 channel (Grayscale)
    case CV_8UC1: {
        QImage img(mat.data, mat.cols, mat.rows,
                   static_cast<int>(mat.step),
                   QImage::Format_Grayscale8);
        return img.copy();
    }
    default:
        qWarning() << "不支持的 Mat 类型";
        return QImage();
    }
}
