#include "mainwindow.h"

#include <QApplication>
#include <QDebug>

/**
 * @brief 主函数入口
 *
 * 创建 Qt 应用程序实例和主窗口
 * 主线程负责运行事件循环，处理 UI 交互
 * YOLOv5 检测任务在子线程中运行
 *
 * @param argc 命令行参数个数
 * @param argv 命令行参数数组
 * @return 应用程序退出码
 */
int main(int argc, char *argv[])
{
    // 创建 Qt 应用程序对象
    QApplication app(argc, argv);

    qDebug() << "Qt YOLO 多线程应用启动";
    qDebug() << "主线程 ID:" << QThread::currentThreadId();

    // 创建并显示主窗口
    MainWindow mainWindow;
    mainWindow.show();

    // 进入事件循环（主线程在此循环，处理 UI 事件）
    // 子线程独立运行 YOLO 检测任务，不会阻塞主线程
    int ret = app.exec();

    qDebug() << "Qt YOLO 多线程应用退出";

    return ret;
}
