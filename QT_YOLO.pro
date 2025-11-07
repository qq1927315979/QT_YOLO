#-------------------------------------------------
# Qt YOLO 多线程项目配置文件
# 用于配置 Qt 项目的编译选项和依赖库
#-------------------------------------------------

QT       += core gui

greaterThan(QT_MAJOR_VERSION, 4): QT += widgets

CONFIG += c++17

# 应用程序名称
TARGET = QT_YOLO
TEMPLATE = app

# 定义项目的源文件
SOURCES += \
        main.cpp \
        mainwindow.cpp \
        yolothread.cpp

# 定义项目的头文件
HEADERS += \
        mainwindow.h \
        yolothread.h

# 定义项目的 UI 文件
FORMS += \
        mainwindow.ui

# OpenCV 配置
# 根据你的 OpenCV 安装路径进行调整
INCLUDEPATH += /usr/local/include/opencv4

LIBS += -L/usr/local/lib \
        -lopencv_core \
        -lopencv_imgproc \
        -lopencv_imgcodecs \
        -lopencv_videoio \
        -lopencv_highgui \
        -lopencv_dnn

# 如果使用 CUDA 加速，取消下面的注释
# LIBS += -L/usr/local/cuda/lib64 -lcudart -lcublas -lcudnn

# 编译器优化选项
QMAKE_CXXFLAGS += -O3

# 默认部署规则
qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target
