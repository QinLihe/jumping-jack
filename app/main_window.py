from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.camera_thread import CameraThread


class MainWindow(QMainWindow):
    """应用主窗口，负责界面展示和控制摄像头线程。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("开合跳计数器 - YOLO Pose")
        self.resize(980, 680)
        self.camera_thread: CameraThread | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)

        self.video_label = QLabel("点击开始")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(760, 520)
        self.video_label.setStyleSheet(
            "QLabel { background: #111; color: #ddd; border-radius: 6px; font-size: 22px; }"
        )
        root_layout.addWidget(self.video_label, stretch=1)

        controls = QHBoxLayout()
        controls.setSpacing(10)

        self.start_button = QPushButton("开始")
        self.stop_button = QPushButton("停止")
        self.reset_button = QPushButton("重置")
        self.stop_button.setEnabled(False)

        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 10)
        self.camera_index.setPrefix("摄像头 ")
        self.camera_index.setFixedWidth(110)

        self.count_label = QLabel("次数：0")
        self.state_label = QLabel("状态：未开始")

        self.count_label.setStyleSheet("font-size: 26px; font-weight: 700;")
        self.state_label.setStyleSheet("font-size: 16px; color: #444;")

        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.reset_button)
        controls.addWidget(self.camera_index)
        controls.addStretch(1)
        controls.addWidget(self.count_label)
        controls.addWidget(self.state_label)
        root_layout.addLayout(controls)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("准备就绪")

        # 按钮事件只负责启动/停止线程，耗时的视频处理都在 CameraThread 中执行。
        self.start_button.clicked.connect(self.start_camera)
        self.stop_button.clicked.connect(self.stop_camera)
        self.reset_button.clicked.connect(self.reset_counter)

    def start_camera(self) -> None:
        if self.camera_thread is not None and self.camera_thread.isRunning():
            return

        self.camera_thread = CameraThread(camera_index=self.camera_index.value())
        # 线程信号连接到界面槽函数，保证 UI 更新发生在主线程。
        self.camera_thread.frame_ready.connect(self.update_frame)
        self.camera_thread.count_changed.connect(self.update_count)
        self.camera_thread.error_occurred.connect(self.show_error)
        self.camera_thread.finished.connect(self.on_thread_finished)
        self.camera_thread.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.camera_index.setEnabled(False)
        self.statusBar().showMessage("检测中")

    def stop_camera(self) -> None:
        if self.camera_thread is not None:
            self.camera_thread.stop()
        self.statusBar().showMessage("已停止")

    def reset_counter(self) -> None:
        if self.camera_thread is not None:
            self.camera_thread.reset_counter()
        else:
            self.count_label.setText("次数：0")
            self.state_label.setText("状态：未开始")

    def update_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image)
        # 按显示区域等比缩放，避免摄像头画面被拉伸变形。
        scaled = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)

    def update_count(self, count: int, state: str, message: str) -> None:
        self.count_label.setText(f"次数：{count}")
        self.state_label.setText(f"状态：{message}")
        self.statusBar().showMessage(f"{message} | {state}")

    def show_error(self, message: str) -> None:
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "运行错误", message)
        self.stop_camera()

    def on_thread_finished(self) -> None:
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.camera_index.setEnabled(True)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.stop_camera()
        event.accept()


def run_app() -> None:
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec_()
