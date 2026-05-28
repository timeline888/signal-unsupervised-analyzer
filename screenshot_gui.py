"""截图GUI窗口 - offscreen模式"""
import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ['QT_QPA_PLATFORM'] = 'offscreen'

from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap, QScreen

def main():
    app = QApplication(sys.argv)
    
    # 创建简单窗口
    window = QMainWindow()
    window.setWindowTitle("Signal Unsupervised Analyzer")
    window.resize(800, 600)
    
    central = QWidget()
    layout = QVBoxLayout(central)
    label = QLabel("Signal Unsupervised Analyzer GUI\n(Offscreen mode - screenshot only)")
    layout.addWidget(label)
    window.setCentralWidget(central)
    
    window.show()
    
    # 截图
    def take_screenshot():
        try:
            # 获取窗口
            window_ptr = window.windowHandle()
            if window_ptr:
                pixmap = window_ptr.grabWindow()
                pixmap.save("screenshot.png")
                print("截图保存到 screenshot.png")
            else:
                print("无法获取窗口句柄")
        except Exception as e:
            print(f"截图失败: {e}")
        finally:
            app.quit()
    
    # 延迟截图
    QTimer.singleShot(1000, take_screenshot)
    
    app.exec()

if __name__ == "__main__":
    main()
