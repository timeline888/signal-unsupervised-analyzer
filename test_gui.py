"""测试脚本 - 运行main()并捕获异常"""
import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from main import main
    print("开始运行 main()...")
    main()
    print("main() 正常退出")
except Exception as e:
    print(f"发生异常: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
except SystemExit as e:
    print(f"系统退出: {e}")
