"""从源码目录直接使用 python run.py，无须安装命令行入口。"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from trendscope.cli import main
    raise SystemExit(main())
