#!/usr/bin/env python3
"""
临时脚本：运行TURBO配置的pySFG数据生成（Debug模式）
"""

import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 临时修改配置路径
import haze_gen_pysfg_standard as gen_script

# 覆盖配置路径
original_main = gen_script.main

def main_with_turbo_config():
    """使用TURBO配置运行"""
    # 临时修改配置路径
    gen_script.PROJECT_ROOT = PROJECT_ROOT

    # 直接加载TURBO配置
    import yaml
    config_path = PROJECT_ROOT / 'configs' / 'pysfg_factors_turbo.yaml'

    print(f"🚀 使用TURBO配置: {config_path}")

    # 修改load_config函数的返回值（monkey patch）
    original_load_config = gen_script.load_config

    def load_turbo_config(path):
        return original_load_config(str(config_path))

    gen_script.load_config = load_turbo_config

    # 调用原始main
    original_main()

if __name__ == "__main__":
    main_with_turbo_config()
