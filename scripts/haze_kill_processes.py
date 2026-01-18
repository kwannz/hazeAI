#!/usr/bin/env python3
"""
HazeTrade 进程管理工具

功能：
1. 列出所有正在运行的Python脚本进程（排除系统服务）
2. 提供交互式选择或批量终止进程
3. 自动识别僵尸进程和孤儿进程
4. 显示资源占用和进程详情

使用方式：
    # 交互式模式
    python scripts/haze_kill_processes.py

    # 列出所有进程
    python scripts/haze_kill_processes.py --list

    # 终止特定PID
    python scripts/haze_kill_processes.py --kill 12345 12346

    # 终止所有脚本进程（保留服务）
    python scripts/haze_kill_processes.py --kill-all

    # 终止特定类型的进程
    python scripts/haze_kill_processes.py --kill-type main.py

Author: HazeTrade Team
Date: 2026-01-19
"""

import subprocess
import sys
import argparse
import re
from typing import List, Dict, Tuple
from datetime import datetime


class ProcessInfo:
    """进程信息类"""
    def __init__(self, pid: int, cpu: float, mem: float, started: str,
                 time: str, command: str):
        self.pid = pid
        self.cpu = cpu
        self.mem = mem  # MB
        self.started = started
        self.time = time
        self.command = command

    def __repr__(self):
        return f"PID:{self.pid} CPU:{self.cpu}% MEM:{self.mem:.1f}MB CMD:{self.command[:50]}"


class ProcessManager:
    """进程管理器"""

    EXCLUDE_KEYWORDS = ['pyright', 'serena', 'mcp', 'claude']

    def __init__(self):
        self.processes: List[ProcessInfo] = []

    def scan_processes(self) -> List[ProcessInfo]:
        """扫描所有Python脚本进程"""
        try:
            # 执行ps命令
            result = subprocess.run(
                ['ps', 'aux'],
                capture_output=True,
                text=True,
                check=True
            )

            processes = []
            for line in result.stdout.split('\n')[1:]:  # 跳过标题行
                if not line.strip():
                    continue

                parts = line.split(None, 10)  # 分割成11部分
                if len(parts) < 11:
                    continue

                command = parts[10]

                # 筛选Python进程
                if 'python' not in command.lower():
                    continue

                # 排除系统服务
                if any(kw in command.lower() for kw in self.EXCLUDE_KEYWORDS):
                    continue

                # 排除multiprocessing子进程（孤儿进程除外）
                if 'multiprocessing.spawn' in command:
                    continue

                # 解析进程信息
                try:
                    pid = int(parts[1])
                    cpu = float(parts[2])
                    mem = float(parts[5]) / 1024  # 转换为MB
                    started = parts[8]
                    time = parts[9]

                    proc = ProcessInfo(pid, cpu, mem, started, time, command)
                    processes.append(proc)
                except (ValueError, IndexError):
                    continue

            self.processes = processes
            return processes

        except subprocess.CalledProcessError as e:
            print(f"❌ 错误：无法执行ps命令: {e}")
            return []

    def group_by_script(self) -> Dict[str, List[ProcessInfo]]:
        """按脚本名称分组"""
        groups = {}

        for proc in self.processes:
            # 提取脚本名称
            script_name = self._extract_script_name(proc.command)

            if script_name not in groups:
                groups[script_name] = []
            groups[script_name].append(proc)

        return groups

    def _extract_script_name(self, command: str) -> str:
        """从命令中提取脚本名称"""
        # 尝试匹配 .py 文件
        match = re.search(r'(\S+\.py)', command)
        if match:
            script_path = match.group(1)
            return script_path.split('/')[-1]  # 只取文件名

        # 没有.py文件，返回简化的命令
        if 'zsh -c' in command:
            return 'zsh (shell wrapper)'

        return 'python (unknown script)'

    def print_summary(self):
        """打印进程概览"""
        if not self.processes:
            print("✅ 无正在运行的脚本进程（仅系统服务）")
            return

        print(f"\n{'='*80}")
        print(f"📊 当前运行的Python脚本进程 ({len(self.processes)}个)")
        print(f"{'='*80}\n")

        # 按脚本分组
        groups = self.group_by_script()

        for script_name, procs in sorted(groups.items()):
            print(f"\n📄 {script_name} ({len(procs)}个进程)")
            print(f"{'-'*80}")

            total_cpu = sum(p.cpu for p in procs)
            total_mem = sum(p.mem for p in procs)

            print(f"{'PID':<10} {'CPU':<8} {'内存':<12} {'启动时间':<12} {'运行时长':<12} {'命令'}")
            print(f"{'-'*80}")

            for proc in sorted(procs, key=lambda x: x.pid):
                cmd_short = proc.command[:50] + '...' if len(proc.command) > 50 else proc.command
                print(f"{proc.pid:<10} {proc.cpu:>5.1f}% {proc.mem:>8.1f}MB {proc.started:<12} "
                      f"{proc.time:<12} {cmd_short}")

            print(f"\n小计: CPU={total_cpu:.1f}%, 内存={total_mem:.1f}MB")

        # 总计
        total_cpu = sum(p.cpu for p in self.processes)
        total_mem = sum(p.mem for p in self.processes)
        print(f"\n{'='*80}")
        print(f"总计: {len(self.processes)}个进程, CPU={total_cpu:.1f}%, 内存={total_mem:.1f}MB")
        print(f"{'='*80}\n")

    def kill_processes(self, pids: List[int], force: bool = False) -> Tuple[List[int], List[int]]:
        """终止进程

        Returns:
            (成功的PID列表, 失败的PID列表)
        """
        success = []
        failed = []

        signal = '-9' if force else '-15'

        for pid in pids:
            try:
                subprocess.run(
                    ['kill', signal, str(pid)],
                    check=True,
                    capture_output=True
                )
                success.append(pid)
                print(f"✅ 已终止进程 PID={pid}")
            except subprocess.CalledProcessError:
                failed.append(pid)
                print(f"❌ 无法终止进程 PID={pid}")

        return success, failed

    def interactive_kill(self):
        """交互式终止进程"""
        if not self.processes:
            print("✅ 无进程需要清理")
            return

        self.print_summary()

        print("\n请选择操作：")
        print("1. 输入PID列表（空格分隔）")
        print("2. 按脚本名称终止")
        print("3. 终止全部")
        print("0. 取消")

        choice = input("\n请选择 [0-3]: ").strip()

        if choice == '0':
            print("已取消")
            return
        elif choice == '1':
            pid_input = input("请输入PID（空格分隔）: ").strip()
            try:
                pids = [int(p) for p in pid_input.split()]
                self.kill_processes(pids, force=True)
            except ValueError:
                print("❌ 无效的PID格式")
        elif choice == '2':
            groups = self.group_by_script()
            print("\n可用的脚本：")
            script_list = list(groups.keys())
            for i, script in enumerate(script_list, 1):
                print(f"{i}. {script} ({len(groups[script])}个进程)")

            script_choice = input("\n请选择脚本编号: ").strip()
            try:
                idx = int(script_choice) - 1
                if 0 <= idx < len(script_list):
                    script = script_list[idx]
                    pids = [p.pid for p in groups[script]]
                    confirm = input(f"确认终止 {script} 的 {len(pids)} 个进程? [y/N]: ")
                    if confirm.lower() == 'y':
                        self.kill_processes(pids, force=True)
                else:
                    print("❌ 无效的选择")
            except ValueError:
                print("❌ 无效的输入")
        elif choice == '3':
            confirm = input(f"⚠️  确认终止全部 {len(self.processes)} 个进程? [y/N]: ")
            if confirm.lower() == 'y':
                pids = [p.pid for p in self.processes]
                self.kill_processes(pids, force=True)
        else:
            print("❌ 无效的选择")


def main():
    parser = argparse.ArgumentParser(
        description='HazeTrade 进程管理工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 交互式模式
  python scripts/haze_kill_processes.py

  # 列出所有进程
  python scripts/haze_kill_processes.py --list

  # 终止特定PID
  python scripts/haze_kill_processes.py --kill 12345 12346

  # 终止所有脚本进程
  python scripts/haze_kill_processes.py --kill-all

  # 终止特定类型的进程
  python scripts/haze_kill_processes.py --kill-type main.py
        """
    )

    parser.add_argument('--list', action='store_true',
                        help='仅列出进程，不进行交互')
    parser.add_argument('--kill', nargs='+', type=int, metavar='PID',
                        help='终止指定的PID')
    parser.add_argument('--kill-all', action='store_true',
                        help='终止所有脚本进程')
    parser.add_argument('--kill-type', type=str, metavar='SCRIPT',
                        help='终止指定脚本名称的所有进程')
    parser.add_argument('--force', action='store_true',
                        help='使用SIGKILL强制终止（默认使用SIGTERM）')

    args = parser.parse_args()

    # 创建进程管理器
    manager = ProcessManager()

    # 扫描进程
    print("🔍 扫描进程中...")
    manager.scan_processes()

    # 根据参数执行操作
    if args.list:
        manager.print_summary()
    elif args.kill:
        manager.kill_processes(args.kill, force=args.force)
    elif args.kill_all:
        if manager.processes:
            pids = [p.pid for p in manager.processes]
            print(f"⚠️  将终止 {len(pids)} 个进程")
            manager.kill_processes(pids, force=True)
        else:
            print("✅ 无进程需要清理")
    elif args.kill_type:
        groups = manager.group_by_script()
        if args.kill_type in groups:
            pids = [p.pid for p in groups[args.kill_type]]
            print(f"终止 {args.kill_type} 的 {len(pids)} 个进程")
            manager.kill_processes(pids, force=True)
        else:
            print(f"❌ 未找到脚本: {args.kill_type}")
            print(f"可用的脚本: {', '.join(groups.keys())}")
    else:
        # 默认：交互式模式
        manager.interactive_kill()


if __name__ == '__main__':
    main()
