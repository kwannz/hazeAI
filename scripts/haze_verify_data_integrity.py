#!/usr/bin/env python3
"""
数据完整性验证脚本

验证Haze项目所需的历史数据是否完整，包括：
- 时间范围检查（2020-2026）
- 缺失值检查
- 数据行数验证
- 时间框架覆盖检查

生成JSON报告用于后续分析。
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime, timezone

import pandas as pd


class DataIntegrityVerifier:
    """数据完整性验证器"""

    # 预期时间范围
    EXPECTED_START = pd.Timestamp('2020-01-01', tz='UTC')
    EXPECTED_END = pd.Timestamp('2026-01-17', tz='UTC')

    # 预期交易对
    EXPECTED_PAIRS = ['BTC_USDT_USDT', 'ETH_USDT_USDT', 'SOL_USDT_USDT']

    # 预期时间框架
    EXPECTED_TIMEFRAMES = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d']

    # 最小行数要求（基于6年数据）
    MIN_ROWS = {
        '1m': 2_500_000,   # 约3.15M行，容错20%
        '3m': 800_000,
        '5m': 500_000,
        '15m': 170_000,
        '30m': 85_000,
        '1h': 42_000,
        '2h': 21_000,
        '4h': 10_500,
        '6h': 7_000,
        '12h': 3_500,
        '1d': 1_800,       # 6年约2190天
        '3d': 600,
    }

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.report: Dict[str, Any] = {
            'verification_time': datetime.now(timezone.utc).isoformat(),
            'data_directory': str(data_dir),
            'pairs': {},
            'summary': {
                'total_files_expected': len(self.EXPECTED_PAIRS) * len(self.EXPECTED_TIMEFRAMES),
                'total_files_found': 0,
                'total_files_valid': 0,
                'missing_files': [],
                'invalid_files': [],
            }
        }

    def verify_file(self, pair: str, timeframe: str) -> Dict[str, Any]:
        """验证单个数据文件"""
        file_path = self.data_dir / f'{pair}-{timeframe}-futures.feather'

        result = {
            'file_path': str(file_path),
            'exists': file_path.exists(),
            'valid': False,
            'issues': [],
        }

        if not file_path.exists():
            result['issues'].append('文件不存在')
            return result

        try:
            # 读取数据
            df = pd.read_feather(file_path)

            # 基础信息
            result['row_count'] = len(df)
            result['columns'] = list(df.columns)

            # 检查时间范围
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'], utc=True)
                result['date_min'] = str(df['date'].min())
                result['date_max'] = str(df['date'].max())

                # 检查是否覆盖预期时间范围
                if df['date'].min() > self.EXPECTED_START:
                    result['issues'].append(
                        f"数据起始时间 {df['date'].min()} 晚于预期 {self.EXPECTED_START}"
                    )

                # 注意：SOL可能没有2020年数据
                if pair == 'SOL_USDT_USDT' and df['date'].min().year >= 2020:
                    # SOL期货约在2020年中上线，放宽检查
                    pass

            else:
                result['issues'].append('缺失date列')

            # 检查行数
            min_rows = self.MIN_ROWS.get(timeframe, 0)
            if len(df) < min_rows:
                result['issues'].append(
                    f"行数 {len(df):,} 少于最小要求 {min_rows:,}"
                )

            # 检查缺失值
            missing_counts = df.isnull().sum()
            if missing_counts.sum() > 0:
                result['missing_values'] = {
                    col: int(count)
                    for col, count in missing_counts.items()
                    if count > 0
                }
                result['issues'].append(
                    f"存在缺失值: {dict(result['missing_values'])}"
                )

            # 检查必要列
            required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                result['issues'].append(f"缺失必要列: {missing_cols}")

            # 检查数据类型
            if 'volume' in df.columns:
                if df['volume'].dtype not in ['float64', 'int64']:
                    result['issues'].append(f"volume列类型异常: {df['volume'].dtype}")

            # 检查时间序列连续性（抽样检查）
            if 'date' in df.columns and len(df) > 100:
                # 检查前100行的时间间隔
                time_diffs = df['date'].diff().iloc[1:101]
                expected_interval = self._get_expected_interval(timeframe)

                if expected_interval:
                    irregular_intervals = time_diffs[time_diffs != expected_interval]
                    if len(irregular_intervals) > 5:  # 容错5个异常间隔
                        result['issues'].append(
                            f"时间间隔不规则: 前100行中有{len(irregular_intervals)}个异常"
                        )

            # 判断是否有效
            result['valid'] = len(result['issues']) == 0

        except Exception as e:
            result['issues'].append(f"读取文件失败: {str(e)}")
            result['valid'] = False

        return result

    def _get_expected_interval(self, timeframe: str) -> pd.Timedelta:
        """获取预期时间间隔"""
        mapping = {
            '1m': pd.Timedelta(minutes=1),
            '3m': pd.Timedelta(minutes=3),
            '5m': pd.Timedelta(minutes=5),
            '15m': pd.Timedelta(minutes=15),
            '30m': pd.Timedelta(minutes=30),
            '1h': pd.Timedelta(hours=1),
            '2h': pd.Timedelta(hours=2),
            '4h': pd.Timedelta(hours=4),
            '6h': pd.Timedelta(hours=6),
            '12h': pd.Timedelta(hours=12),
            '1d': pd.Timedelta(days=1),
            '3d': pd.Timedelta(days=3),
        }
        return mapping.get(timeframe)

    def verify_all(self) -> Dict[str, Any]:
        """验证所有文件"""
        print("=" * 80)
        print("Haze 数据完整性验证")
        print("=" * 80)
        print(f"数据目录: {self.data_dir}")
        print(f"预期时间范围: {self.EXPECTED_START} 至 {self.EXPECTED_END}")
        print(f"预期文件数: {self.report['summary']['total_files_expected']}")
        print("=" * 80)
        print()

        for pair in self.EXPECTED_PAIRS:
            self.report['pairs'][pair] = {}

            print(f"验证交易对: {pair}")
            print("-" * 80)

            for timeframe in self.EXPECTED_TIMEFRAMES:
                result = self.verify_file(pair, timeframe)
                self.report['pairs'][pair][timeframe] = result

                # 更新统计
                if result['exists']:
                    self.report['summary']['total_files_found'] += 1
                else:
                    self.report['summary']['missing_files'].append(
                        f"{pair}-{timeframe}-futures.feather"
                    )

                if result['valid']:
                    self.report['summary']['total_files_valid'] += 1
                else:
                    self.report['summary']['invalid_files'].append({
                        'file': f"{pair}-{timeframe}-futures.feather",
                        'issues': result['issues']
                    })

                # 打印结果
                status = "✓" if result['valid'] else "✗"
                exists_str = "存在" if result['exists'] else "缺失"

                if result['exists'] and 'row_count' in result:
                    print(f"  {status} {timeframe:>4s}: {exists_str} | "
                          f"{result['row_count']:>8,} 行 | "
                          f"{result.get('date_min', 'N/A')} 至 {result.get('date_max', 'N/A')}")

                    if result['issues']:
                        for issue in result['issues']:
                            print(f"      ⚠️  {issue}")
                else:
                    print(f"  {status} {timeframe:>4s}: {exists_str}")

            print()

        # 打印摘要
        print("=" * 80)
        print("验证摘要")
        print("=" * 80)
        print(f"预期文件数: {self.report['summary']['total_files_expected']}")
        print(f"找到文件数: {self.report['summary']['total_files_found']}")
        print(f"有效文件数: {self.report['summary']['total_files_valid']}")
        print(f"缺失文件数: {len(self.report['summary']['missing_files'])}")
        print(f"无效文件数: {len(self.report['summary']['invalid_files'])}")

        completion_rate = (
            self.report['summary']['total_files_valid'] /
            self.report['summary']['total_files_expected'] * 100
        )
        print(f"完成率: {completion_rate:.1f}%")
        print("=" * 80)

        return self.report

    def save_report(self, output_path: Path):
        """保存验证报告到JSON文件"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.report, f, indent=2, ensure_ascii=False)
        print(f"\n报告已保存至: {output_path}")


def main():
    """主函数"""
    # 数据目录
    data_dir = Path(__file__).parent.parent / 'user_data' / 'data' / 'binance' / 'futures'

    if not data_dir.exists():
        print(f"错误: 数据目录不存在: {data_dir}", file=sys.stderr)
        sys.exit(1)

    # 执行验证
    verifier = DataIntegrityVerifier(data_dir)
    report = verifier.verify_all()

    # 保存报告
    output_path = Path(__file__).parent.parent / 'data_integrity_report.json'
    verifier.save_report(output_path)

    # 根据验证结果返回退出码
    if report['summary']['total_files_valid'] < report['summary']['total_files_expected']:
        print("\n⚠️  数据验证未通过：存在缺失或无效文件", file=sys.stderr)
        sys.exit(1)
    else:
        print("\n✓ 数据验证通过：所有文件完整有效")
        sys.exit(0)


if __name__ == '__main__':
    main()
