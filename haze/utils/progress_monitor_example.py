"""
HazeTrade 进度监控器使用示例

展示如何在实际训练脚本中集成 DetailedProgressMonitor
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from haze.utils.progress_monitor import DetailedProgressMonitor
import time
import random

def train_model_with_monitor():
    """
    完整的训练流程示例（集成进度监控）
    """
    # 训练超参数
    total_epochs = 10
    total_batches_per_epoch = 50
    batch_size = 32
    
    # 创建监控器
    monitor = DetailedProgressMonitor(
        total_epochs=total_epochs,
        total_batches_per_epoch=total_batches_per_epoch,
        batch_size=batch_size,
        model_name="HazeAI Crypto Predictor (LoRA)",
        log_level="INFO",
    )
    
    # 启动训练
    monitor.start_training()
    
    try:
        # 训练循环
        for epoch in range(1, total_epochs + 1):
            monitor.start_epoch(epoch)
            
            for batch in range(1, total_batches_per_epoch + 1):
                # 模拟训练步骤
                train_loss = simulate_training_step()
                
                # 每10个batch验证一次
                if batch % 10 == 0:
                    val_loss = simulate_validation()
                else:
                    val_loss = None
                
                # 更新监控器
                metrics = {
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_accuracy': 0.6 + (epoch / 20.0),
                    'val_accuracy': 0.58 + (epoch / 20.0) if val_loss else None,
                    'train_mae': 0.015 - (epoch / 500.0),
                    'val_mae': 0.017 - (epoch / 500.0) if val_loss else None,
                    'sharpe_ratio': 1.0 + (epoch / 10.0),
                    'win_rate': 0.55 + (epoch / 50.0),
                }
                
                monitor.update_batch(epoch, batch, metrics)
                
                # 模拟训练耗时
                time.sleep(0.05)
            
            # Epoch结束（验证）
            val_metrics = {
                'val_loss': simulate_validation(),
                'val_accuracy': 0.58 + (epoch / 20.0),
                'val_mae': 0.017 - (epoch / 500.0),
            }
            monitor.end_epoch(epoch, val_metrics=val_metrics)
    
    finally:
        # 确保清理资源
        monitor.finish_training()

def simulate_training_step():
    """模拟训练步骤，返回Loss"""
    return random.uniform(0.3, 0.8)

def simulate_validation():
    """模拟验证步骤，返回Loss"""
    return random.uniform(0.35, 0.85)

if __name__ == '__main__':
    print("HazeTrade 进度监控器集成示例\n")
    train_model_with_monitor()
    print("\n✅ 示例完成！")
