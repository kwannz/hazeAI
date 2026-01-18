# Haze CLI Usage Guide

## Overview

`haze.py` is the main entry point for the Haze AI-augmented crypto trading system. It extends Freqtrade functionality with integrated pySFG indicators and m4promax ML models.

## Installation

Before using Haze, ensure all dependencies are installed:

```bash
pip install -r requirements.txt
```

## Basic Usage

```bash
# Make executable (Unix/Linux/macOS)
chmod +x haze.py

# Run Haze
./haze.py <command> [options]

# Or use Python directly
python haze.py <command> [options]
```

## Available Commands

### 1. Standard Freqtrade Commands

All standard Freqtrade commands are supported:

#### Trading
```bash
# Start live/dry-run trading
haze.py trade --config config/config.haze.json --strategy SFGStrategy

# Dry-run mode (paper trading)
haze.py trade --config config/config.haze.json --dry-run
```

#### Backtesting
```bash
# Run backtest
haze.py backtesting --config config/config.haze.json --strategy SFGStrategy

# Backtest with specific timerange
haze.py backtesting --config config/config.haze.json --strategy SFGStrategy \
    --timerange 20231201-20231231

# Show backtest results
haze.py backtesting-show --export-filename user_data/backtest_results/backtest-result-2024-01-01.json
```

#### Hyperparameter Optimization
```bash
# Run hyperopt
haze.py hyperopt --config config/config.haze.json --strategy SFGStrategy \
    --hyperopt-loss SharpeHyperOptLoss --epochs 100

# List hyperopt results
haze.py hyperopt-list --best

# Show specific hyperopt result
haze.py hyperopt-show --best
```

#### Data Management
```bash
# Download historical data
haze.py download-data --config config/config.haze.json --pairs BTC/USDT ETH/USDT \
    --timerange 20240101- --timeframes 5m 15m 1h

# List available data
haze.py list-data --config config/config.haze.json

# Convert data formats
haze.py convert-data --format-from json --format-to feather
```

#### Strategy Management
```bash
# List available strategies
haze.py list-strategies --user-data-dir user_data

# Create new strategy from template
haze.py new-strategy --strategy MyCustomStrategy

# Update strategy to latest version
haze.py strategy-updater --strategy SFGStrategy
```

#### Analysis & Plotting
```bash
# Plot dataframe with indicators
haze.py plot-dataframe --config config/config.haze.json --strategy SFGStrategy \
    --pairs BTC/USDT --indicators1 ai_supertrend fvg_gap

# Plot profit
haze.py plot-profit --config config/config.haze.json
```

#### Information Commands
```bash
# List exchanges
haze.py list-exchanges

# List pairs for an exchange
haze.py list-pairs --exchange bitget --quote USDT

# List timeframes
haze.py list-timeframes --exchange bitget
```

---

### 2. Haze-Specific Commands

#### validate-sfg: Validate pySFG Indicators

Verify that all pySFG indicators are properly installed and functional.

```bash
# Validate all indicators
haze.py validate-sfg

# Validate specific indicator
haze.py validate-sfg --indicator ai_supertrend

# List available indicators
haze.py validate-sfg --list
```

**Options:**
- `--indicator <name>`: Validate specific indicator (e.g., ai_supertrend, fvg, pd_array)
- `--list`: List all available pySFG indicators without validation
- `--config <path>`: Optional config file
- `--verbosity <level>`: Logging verbosity (0-3)

**Example Output:**
```
INFO - Validating pySFG indicators...
INFO - ✓ ai_supertrend - OK
INFO - ✓ fvg - OK
INFO - ✓ pd_array - OK
INFO - All pySFG indicators validated successfully.
```

---

#### train: Train m4promax ML Models

Train machine learning models for trading strategy prediction.

```bash
# Basic training
haze.py train --pairs BTC/USDT ETH/USDT

# Full training with all options
haze.py train \
    --model m4promax \
    --pairs BTC/USDT ETH/USDT SOL/USDT \
    --features ai_supertrend,fvg_gap,pd_bias,vb_score \
    --label future_return_3h \
    --accelerator m4promax \
    --backend trt \
    --distributed \
    --output models/crypto_3h_m4promax.model
```

**Options:**
- `--model <type>`: Model type to train (default: m4promax)
- `--pairs <pairs...>`: Trading pairs to train on (e.g., BTC/USDT ETH/USDT)
- `--features <list>`: Comma-separated feature list for training
- `--label <name>`: Target label for prediction (default: future_return_3h)
- `--accelerator <type>`: Hardware accelerator (auto, m4promax, cuda, cpu)
- `--backend <type>`: Inference backend (trt, onnxruntime, torchscript)
- `--distributed`: Enable distributed training (DDP)
- `--output <path>`: Output path for trained model

**Supported Accelerators:**
- `auto`: Auto-detect available hardware
- `m4promax`: Custom m4promax AI chip
- `cuda`: NVIDIA GPU
- `cpu`: CPU-only training

**Supported Backends:**
- `trt`: TensorRT (NVIDIA GPUs)
- `onnxruntime`: ONNX Runtime (cross-platform)
- `torchscript`: PyTorch TorchScript

**Note:** 当前实现为本地 MLX 训练/推理接口，训练数据需来自本地缓存。

---

#### info: Display System Information

Show Haze system information, component status, and quick usage guide.

```bash
# Display system information
haze.py info
```

**Example Output:**
```
============================================================
Haze Trading System Information
============================================================
Haze Version: 0.1.0-dev
Freqtrade Version: 2026.1-dev
Python Version: 3.14.2
============================================================
Components:
  - pySFG Indicators: Available
  - m4promax ML: Available (MLX local training)
  - Bitget Sandbox: Supported via ccxt
============================================================
Usage:
  haze trade          - Start trading
  haze backtesting    - Run backtest
  haze validate-sfg   - Validate pySFG indicators
  haze train          - Train m4promax models
  haze --help         - Show all commands
============================================================
```

---

## Configuration

### Basic Config (config.haze.json)

```json
{
  "exchange": {
    "name": "bitget",
    "key": "your-api-key",
    "secret": "your-api-secret",
    "password": "your-api-password",
    "sandbox": true
  },
  "dry_run": true,
  "stake_currency": "USDT",
  "stake_amount": 100,
  "tradable_balance_ratio": 0.99,
  "fiat_display_currency": "USD",
  "timeframe": "5m",
  "dry_run_wallet": 1000,
  "max_open_trades": 3,
  "strategy": "SFGStrategy",
  "user_data_dir": "user_data",
  "datadir": "user_data/data/bitget"
}
```

### Bitget Testnet Config (config.bitget.testnet.json)

```json
{
  "exchange": {
    "name": "bitget",
    "sandbox": true,
    "key": "testnet-api-key",
    "secret": "testnet-api-secret",
    "password": "testnet-api-password",
    "urls": {
      "api": "https://api.bitget.com"
    }
  },
  "dry_run": false,
  "trading_mode": "futures",
  "margin_mode": "isolated"
}
```

## Common Workflows

### 1. Initial Setup

```bash
# Create user directory structure
haze.py create-userdir --userdir user_data

# Generate configuration file
haze.py new-config

# Download initial data
haze.py download-data --config config/config.haze.json \
    --pairs BTC/USDT ETH/USDT SOL/USDT \
    --timerange 20240101- --timeframes 5m 1h
```

### 2. Strategy Development

```bash
# Validate indicators
haze.py validate-sfg --list

# Create new strategy
haze.py new-strategy --strategy MyStrategy --template minimal

# Backtest strategy
haze.py backtesting --config config/config.haze.json --strategy MyStrategy

# Analyze results
haze.py backtesting-analysis --config config/config.haze.json
```

### 3. Model Training & Deployment

```bash
# Train m4promax model
haze.py train --pairs BTC/USDT --features ai_supertrend,fvg_gap,pd_bias

# Test with dry-run
haze.py trade --config config/config.haze.json --dry-run

# Deploy to testnet
haze.py trade --config config/config.bitget.testnet.json
```

### 4. Live Trading

```bash
# Validate configuration
haze.py show-config --config config/config.haze.json

# Start trading with webserver
haze.py trade --config config/config.haze.json

# Monitor via webserver UI (separate terminal)
haze.py webserver --config config/config.haze.json
```

## Environment Variables

```bash
# Set custom user data directory
export FREQTRADE_USER_DATA_DIR=/path/to/user_data

# Set log level
export LOG_LEVEL=INFO

# Enable debug mode
export DEBUG=1
```

## Version Information

```bash
# Display version
haze.py --version

# Display detailed version info
haze.py info
```

## Help

```bash
# General help
haze.py --help

# Command-specific help
haze.py trade --help
haze.py validate-sfg --help
haze.py train --help
```

## Architecture

```
haze.py
├── Inherits all Freqtrade commands
├── Extends with HazeArguments class
└── Adds custom commands:
    ├── validate-sfg (indicator validation)
    ├── train (m4promax training)
    └── info (system information)
```

## Python Version Requirements

- **Minimum**: Python 3.11
- **Recommended**: Python 3.14+

## Dependencies

Core dependencies are managed through:
- `requirements.txt` - Core trading dependencies
- `requirements-freqai.txt` - ML/AI dependencies
- `requirements-hyperopt.txt` - Hyperparameter optimization
- `requirements-plot.txt` - Plotting capabilities

## Troubleshooting

### Missing Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# Install ML dependencies
pip install -r requirements-freqai.txt

# Install all dependencies
pip install -r requirements-dev.txt
```

### Import Errors

If you encounter `ModuleNotFoundError`, ensure:
1. Virtual environment is activated
2. All dependencies are installed
3. PYTHONPATH includes the Haze directory

```bash
export PYTHONPATH=/Users/zhaoleon/Downloads/hazetrade:$PYTHONPATH
```

### Configuration Issues

```bash
# Validate configuration
haze.py show-config --config config/config.haze.json

# Test configuration with dry-run
haze.py trade --config config/config.haze.json --dry-run
```

## Development

### Adding New Indicators

1. Create indicator module in `haze/indicators/`
2. Register in `haze/indicators/__init__.py` AVAILABLE_INDICATORS
3. Validate with `haze.py validate-sfg`

### Extending CLI

Edit `haze.py` and add new subcommands in `HazeArguments._build_subcommands()`.

## Documentation

- **Freqtrade Docs**: https://www.freqtrade.io/
- **Project README**: See CLAUDE.md for architecture details
- **This Guide**: HAZE_CLI_USAGE.md

## License

Inherits Freqtrade's GPL-3.0 License.

---

**Last Updated**: 2026-01-17
**Haze Version**: 0.1.0-dev
**Based on Freqtrade**: 2026.1-dev
