# Haze Quick Start Guide

## Installation

```bash
# Clone/navigate to hazetrade directory
cd /Users/zhaoleon/Downloads/hazetrade

# Install dependencies
pip install -r requirements.txt

# Make haze.py executable
chmod +x haze.py
```

## Quick Commands

### Check System Status
```bash
./haze.py info
```

### Validate pySFG Indicators
```bash
./haze.py validate-sfg --list
./haze.py validate-sfg
```

### Download Data
```bash
./haze.py download-data \
    --pairs BTC/USDT ETH/USDT SOL/USDT \
    --timerange 20240101- \
    --timeframes 5m 1h
```

### Run Backtest
```bash
./haze.py backtesting \
    --config config/config.haze.json \
    --strategy SFGStrategy
```

### Train Model (Placeholder)
```bash
./haze.py train \
    --pairs BTC/USDT ETH/USDT \
    --features ai_supertrend,fvg_gap,pd_bias
```

### Start Trading (Dry-run)
```bash
./haze.py trade \
    --config config/config.haze.json \
    --dry-run
```

## File Structure

```
hazetrade/
├── haze.py                     # Main CLI entry point ⭐
├── HAZE_CLI_USAGE.md          # Full usage documentation
├── HAZE_QUICKSTART.md         # This file
├── config/
│   ├── config.haze.json       # Main config
│   └── config.bitget.testnet.json
├── haze/
│   ├── indicators/            # pySFG indicators
│   │   ├── __init__.py       # Indicator registry
│   │   ├── supertrend.py
│   │   ├── fvg.py
│   │   └── pd_array.py
│   ├── models/               # m4promax ML models
│   │   └── m4promax.py      # Training interface
│   ├── strategy/            # Strategy classes
│   └── core/                # Core orchestration
└── freqtrade/              # Base Freqtrade framework
```

## Help

```bash
# General help
./haze.py --help

# Command-specific help
./haze.py train --help
./haze.py validate-sfg --help
```

## Next Steps

1. Read full documentation: `HAZE_CLI_USAGE.md`
2. Review architecture: `docs/haze-architecture.md`
3. Configure exchange: Edit `config/config.haze.json`
4. Develop strategy: `user_data/strategies/`

---

**Quick Reference**

| Command | Purpose |
|---------|---------|
| `info` | System information |
| `validate-sfg` | Check indicators |
| `train` | Train ML models |
| `trade` | Start trading |
| `backtesting` | Run backtest |
| `download-data` | Get historical data |
| `--help` | Show help |
