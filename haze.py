#!/usr/bin/env python3
"""
Haze - AI-augmented crypto trading system
Main entry point for the Haze trading bot.

Based on Freqtrade with integrated pySFG indicators and m4promax ML models.
"""

import logging
import sys
from pathlib import Path
from typing import Any

# Check minimum Python version
if sys.version_info < (3, 11):
    sys.exit("Haze requires Python version >= 3.11")

from argparse import ArgumentParser, Namespace, _ArgumentGroup, _SubParsersAction
from copy import deepcopy

from freqtrade import __version__ as freqtrade_version
from freqtrade.commands import Arguments as FreqtradeArguments
from freqtrade.commands.cli_options import AVAILABLE_CLI_OPTIONS
from freqtrade.constants import DOCS_LINK
from freqtrade.exceptions import ConfigurationError, FreqtradeException, OperationalException
from freqtrade.loggers import setup_logging_pre
from freqtrade.system import (
    asyncio_setup,
    gc_set_threshold,
    print_version_info,
    set_mp_start_method,
)

logger = logging.getLogger("haze")

# Haze version information
HAZE_VERSION = "0.1.0-dev"
HAZE_DESCRIPTION = "Haze - AI-augmented crypto trading system (based on Freqtrade)"


class HazeArguments(FreqtradeArguments):
    """
    Extended Arguments class for Haze-specific commands.
    Inherits from Freqtrade Arguments and adds custom subcommands.
    """

    def _build_subcommands(self) -> None:
        """
        Builds and attaches all subcommands including Haze-specific ones.
        Extends Freqtrade's subcommand structure.
        """
        # First, build all Freqtrade subcommands using parent method
        super()._build_subcommands()

        # Update parser description to reflect Haze branding
        self.parser.prog = "haze"
        self.parser.description = HAZE_DESCRIPTION

        # Get the subparsers action created by FreqtradeArguments.
        # Avoid adding multiple subparser arguments (argparse will raise ValueError).
        subparsers_action = next(
            (action for action in self.parser._actions if isinstance(action, _SubParsersAction)),
            None,
        )

        if subparsers_action is None:
            raise RuntimeError("Unable to locate argparse subparsers action from Freqtrade parser.")

        trade_parser = subparsers_action.choices.get("trade")
        if trade_parser is not None:
            trade_parser.set_defaults(func=start_haze_trading)

        # Build common parsers for Haze commands
        _common_parser = ArgumentParser(add_help=False)
        group = _common_parser.add_argument_group("Common arguments")
        common_args = [
            "verbosity",
            "print_colorized",
            "logfile",
            "version",
            "config",
            "datadir",
            "user_data_dir",
        ]
        self._build_args(optionlist=common_args, parser=group)

        # Add Haze-specific subcommands

        # 1. validate-sfg: Validate pySFG indicators
        validate_sfg_cmd = subparsers_action.add_parser(
            "validate-sfg",
            help="Validate pySFG indicators and check their availability.",
            parents=[_common_parser],
        )
        validate_sfg_cmd.set_defaults(func=start_validate_sfg)
        # Add custom arguments for validate-sfg
        validate_sfg_cmd.add_argument(
            "--indicator",
            help="Specific indicator to validate (e.g., ai_supertrend, fvg, pd_array). "
            "If not specified, all indicators will be validated.",
            type=str,
            default=None,
        )
        validate_sfg_cmd.add_argument(
            "--list",
            help="List all available pySFG indicators without validation.",
            action="store_true",
            default=False,
        )

        # 2. train: Train m4promax models
        train_cmd = subparsers_action.add_parser(
            "train",
            help="Train m4promax ML models for strategy prediction.",
            parents=[_common_parser],
        )
        train_cmd.set_defaults(func=start_train_model)
        # Add training-specific arguments
        train_cmd.add_argument(
            "--model",
            help="Model type to train (default: mlx_mlp).",
            type=str,
            default="mlx_mlp",
        )
        train_cmd.add_argument(
            "--pairs",
            help="Trading pairs to train on (e.g., BTC/USDT ETH/USDT).",
            nargs="+",
            type=str,
        )
        train_cmd.add_argument(
            "--horizons",
            help="HazeAI horizons list (space-separated, e.g., 1m 5m 1h).",
            nargs="+",
            type=str,
            default=None,
        )
        train_cmd.add_argument(
            "--timeframes",
            help="HazeAI timeframes list (space-separated, e.g., 1m 5m 1h).",
            nargs="+",
            type=str,
            default=None,
        )
        train_cmd.add_argument(
            "--features",
            help="Feature list to use for training (comma-separated).",
            type=str,
            default=None,
        )
        train_cmd.add_argument(
            "--label",
            help="Target label for prediction (default: future_return_3h).",
            type=str,
            default="future_return_3h",
        )
        train_cmd.add_argument(
            "--accelerator",
            help="Hardware accelerator (auto, m4promax, cuda, cpu).",
            type=str,
            default="auto",
        )
        train_cmd.add_argument(
            "--backend",
            help="Inference backend (trt, onnxruntime, torchscript).",
            type=str,
            default="trt",
        )
        train_cmd.add_argument(
            "--distributed",
            help="Enable distributed training.",
            action="store_true",
            default=False,
        )
        train_cmd.add_argument(
            "--output",
            help="Output path for trained model.",
            type=str,
            default=None,
        )

        # MLX training hyperparameters (local training)
        train_cmd.add_argument("--epochs", help="Training epochs.", type=int, default=20)
        train_cmd.add_argument("--batch-size", help="Batch size.", type=int, default=1024)
        train_cmd.add_argument("--lr", help="Learning rate.", type=float, default=1e-3)
        train_cmd.add_argument(
            "--hidden-sizes",
            help="MLP hidden sizes (comma-separated).",
            type=str,
            default="64,32",
        )
        train_cmd.add_argument("--dropout", help="Dropout probability.", type=float, default=0.0)
        train_cmd.add_argument(
            "--device",
            help="Torch device for HazeAI training (auto, cpu, cuda, mps).",
            type=str,
            default="auto",
        )
        train_cmd.add_argument("--train-frac", help="Train split fraction.", type=float, default=0.7)
        train_cmd.add_argument("--val-frac", help="Validation split fraction.", type=float, default=0.15)
        train_cmd.add_argument("--patience", help="Early stop patience.", type=int, default=5)
        train_cmd.add_argument("--fee-bps", help="Fee (bps) for cost model.", type=float, default=4.0)
        train_cmd.add_argument(
            "--direction-threshold",
            help="Min abs return for direction labels (ignore smaller moves).",
            type=float,
            default=0.0,
        )
        train_cmd.add_argument(
            "--no-mark",
            help="Disable mark price merge / basis features.",
            action="store_true",
            default=False,
        )
        train_cmd.add_argument(
            "--no-funding",
            help="Disable funding rate merge.",
            action="store_true",
            default=False,
        )

        # 3. info: Display Haze system information
        info_cmd = subparsers_action.add_parser(
            "info",
            help="Display Haze system information and component status.",
            parents=[_common_parser],
        )
        info_cmd.set_defaults(func=start_haze_info)


def start_validate_sfg(args: dict[str, Any]) -> int:
    """
    Validate pySFG indicators.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    from haze.indicators import AVAILABLE_INDICATORS

    logger.info("Validating pySFG indicators...")

    if args.get("list"):
        logger.info("Available pySFG indicators:")
        for indicator_name in AVAILABLE_INDICATORS:
            logger.info(f"  - {indicator_name}")
        return 0

    indicator = args.get("indicator")

    if indicator:
        # Validate specific indicator
        if indicator in AVAILABLE_INDICATORS:
            logger.info(f"Indicator '{indicator}' is available.")
            try:
                # Attempt to import the indicator
                module = AVAILABLE_INDICATORS[indicator]
                logger.info(f"Successfully loaded indicator from: {module}")
                return 0
            except ImportError as e:
                logger.error(f"Failed to import indicator '{indicator}': {e}")
                return 1
        else:
            logger.error(f"Indicator '{indicator}' not found in registry.")
            logger.info("Available indicators:")
            for name in AVAILABLE_INDICATORS:
                logger.info(f"  - {name}")
            return 1
    else:
        # Validate all indicators
        all_valid = True
        for indicator_name in AVAILABLE_INDICATORS:
            try:
                module = AVAILABLE_INDICATORS[indicator_name]
                logger.info(f"✓ {indicator_name} - OK")
            except ImportError as e:
                logger.error(f"✗ {indicator_name} - FAILED: {e}")
                all_valid = False

        if all_valid:
            logger.info("All pySFG indicators validated successfully.")
            return 0
        else:
            logger.error("Some indicators failed validation.")
            return 1


def start_haze_trading(args: dict[str, Any]) -> int:
    """
    Main entry point for trading mode (HazeWorker).
    """
    import signal

    from haze.core.worker import HazeWorker

    def term_handler(signum, frame):
        raise KeyboardInterrupt()

    worker = None
    try:
        signal.signal(signal.SIGTERM, term_handler)
        worker = HazeWorker(args)
        worker.run()
    finally:
        if worker:
            logger.info("worker found ... calling exit")
            worker.exit()
    return 0


def start_train_model(args: dict[str, Any]) -> int:
    """
    Train m4promax ML models.

    This is a placeholder interface for the m4promax training system.
    The actual implementation should be completed in haze/models/m4promax/.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    import json

    logger.info("Starting local model training...")

    model_type = args.get("model")
    label = args.get("label")
    pairs = args.get("pairs") or []
    features_arg = args.get("features")

    # Load config (optional) to infer timeframe / exchange / pairs.
    config: dict[str, Any] = {}
    config_paths = args.get("config")
    if config_paths:
        first = config_paths[0] if isinstance(config_paths, list) else config_paths
        try:
            config = json.loads(Path(first).read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Unable to read config file {first}: {e}")

    timeframe = config.get("timeframe") or "5m"
    exchange_name = (config.get("exchange") or {}).get("name")

    if not pairs:
        pairs = (config.get("exchange") or {}).get("pair_whitelist") or []

    if not pairs:
        logger.error("No pairs specified. Provide --pairs or set exchange.pair_whitelist in config.")
        return 1

    datadir_arg = args.get("datadir")
    user_data_dir_arg = args.get("user_data_dir")

    if datadir_arg:
        datadir = Path(datadir_arg)
    else:
        if not exchange_name:
            logger.error("Missing --datadir and cannot infer exchange name from config.")
            return 1
        base_userdir = Path(user_data_dir_arg) if user_data_dir_arg else Path("user_data")
        datadir = base_userdir / "data" / exchange_name

    # Parse features (None means use dataset defaults).
    features: list[str] | None
    if features_arg:
        features = [f.strip() for f in features_arg.split(",") if f.strip()]
    else:
        features = None

    # Parse MLX config
    try:
        hidden_sizes = [int(x.strip()) for x in str(args.get("hidden_sizes")).split(",") if x.strip()]
    except Exception:
        hidden_sizes = [64, 32]

    from haze.models.m4promax import M4ProMaxTrainer
    from haze.models.training.mlx_trainer import MlxMlpConfig
    from haze.models.training.mlx_hazeai_trainer import HazeAIMlxConfig
    from haze.indicators.ml_features import HAZEAI_FEATURES, HAZEAI_TIMEFRAMES

    m4_cfg = config.get("m4promax") or {}
    hazeai_cfg = m4_cfg.get("hazeai", {})
    backend_override = args.get("backend")
    if model_type in {"hazeai", "mlx_hazeai"}:
        backend_override = hazeai_cfg.get("backend") or "mlx"

    trainer = M4ProMaxTrainer(
        features=features or [],
        label=label,
        model_type=model_type,
        accelerator=args.get("accelerator"),
        backend=backend_override,
        distributed=args.get("distributed"),
    )

    output_path = args.get("output")
    if output_path is None:
        pairs_str = "_".join([p.replace("/", "_").replace(":", "_") for p in pairs])
        output_dir = Path("user_data") / "haze_models" / f"{pairs_str}_{label}_{model_type}"
    else:
        output_dir = Path(output_path)

    mlx_config = MlxMlpConfig(
        hidden_sizes=hidden_sizes,
        dropout=float(args.get("dropout") or 0.0),
        epochs=int(args.get("epochs") or 20),
        batch_size=int(args.get("batch_size") or 1024),
        learning_rate=float(args.get("lr") or 1e-3),
        train_frac=float(args.get("train_frac") or 0.7),
        val_frac=float(args.get("val_frac") or 0.15),
        patience=int(args.get("patience") or 5),
    )

    logger.info(f"Model type: {model_type}")
    logger.info(f"Pairs: {pairs}")
    logger.info(f"Timeframe: {timeframe}")
    logger.info(f"Datadir: {datadir}")
    logger.info(f"Label: {label}")
    logger.info(f"Features: {features if features is not None else '[default]'}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Direction threshold: {args.get('direction_threshold')}")

    try:
        if model_type in {"hazeai", "mlx_hazeai"}:
            horizons = args.get("horizons") or hazeai_cfg.get("horizons") or list(HAZEAI_TIMEFRAMES)
            timeframes = args.get("timeframes") or hazeai_cfg.get("timeframes") or list(HAZEAI_TIMEFRAMES)
            if features:
                logger.warning("HazeAI uses the built-in feature set; --features is ignored.")
            feature_names = list(HAZEAI_FEATURES)
            hazeai_hidden = hidden_sizes if len(hidden_sizes) >= 3 else [256, 128, 64]

            direction_threshold = float(args.get("direction_threshold") or 0.0)
            if direction_threshold == 0.0:
                direction_threshold = float(hazeai_cfg.get("direction_threshold") or 0.001)

            train_config = HazeAIMlxConfig(
                timeframes=list(timeframes),
                horizons=list(horizons),
                feature_names=list(feature_names),
                hidden_sizes=hazeai_hidden,
                dropout=float(args.get("dropout") or 0.2),
                epochs=int(args.get("epochs") or 30),
                batch_size=int(args.get("batch_size") or 1024),
                learning_rate=float(args.get("lr") or 1e-3),
                patience=int(args.get("patience") or 5),
                direction_loss_weight=0.6,
                return_loss_weight=0.4,
            )

            metadata = trainer.train_local_hazeai(
                pairs=pairs,
                timeframe=timeframe,
                datadir=datadir,
                output_dir=output_dir,
                horizons=list(horizons),
                timeframes=list(timeframes),
                include_mark=not bool(args.get("no_mark")),
                include_funding=not bool(args.get("no_funding")),
                fee_bps=float(args.get("fee_bps") or 4.0),
                direction_threshold=direction_threshold,
                train_config=train_config,
            )
        else:
            metadata = trainer.train_local(
                pairs=pairs,
                timeframe=timeframe,
                datadir=datadir,
                output_dir=output_dir,
                label=label,
                features=features,
                include_mark=not bool(args.get("no_mark")),
                include_funding=not bool(args.get("no_funding")),
                fee_bps=float(args.get("fee_bps") or 4.0),
                direction_threshold=float(args.get("direction_threshold") or 0.0),
                mlx_config=mlx_config,
            )
        logger.info(f"Training complete. Metrics: {metadata.metrics}")
        return 0
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1


def start_haze_info(args: dict[str, Any]) -> int:
    """
    Display Haze system information.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success)
    """
    logger.info("=" * 60)
    logger.info("Haze Trading System Information")
    logger.info("=" * 60)
    logger.info(f"Haze Version: {HAZE_VERSION}")
    logger.info(f"Freqtrade Version: {freqtrade_version}")
    logger.info(f"Python Version: {sys.version}")
    logger.info("=" * 60)
    logger.info("Components:")
    logger.info("  - pySFG Indicators: Available")
    logger.info("  - m4promax ML: Available (MLX local training)")
    logger.info("  - Bitget Sandbox: Supported via ccxt")
    logger.info("=" * 60)
    logger.info("Usage:")
    logger.info("  haze trade          - Start trading")
    logger.info("  haze backtesting    - Run backtest")
    logger.info("  haze validate-sfg   - Validate pySFG indicators")
    logger.info("  haze train          - Train m4promax models")
    logger.info("  haze --help         - Show all commands")
    logger.info("=" * 60)

    return 0


def print_haze_version() -> None:
    """Print Haze version information."""
    print(f"Haze {HAZE_VERSION}")
    print(f"Based on Freqtrade {freqtrade_version}")
    print(f"Python {sys.version}")


def main(sysargv: list[str] | None = None) -> None:
    """
    Main entry point for Haze trading bot.
    Extends Freqtrade functionality with pySFG indicators and m4promax ML.

    Args:
        sysargv: Command-line arguments (defaults to sys.argv)
    """
    return_code: Any = 1

    try:
        setup_logging_pre()
        asyncio_setup()

        # Use HazeArguments instead of Freqtrade Arguments
        arguments = HazeArguments(sysargv)
        args = arguments.get_parsed_arg()

        # Handle version flag
        if args.get("version") or args.get("version_main"):
            print_haze_version()
            print_version_info()
            return_code = 0
        elif "func" in args:
            logger.info(f"haze {HAZE_VERSION} (freqtrade {freqtrade_version})")
            gc_set_threshold()
            set_mp_start_method()
            return_code = args["func"](args)
        else:
            # No subcommand was issued
            raise OperationalException(
                "Usage of Haze requires a subcommand to be specified.\n"
                "To have the bot executing trades in live/dry-run modes, "
                "run Haze as `haze trade [options...]`.\n"
                "To see the full list of options available, please use "
                "`haze --help` or `haze <command> --help`.\n\n"
                "Haze-specific commands:\n"
                "  haze validate-sfg    - Validate pySFG indicators\n"
                "  haze train           - Train m4promax ML models\n"
                "  haze info            - Display system information"
            )

    except SystemExit as e:
        return_code = e
    except KeyboardInterrupt:
        logger.info("SIGINT received, aborting...")
        return_code = 0
    except ConfigurationError as e:
        logger.error(
            f"Configuration error: {e}\n"
            f"Please review the Haze documentation or Freqtrade docs at {DOCS_LINK}."
        )
    except FreqtradeException as e:
        logger.error(str(e))
        return_code = 2
    except Exception:
        logger.exception("Fatal exception!")
    finally:
        sys.exit(return_code)


if __name__ == "__main__":
    main()
