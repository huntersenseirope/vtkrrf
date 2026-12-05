#!/usr/bin/env python
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-

"""
PCB Future Forecast V4
======================

模型结构
--------
1. T+1 日度价格模型：
   使用 T-1 日收盘后已知的数据预测 T 日收盘价。
   历史预测点严格按照目标交易日期与 K 线对齐。

2. T+H 中短期模型：
   默认 H=5，用于预测：
   - 未来 H 日绝对收益；
   - 未来 H 日 PCB 同行超额收益；
   - 未来 H 日跑赢同行概率；
   - Bullish / Neutral / Bearish 状态。

防止未来数据泄漏
----------------
在信号日 T：
- T+1 模型只使用 next_target_date <= T 的训练样本；
- T+H 模型只使用 target_date <= T 的训练样本。

默认输出目录
------------
数据库所在目录/pcb_future_forecast_v4_output

本程序仅用于量化研究，不构成投资建议。
"""

from __future__ import annotations

import argparse
import re
import traceback
import warnings
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import Patch, Rectangle
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "DejaVu Sans"

EPS = 1e-12
SCRIPT_DIR = Path(__file__).resolve().parent


PCB_UNIVERSE = [
    "600183",
    "002384",
    "002916",
    "002463",
    "300476",
    "002938",
    "600176",
    "301377",
    "000657",
    "603256",
    "301526",
    "603228",
    "688183",
    "000988",
    "301217",
    "002080",
    "002636",
]


MODEL_FEATURES = [
    "ret_1d",
    "momentum_5",
    "momentum_10",
    "momentum_20",
    "momentum_60",
    "relative_momentum_20",
    "momentum_20_cs_rank",
    "breakout_60",
    "breakout_60_cs_rank",
    "position_20_60",
    "close_ma5_gap",
    "close_ma20_gap",
    "close_ma60_gap",
    "ma5_ma20_gap",
    "ma20_ma60_gap",
    "turnover_z20",
    "turnover_ratio_5_20",
    "volume_price_trend_5",
    "turnover_cs_rank",
    "volatility_5",
    "volatility_20",
    "volatility_20_cs_rank",
    "drawdown_20",
    "amihud_20",
    "macd_hist",
    "rsi_14",
]


STATUS_ENGLISH = {
    "相对偏多": "Bullish",
    "相对中性偏多": "Moderately Bullish",
    "相对中性": "Neutral",
    "相对偏空": "Bearish",
}


MA_STATUS_ENGLISH = {
    "均线多头排列": "Bullish MA Alignment",
    "均线空头排列": "Bearish MA Alignment",
    "均线交织": "Mixed MA Alignment",
    "数据不足": "Insufficient Data",
}


# =========================================================
# 通用工具
# =========================================================

def normalize_code(value) -> str | None:
    if pd.isna(value):
        return None

    matches = re.findall(r"\d{6}", str(value))
    return matches[-1] if matches else None


def safe_pct_change(
    series: pd.Series,
    periods: int,
) -> pd.Series:
    return series.pct_change(
        periods=periods,
        fill_method=None,
    )


def rolling_zscore(
    series: pd.Series,
    window: int,
    min_periods: int,
) -> pd.Series:
    rolling_mean = series.rolling(
        window=window,
        min_periods=min_periods,
    ).mean()

    rolling_std = series.rolling(
        window=window,
        min_periods=min_periods,
    ).std()

    return (
        series - rolling_mean
    ) / (
        rolling_std + EPS
    )


def calculate_rsi(
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    difference = close.diff()
    gains = difference.clip(lower=0)
    losses = -difference.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    relative_strength = (
        average_gain
        / (average_loss + EPS)
    )

    return 100 - (
        100 / (1 + relative_strength)
    )


def format_pct(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.2%}"


def format_number(
    value,
    digits: int = 4,
) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def safe_filename(value: str) -> str:
    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(value),
    )


# =========================================================
# 命令行参数
# =========================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "PCB Future Forecast V4: "
            "T-1 predicts T daily close"
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 数据库路径。",
    )

    parser.add_argument(
        "--output-path",
        "--out-dir",
        dest="output_path",
        default=None,
        help="输出目录。",
    )

    parser.add_argument(
        "--start",
        default="2021-01-01",
        help="Walk-forward 预测开始日期。",
    )

    parser.add_argument(
        "--end",
        default=None,
        help="结束日期，默认使用数据库最新日期。",
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="中短期信号周期，不影响 T+1 紫色线。",
    )

    parser.add_argument(
        "--min-train-samples",
        type=int,
        default=500,
        help="最低训练样本数。",
    )

    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=10.0,
        help="Ridge 正则化参数。",
    )

    parser.add_argument(
        "--logistic-c",
        type=float,
        default=0.20,
        help="逻辑回归 C 参数。",
    )

    parser.add_argument(
        "--split-date",
        default="2025-01-01",
        help="样本外评估开始日期。",
    )

    parser.add_argument(
        "--prediction-chart-days",
        type=int,
        default=250,
        help="收益图、概率图显示天数。",
    )

    parser.add_argument(
        "--kline-days",
        type=int,
        default=180,
        help="K线图显示天数。",
    )

    parser.add_argument(
        "--chart-dpi",
        type=int,
        default=160,
        help="图片 DPI。",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=17,
        help="控制台显示股票数量。",
    )

    return parser.parse_args()


def validate_arguments(
    arguments: argparse.Namespace,
) -> None:
    if arguments.horizon <= 0:
        raise ValueError("--horizon 必须大于 0。")

    if arguments.min_train_samples < 100:
        raise ValueError(
            "--min-train-samples 不应小于 100。"
        )

    if arguments.ridge_alpha <= 0:
        raise ValueError(
            "--ridge-alpha 必须大于 0。"
        )

    if arguments.logistic_c <= 0:
        raise ValueError(
            "--logistic-c 必须大于 0。"
        )

    if arguments.kline_days < 60:
        raise ValueError(
            "--kline-days 不应小于 60。"
        )

    start_date = pd.Timestamp(arguments.start)
    pd.Timestamp(arguments.split_date)

    if arguments.end:
        end_date = pd.Timestamp(arguments.end)

        if end_date < start_date:
            raise ValueError(
                "--end 不能早于 --start。"
            )


# =========================================================
# 数据库和路径
# =========================================================

def resolve_input_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()

    if path.is_absolute():
        return path.resolve()

    current_candidate = (
        Path.cwd() / path
    ).resolve()

    script_candidate = (
        SCRIPT_DIR / path
    ).resolve()

    if current_candidate.exists():
        return current_candidate

    if script_candidate.exists():
        return script_candidate

    return current_candidate


def find_database(
    database_argument: str | None,
) -> Path:
    if database_argument:
        database_path = resolve_input_path(
            database_argument
        )

        if not database_path.is_file():
            raise FileNotFoundError(
                f"找不到数据库：{database_path}"
            )

        return database_path

    candidates = [
        (
            Path.home()
            / "Desktop"
            / "Financial-API"
            / "data"
            / "market.duckdb"
        ),
        SCRIPT_DIR / "data" / "market.duckdb",
        SCRIPT_DIR / "market.duckdb",
        Path.cwd() / "data" / "market.duckdb",
        Path.cwd() / "market.duckdb",
        SCRIPT_DIR.parent / "data" / "market.duckdb",
    ]

    checked: list[Path] = []

    for candidate in candidates:
        candidate = (
            candidate.expanduser().resolve()
        )

        if candidate in checked:
            continue

        checked.append(candidate)

        if candidate.is_file():
            return candidate

    checked_text = "\n".join(
        f"- {path}"
        for path in checked
    )

    raise FileNotFoundError(
        "没有找到 market.duckdb。\n"
        f"已检查：\n{checked_text}\n"
        "请使用 --db 指定数据库路径。"
    )


def resolve_output_path(
    output_argument: str | None,
    database_path: Path,
) -> Path:
    if not output_argument:
        return (
            database_path.parent
            / "pcb_future_forecast_v4_output"
        ).resolve()

    output_path = Path(
        output_argument
    ).expanduser()

    if output_path.is_absolute():
        return output_path.resolve()

    return (
        SCRIPT_DIR / output_path
    ).resolve()


def check_database(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    table_result = connection.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE LOWER(table_name) = 'v_daily_qfq'
        """
    ).fetchdf()

    if table_result.empty:
        raise RuntimeError(
            "数据库中不存在 v_daily_qfq。"
        )

    required_columns = {
        "thscode",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "turnover",
    }

    column_result = connection.execute(
        """
        SELECT LOWER(column_name) AS column_name
        FROM information_schema.columns
        WHERE LOWER(table_name) = 'v_daily_qfq'
        """
    ).fetchdf()

    available_columns = set(
        column_result["column_name"].tolist()
    )

    missing_columns = sorted(
        required_columns - available_columns
    )

    if missing_columns:
        raise RuntimeError(
            "v_daily_qfq 缺少字段："
            + ", ".join(missing_columns)
        )


def load_universe_daily(
    connection: duckdb.DuckDBPyConnection,
    codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    warmup_start = (
        pd.Timestamp(start_date)
        - pd.Timedelta(days=500)
    ).strftime("%Y-%m-%d")

    placeholders = ", ".join(
        ["?"] * len(codes)
    )

    sql = f"""
        SELECT
            thscode,
            date,
            open,
            high,
            low,
            close,
            volume,
            turnover
        FROM v_daily_qfq
        WHERE CAST(date AS DATE) >= CAST(? AS DATE)
          AND CAST(date AS DATE) <= CAST(? AS DATE)
          AND regexp_extract(
                CAST(thscode AS VARCHAR),
                '[0-9]{{6}}'
              ) IN ({placeholders})
        ORDER BY date, thscode
    """

    parameters = [
        warmup_start,
        end_date,
        *codes,
    ]

    print("\n正在读取日线数据……")

    data = connection.execute(
        sql,
        parameters,
    ).fetchdf()

    if data.empty:
        raise RuntimeError(
            "行情数据为空，请检查数据库和日期。"
        )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    )

    data["code"] = data["thscode"].map(
        normalize_code
    )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "turnover",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna(
        subset=[
            "code",
            "date",
            "open",
            "high",
            "low",
            "close",
        ]
    ).copy()

    data = data.loc[
        (data["open"] > 0)
        & (data["high"] > 0)
        & (data["low"] > 0)
        & (data["close"] > 0)
    ].copy()

    data["volume"] = data["volume"].fillna(0.0)
    data["turnover"] = data["turnover"].fillna(0.0)

    data = (
        data.sort_values(["code", "date"])
        .drop_duplicates(
            ["code", "date"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    missing_codes = sorted(
        set(codes)
        - set(data["code"].unique())
    )

    print(
        f"读取完成：{len(data):,} 行；"
        f"{data['code'].nunique()} 只股票。"
    )

    print(
        f"日期范围："
        f"{data['date'].min().date()} 至 "
        f"{data['date'].max().date()}"
    )

    if missing_codes:
        print(
            "数据库中未找到："
            + ", ".join(missing_codes)
        )

    return data


# =========================================================
# 特征工程
# =========================================================

def build_single_stock_features(
    stock_data: pd.DataFrame,
    signal_horizon: int,
) -> pd.DataFrame:
    data = (
        stock_data
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
        .copy()
    )

    # T+1 价格线目标。
    data["next_target_date"] = (
        data["date"].shift(-1)
    )

    data["next_target_close"] = (
        data["close"].shift(-1)
    )

    data["next_return_1d"] = (
        data["next_target_close"]
        / (data["close"] + EPS)
        - 1.0
    )

    # T+H 中短期目标。
    data["target_date"] = (
        data["date"].shift(-signal_horizon)
    )

    data["target_close"] = (
        data["close"].shift(-signal_horizon)
    )

    data["fwd_return"] = (
        data["target_close"]
        / (data["close"] + EPS)
        - 1.0
    )

    data["ret_1d"] = safe_pct_change(
        data["close"],
        1,
    )

    for window in (5, 10, 20, 60):
        data[f"momentum_{window}"] = (
            safe_pct_change(
                data["close"],
                window,
            )
        )

    for window in (3, 5, 10, 20, 60):
        data[f"ma{window}"] = (
            data["close"]
            .rolling(
                window=window,
                min_periods=window,
            )
            .mean()
        )

    data["max_close_60"] = (
        data["close"]
        .rolling(
            window=60,
            min_periods=40,
        )
        .max()
    )

    data["min_close_20"] = (
        data["close"]
        .rolling(
            window=20,
            min_periods=15,
        )
        .min()
    )

    data["close_ma5_gap"] = (
        data["close"]
        / (data["ma5"] + EPS)
        - 1
    )

    data["close_ma20_gap"] = (
        data["close"]
        / (data["ma20"] + EPS)
        - 1
    )

    data["close_ma60_gap"] = (
        data["close"]
        / (data["ma60"] + EPS)
        - 1
    )

    data["ma5_ma20_gap"] = (
        data["ma5"]
        / (data["ma20"] + EPS)
        - 1
    )

    data["ma20_ma60_gap"] = (
        data["ma20"]
        / (data["ma60"] + EPS)
        - 1
    )

    data["breakout_60"] = (
        data["close"]
        / (data["max_close_60"] + EPS)
        - 1
    )

    data["position_20_60"] = (
        data["close"]
        - data["min_close_20"]
    ) / (
        data["max_close_60"]
        - data["min_close_20"]
        + EPS
    )

    # 支撑、压力只使用上一日及以前的数据。
    previous_low = data["low"].shift(1)
    previous_high = data["high"].shift(1)

    data["support_20"] = (
        previous_low
        .rolling(20, min_periods=15)
        .min()
    )

    data["support_60"] = (
        previous_low
        .rolling(60, min_periods=40)
        .min()
    )

    data["resistance_20"] = (
        previous_high
        .rolling(20, min_periods=15)
        .max()
    )

    data["resistance_60"] = (
        previous_high
        .rolling(60, min_periods=40)
        .max()
    )

    data["distance_above_support_20"] = (
        data["close"]
        / (data["support_20"] + EPS)
        - 1
    )

    data["distance_above_support_60"] = (
        data["close"]
        / (data["support_60"] + EPS)
        - 1
    )

    data["distance_to_resistance_20"] = (
        data["resistance_20"]
        / (data["close"] + EPS)
        - 1
    )

    data["distance_to_resistance_60"] = (
        data["resistance_60"]
        / (data["close"] + EPS)
        - 1
    )

    log_turnover = np.log1p(
        data["turnover"].clip(lower=0)
    )

    log_volume = np.log1p(
        data["volume"].clip(lower=0)
    )

    data["turnover_z20"] = rolling_zscore(
        log_turnover,
        20,
        10,
    )

    data["volume_z20"] = rolling_zscore(
        log_volume,
        20,
        10,
    )

    data["turnover_ma5"] = (
        data["turnover"]
        .rolling(5, min_periods=5)
        .mean()
    )

    data["turnover_ma20"] = (
        data["turnover"]
        .rolling(20, min_periods=10)
        .mean()
    )

    data["turnover_ratio_5_20"] = (
        data["turnover_ma5"]
        / (data["turnover_ma20"] + EPS)
    )

    data["volume_price_confirmation"] = (
        data["volume_z20"]
        * data["ret_1d"]
    )

    data["volume_price_trend_5"] = (
        data["volume_price_confirmation"]
        .rolling(5, min_periods=5)
        .mean()
    )

    data["volatility_5"] = (
        data["ret_1d"]
        .rolling(5, min_periods=5)
        .std()
    )

    data["volatility_20"] = (
        data["ret_1d"]
        .rolling(20, min_periods=15)
        .std()
    )

    data["rolling_peak_20"] = (
        data["close"]
        .rolling(20, min_periods=15)
        .max()
    )

    data["drawdown_20"] = (
        data["close"]
        / (data["rolling_peak_20"] + EPS)
        - 1
    )

    data["amihud_20"] = (
        (
            data["ret_1d"].abs()
            / (data["turnover"] + EPS)
        )
        .rolling(20, min_periods=15)
        .mean()
    )

    ema12 = data["close"].ewm(
        span=12,
        adjust=False,
    ).mean()

    ema26 = data["close"].ewm(
        span=26,
        adjust=False,
    ).mean()

    data["macd_dif"] = ema12 - ema26

    data["macd_dea"] = (
        data["macd_dif"]
        .ewm(
            span=9,
            adjust=False,
        )
        .mean()
    )

    data["macd_hist"] = 2 * (
        data["macd_dif"]
        - data["macd_dea"]
    )

    data["rsi_14"] = calculate_rsi(
        data["close"],
        14,
    )

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    return data


def build_feature_panel(
    daily_data: pd.DataFrame,
    signal_horizon: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    for _, group in daily_data.groupby(
        "code",
        sort=True,
    ):
        parts.append(
            build_single_stock_features(
                group,
                signal_horizon,
            )
        )

    if not parts:
        return pd.DataFrame()

    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["date", "code"])
        .reset_index(drop=True)
    )


def add_cross_section_features(
    panel: pd.DataFrame,
) -> pd.DataFrame:
    data = panel.copy()

    data["peer_fwd_return"] = (
        data.groupby("date")["fwd_return"]
        .transform("mean")
    )

    data["fwd_excess_peer"] = (
        data["fwd_return"]
        - data["peer_fwd_return"]
    )

    data["target_outperform"] = np.where(
        data["fwd_excess_peer"].notna(),
        (
            data["fwd_excess_peer"] > 0
        ).astype(int),
        np.nan,
    )

    data["peer_momentum_20"] = (
        data.groupby("date")["momentum_20"]
        .transform("mean")
    )

    data["relative_momentum_20"] = (
        data["momentum_20"]
        - data["peer_momentum_20"]
    )

    rank_columns = {
        "momentum_20": "momentum_20_cs_rank",
        "breakout_60": "breakout_60_cs_rank",
        "volatility_20": "volatility_20_cs_rank",
        "turnover_ma20": "turnover_cs_rank",
    }

    for source, target in rank_columns.items():
        data[target] = (
            data.groupby("date")[source]
            .rank(
                pct=True,
                method="average",
            )
        )

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    return data


# =========================================================
# 模型
# =========================================================

def make_regression_model(
    alpha: float,
) -> Pipeline:
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                Ridge(alpha=alpha),
            ),
        ]
    )


def make_classification_model(
    c_value: float,
) -> Pipeline:
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                LogisticRegression(
                    C=c_value,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


# =========================================================
# Walk-forward
# =========================================================

def run_daily_walk_forward(
    panel: pd.DataFrame,
    feature_columns: list[str],
    start_date: str,
    min_train_samples: int,
    ridge_alpha: float,
    logistic_c: float,
) -> pd.DataFrame:
    data = (
        panel.sort_values(["date", "code"])
        .reset_index(drop=True)
        .copy()
    )

    signal_dates = pd.DatetimeIndex(
        data.loc[
            data["date"] >= pd.Timestamp(start_date),
            "date",
        ]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    records: list[pd.DataFrame] = []

    print("\n开始执行每日 Walk-forward 预测……")
    print(
        "T+1 用于紫色价格线；"
        "T+H 用于收益、超额收益和概率。"
    )

    completed = 0

    for signal_number, signal_date in enumerate(
        signal_dates,
        start=1,
    ):
        signal_date = pd.Timestamp(signal_date)

        # T+1 标签必须已经在当前信号日实现。
        train_next = data.loc[
            data["next_target_date"].notna()
            & (
                data["next_target_date"]
                <= signal_date
            )
            & data["next_return_1d"].notna()
        ].copy()

        # T+H 标签必须已经在当前信号日实现。
        train_signal = data.loc[
            data["target_date"].notna()
            & (
                data["target_date"]
                <= signal_date
            )
            & data["fwd_return"].notna()
            & data["fwd_excess_peer"].notna()
            & data["target_outperform"].notna()
        ].copy()

        if len(train_next) < min_train_samples:
            continue

        if len(train_signal) < min_train_samples:
            continue

        if (
            train_signal[
                "target_outperform"
            ].nunique()
            < 2
        ):
            continue

        snapshot = data.loc[
            data["date"] == signal_date
        ].copy()

        if snapshot.empty:
            continue

        x_next_train = train_next[
            feature_columns
        ]

        x_signal_train = train_signal[
            feature_columns
        ]

        x_test = snapshot[
            feature_columns
        ]

        next_model = make_regression_model(
            ridge_alpha
        )

        absolute_model = make_regression_model(
            ridge_alpha
        )

        excess_model = make_regression_model(
            ridge_alpha
        )

        probability_model = (
            make_classification_model(
                logistic_c
            )
        )

        next_model.fit(
            x_next_train,
            train_next[
                "next_return_1d"
            ].astype(float),
        )

        absolute_model.fit(
            x_signal_train,
            train_signal[
                "fwd_return"
            ].astype(float),
        )

        excess_model.fit(
            x_signal_train,
            train_signal[
                "fwd_excess_peer"
            ].astype(float),
        )

        probability_model.fit(
            x_signal_train,
            train_signal[
                "target_outperform"
            ].astype(int),
        )

        snapshot[
            "predicted_next_return"
        ] = next_model.predict(x_test)

        snapshot[
            "predicted_return"
        ] = absolute_model.predict(x_test)

        snapshot[
            "predicted_excess_return"
        ] = excess_model.predict(x_test)

        snapshot[
            "outperform_probability"
        ] = probability_model.predict_proba(
            x_test
        )[:, 1]

        snapshot[
            "predicted_next_return_for_price"
        ] = snapshot[
            "predicted_next_return"
        ].clip(
            lower=-0.30,
            upper=0.30,
        )

        snapshot[
            "predicted_next_close"
        ] = (
            snapshot["close"]
            * (
                1
                + snapshot[
                    "predicted_next_return_for_price"
                ]
            )
        )

        snapshot[
            "predicted_return_for_price"
        ] = snapshot[
            "predicted_return"
        ].clip(
            lower=-0.95,
            upper=3.00,
        )

        snapshot[
            "predicted_future_close"
        ] = (
            snapshot["close"]
            * (
                1
                + snapshot[
                    "predicted_return_for_price"
                ]
            )
        )

        train_predictions = excess_model.predict(
            x_signal_train
        )

        residuals = (
            train_signal[
                "fwd_excess_peer"
            ].to_numpy(dtype=float)
            - train_predictions
        )

        if len(residuals) >= 100:
            residual_low = float(
                np.quantile(residuals, 0.10)
            )

            residual_high = float(
                np.quantile(residuals, 0.90)
            )

            snapshot[
                "excess_return_interval_low"
            ] = (
                snapshot[
                    "predicted_excess_return"
                ]
                + residual_low
            )

            snapshot[
                "excess_return_interval_high"
            ] = (
                snapshot[
                    "predicted_excess_return"
                ]
                + residual_high
            )
        else:
            snapshot[
                "excess_return_interval_low"
            ] = np.nan

            snapshot[
                "excess_return_interval_high"
            ] = np.nan

        snapshot["signal_date"] = signal_date

        snapshot["next_train_samples"] = len(
            train_next
        )

        snapshot["signal_train_samples"] = len(
            train_signal
        )

        records.append(snapshot)
        completed += 1

        if (
            completed % 100 == 0
            or signal_number == len(signal_dates)
        ):
            print(
                f"已完成 {completed} 个信号日；"
                f"当前日期：{signal_date.date()}；"
                f"T+1样本：{len(train_next):,}；"
                f"T+H样本：{len(train_signal):,}"
            )

    if not records:
        return pd.DataFrame()

    return (
        pd.concat(records, ignore_index=True)
        .sort_values(
            [
                "signal_date",
                "outperform_probability",
            ],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )


# =========================================================
# 状态、评估、最新预测
# =========================================================

def add_forecast_status(
    forecast_data: pd.DataFrame,
) -> pd.DataFrame:
    data = forecast_data.copy()

    conditions = [
        (
            data["outperform_probability"] >= 0.60
        )
        & (
            data["predicted_excess_return"] > 0
        ),
        (
            data["outperform_probability"] >= 0.52
        )
        & (
            data["predicted_excess_return"] > 0
        ),
        (
            data["outperform_probability"] < 0.45
        )
        & (
            data["predicted_excess_return"] < 0
        ),
    ]

    data["forecast_status"] = np.select(
        conditions,
        [
            "相对偏多",
            "相对中性偏多",
            "相对偏空",
        ],
        default="相对中性",
    )

    data["forecast_status_en"] = (
        data["forecast_status"]
        .map(STATUS_ENGLISH)
        .fillna("Neutral")
    )

    return data


def determine_ma_alignment(
    row: pd.Series,
) -> str:
    values = [
        row.get("ma3"),
        row.get("ma5"),
        row.get("ma10"),
        row.get("ma20"),
        row.get("ma60"),
    ]

    if any(pd.isna(value) for value in values):
        return "数据不足"

    if all(
        values[index] > values[index + 1]
        for index in range(len(values) - 1)
    ):
        return "均线多头排列"

    if all(
        values[index] < values[index + 1]
        for index in range(len(values) - 1)
    ):
        return "均线空头排列"

    return "均线交织"


def evaluate_forecasts(
    forecast_data: pd.DataFrame,
    split_date: str,
) -> pd.DataFrame:
    split_timestamp = pd.Timestamp(split_date)

    def summarize(
        frame: pd.DataFrame,
        period_name: str,
    ) -> dict:
        next_data = frame.dropna(
            subset=[
                "next_return_1d",
                "predicted_next_return",
                "next_target_close",
                "predicted_next_close",
            ]
        )

        signal_data = frame.dropna(
            subset=[
                "fwd_return",
                "predicted_return",
                "fwd_excess_peer",
                "predicted_excess_return",
                "target_outperform",
                "outperform_probability",
            ]
        )

        result = {
            "period": period_name,
            "next_day_samples": len(next_data),
            "signal_samples": len(signal_data),
            "next_day_return_mae": np.nan,
            "next_day_price_mae": np.nan,
            "next_day_direction_accuracy": np.nan,
            "next_day_return_correlation": np.nan,
            "signal_return_mae": np.nan,
            "signal_return_rmse": np.nan,
            "signal_direction_accuracy": np.nan,
            "outperform_direction_accuracy": np.nan,
            "outperform_auc": np.nan,
            "brier_score": np.nan,
        }

        if not next_data.empty:
            result["next_day_return_mae"] = float(
                mean_absolute_error(
                    next_data["next_return_1d"],
                    next_data["predicted_next_return"],
                )
            )

            result["next_day_price_mae"] = float(
                mean_absolute_error(
                    next_data["next_target_close"],
                    next_data["predicted_next_close"],
                )
            )

            result[
                "next_day_direction_accuracy"
            ] = float(
                (
                    (
                        next_data[
                            "predicted_next_return"
                        ] > 0
                    ).astype(int)
                    == (
                        next_data[
                            "next_return_1d"
                        ] > 0
                    ).astype(int)
                ).mean()
            )

            if (
                next_data["next_return_1d"].nunique()
                >= 2
                and next_data[
                    "predicted_next_return"
                ].nunique()
                >= 2
            ):
                result[
                    "next_day_return_correlation"
                ] = float(
                    next_data[
                        "next_return_1d"
                    ].corr(
                        next_data[
                            "predicted_next_return"
                        ]
                    )
                )

        if not signal_data.empty:
            actual_return = signal_data[
                "fwd_return"
            ].astype(float)

            predicted_return = signal_data[
                "predicted_return"
            ].astype(float)

            actual_class = signal_data[
                "target_outperform"
            ].astype(int)

            probability = signal_data[
                "outperform_probability"
            ].astype(float)

            result["signal_return_mae"] = float(
                mean_absolute_error(
                    actual_return,
                    predicted_return,
                )
            )

            result["signal_return_rmse"] = float(
                np.sqrt(
                    mean_squared_error(
                        actual_return,
                        predicted_return,
                    )
                )
            )

            result[
                "signal_direction_accuracy"
            ] = float(
                (
                    (
                        predicted_return > 0
                    ).astype(int)
                    == (
                        actual_return > 0
                    ).astype(int)
                ).mean()
            )

            result[
                "outperform_direction_accuracy"
            ] = float(
                (
                    (
                        signal_data[
                            "predicted_excess_return"
                        ] > 0
                    ).astype(int)
                    == actual_class
                ).mean()
            )

            if actual_class.nunique() >= 2:
                result["outperform_auc"] = float(
                    roc_auc_score(
                        actual_class,
                        probability,
                    )
                )

                result["brier_score"] = float(
                    brier_score_loss(
                        actual_class,
                        probability,
                    )
                )

        return result

    return pd.DataFrame(
        [
            summarize(
                forecast_data,
                "all_resolved",
            ),
            summarize(
                forecast_data.loc[
                    forecast_data["signal_date"]
                    < split_timestamp
                ],
                "before_split",
            ),
            summarize(
                forecast_data.loc[
                    forecast_data["signal_date"]
                    >= split_timestamp
                ],
                "out_of_sample",
            ),
        ]
    )


def print_evaluation(
    evaluation_data: pd.DataFrame,
) -> None:
    print("\n" + "=" * 110)
    print("V4 Walk-forward 模型评估")
    print("=" * 110)

    print(
        evaluation_data.to_string(
            index=False,
            formatters={
                "next_day_return_mae": format_pct,
                "next_day_price_mae": format_number,
                "next_day_direction_accuracy": format_pct,
                "next_day_return_correlation": format_number,
                "signal_return_mae": format_pct,
                "signal_return_rmse": format_pct,
                "signal_direction_accuracy": format_pct,
                "outperform_direction_accuracy": format_pct,
                "outperform_auc": format_number,
                "brier_score": format_number,
            },
        )
    )


def get_latest_forecast(
    forecast_data: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    latest_date = pd.Timestamp(
        forecast_data["signal_date"].max()
    )

    latest = forecast_data.loc[
        forecast_data["signal_date"]
        == latest_date
    ].copy()

    latest = (
        latest.sort_values(
            [
                "outperform_probability",
                "predicted_excess_return",
            ],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )

    latest.insert(
        0,
        "forecast_rank",
        np.arange(1, len(latest) + 1),
    )

    print("\n" + "=" * 110)
    print("最新 PCB 股票池预测")
    print("=" * 110)
    print(f"信号日期：{latest_date.date()}")

    columns = [
        "forecast_rank",
        "code",
        "close",
        "predicted_next_return",
        "predicted_next_close",
        "predicted_return",
        "predicted_excess_return",
        "outperform_probability",
        "forecast_status",
    ]

    print(
        latest[columns]
        .head(top_n)
        .to_string(
            index=False,
            formatters={
                "close": lambda value: (
                    f"{float(value):.2f}"
                ),
                "predicted_next_return": format_pct,
                "predicted_next_close": (
                    lambda value:
                    f"{float(value):.2f}"
                ),
                "predicted_return": format_pct,
                "predicted_excess_return": format_pct,
                "outperform_probability": format_pct,
            },
        )
    )

    return latest


def build_current_technical_status(
    panel: pd.DataFrame,
    latest_forecast: pd.DataFrame,
) -> pd.DataFrame:
    technical = (
        panel.sort_values(["code", "date"])
        .groupby("code", as_index=False)
        .tail(1)
        .copy()
    )

    technical["ma_alignment"] = technical.apply(
        determine_ma_alignment,
        axis=1,
    )

    technical["ma_alignment_en"] = (
        technical["ma_alignment"]
        .map(MA_STATUS_ENGLISH)
        .fillna("Mixed MA Alignment")
    )

    forecast_columns = [
        "code",
        "predicted_next_return",
        "predicted_next_close",
        "predicted_return",
        "predicted_future_close",
        "predicted_excess_return",
        "outperform_probability",
        "excess_return_interval_low",
        "excess_return_interval_high",
        "forecast_status",
        "forecast_status_en",
    ]

    return (
        technical.merge(
            latest_forecast[forecast_columns],
            on="code",
            how="left",
        )
        .sort_values(
            "outperform_probability",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# =========================================================
# 图一：T+H 收益预测
# =========================================================

def plot_prediction_vs_actual(
    stock_forecast: pd.DataFrame,
    output_file: Path,
    chart_days: int,
    horizon: int,
    dpi: int,
) -> None:
    data = (
        stock_forecast
        .sort_values("signal_date")
        .tail(chart_days)
        .copy()
    )

    if data.empty:
        return

    code = str(data["code"].iloc[-1])
    thscode = str(data["thscode"].iloc[-1])

    figure, (
        absolute_axis,
        excess_axis,
    ) = plt.subplots(
        2,
        1,
        figsize=(15, 11),
        sharex=True,
    )

    absolute_axis.plot(
        data["signal_date"],
        data["predicted_return"] * 100,
        color="#9467BD",
        linewidth=1.7,
        label=f"Predicted T+{horizon} Return",
    )

    absolute_axis.plot(
        data["signal_date"],
        data["fwd_return"] * 100,
        color="#1F77B4",
        linewidth=1.2,
        label=f"Actual T+{horizon} Return",
    )

    absolute_axis.axhline(
        0,
        color="#333333",
        linestyle="--",
    )

    absolute_axis.set_ylabel("Return (%)")
    absolute_axis.set_title(
        f"{thscode} ({code}) - "
        f"T+{horizon} Return Forecast"
    )

    absolute_axis.grid(
        linestyle="--",
        alpha=0.25,
    )

    absolute_axis.legend(loc="upper left")

    excess_axis.plot(
        data["signal_date"],
        data["predicted_excess_return"] * 100,
        color="#D62728",
        linewidth=1.7,
        label="Predicted Peer Excess Return",
    )

    excess_axis.plot(
        data["signal_date"],
        data["fwd_excess_peer"] * 100,
        color="#2CA02C",
        linewidth=1.2,
        label="Actual Peer Excess Return",
    )

    excess_axis.axhline(
        0,
        color="#333333",
        linestyle="--",
    )

    excess_axis.set_ylabel(
        "Peer Excess Return (%)"
    )

    excess_axis.set_xlabel("Signal Date")

    excess_axis.grid(
        linestyle="--",
        alpha=0.25,
    )

    excess_axis.legend(loc="upper left")

    excess_axis.xaxis.set_major_locator(
        mdates.AutoDateLocator(
            minticks=6,
            maxticks=12,
        )
    )

    excess_axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m-%d")
    )

    figure.autofmt_xdate()
    figure.tight_layout()

    figure.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(figure)


# =========================================================
# 紫色线：T-1 预测 T
# =========================================================

def build_daily_predict_line_points(
    full_stock_panel: pd.DataFrame,
    stock_forecast: pd.DataFrame,
    chart_start_position: int,
    chart_length: int,
) -> pd.DataFrame:
    """
    使用 T-1 日产生的预测值预测 T 日收盘价。

    每个历史预测点严格按照 next_target_date
    与相同日期的 K 线进行匹配。
    """
    columns = [
        "x",
        "signal_date",
        "target_date",
        "predicted_next_close",
        "predicted_next_return",
        "actual_close",
        "prediction_error",
    ]

    if stock_forecast.empty:
        return pd.DataFrame(columns=columns)

    full_data = (
        full_stock_panel
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    full_data["date"] = pd.to_datetime(
        full_data["date"],
        errors="coerce",
    )

    date_position = {
        pd.Timestamp(date): position
        for position, date in enumerate(
            full_data["date"]
        )
        if pd.notna(date)
    }

    chart_end_position = (
        chart_start_position
        + chart_length
        - 1
    )

    forecast = (
        stock_forecast
        .sort_values("signal_date")
        .copy()
    )

    forecast["signal_date"] = pd.to_datetime(
        forecast["signal_date"],
        errors="coerce",
    )

    forecast["next_target_date"] = pd.to_datetime(
        forecast["next_target_date"],
        errors="coerce",
    )

    points: list[dict] = []

    for row in forecast.itertuples(index=False):
        target_date_value = getattr(
            row,
            "next_target_date",
            pd.NaT,
        )

        predicted_close = getattr(
            row,
            "predicted_next_close",
            np.nan,
        )

        predicted_return = getattr(
            row,
            "predicted_next_return",
            np.nan,
        )

        if pd.isna(target_date_value):
            continue

        if (
            pd.isna(predicted_close)
            or float(predicted_close) <= 0
        ):
            continue

        target_date = pd.Timestamp(
            target_date_value
        )

        if target_date not in date_position:
            continue

        absolute_position = date_position[
            target_date
        ]

        if (
            absolute_position < chart_start_position
            or absolute_position > chart_end_position
        ):
            continue

        chart_x = (
            absolute_position
            - chart_start_position
        )

        actual_close = full_data.loc[
            absolute_position,
            "close",
        ]

        points.append(
            {
                "x": int(chart_x),
                "signal_date": pd.Timestamp(
                    row.signal_date
                ),
                "target_date": target_date,
                "predicted_next_close": float(
                    predicted_close
                ),
                "predicted_next_return": (
                    float(predicted_return)
                    if pd.notna(predicted_return)
                    else np.nan
                ),
                "actual_close": float(actual_close),
                "prediction_error": (
                    float(predicted_close)
                    - float(actual_close)
                ),
            }
        )

    if not points:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(points)
        .sort_values(
            ["target_date", "signal_date"]
        )
        .drop_duplicates(
            subset=["target_date"],
            keep="last",
        )
        .sort_values("x")
        .reset_index(drop=True)
    )


# =========================================================
# 图二：K线和 T-1 预测 T 紫色线
# =========================================================

def plot_candlestick_with_levels(
    stock_panel: pd.DataFrame,
    stock_forecast: pd.DataFrame,
    latest_forecast_row: pd.Series | None,
    output_file: Path,
    kline_days: int,
    horizon: int,
    dpi: int,
) -> None:
    full_data = (
        stock_panel
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    if full_data.empty:
        return

    chart_start_position = max(
        0,
        len(full_data) - kline_days,
    )

    data = (
        full_data.iloc[chart_start_position:]
        .reset_index(drop=True)
        .copy()
    )

    if data.empty:
        return

    code = str(data["code"].iloc[-1])
    thscode = str(data["thscode"].iloc[-1])
    latest = data.iloc[-1]

    figure, (
        price_axis,
        volume_axis,
    ) = plt.subplots(
        2,
        1,
        figsize=(17, 10),
        sharex=True,
        gridspec_kw={
            "height_ratios": [4, 1],
            "hspace": 0.05,
        },
    )

    x_positions = np.arange(len(data))
    candle_width = 0.62
    up_color = "#D62728"
    down_color = "#2CA02C"
    candle_colors: list[str] = []

    for index, row in data.iterrows():
        color = (
            up_color
            if row["close"] >= row["open"]
            else down_color
        )

        candle_colors.append(color)

        price_axis.vlines(
            index,
            row["low"],
            row["high"],
            color=color,
            linewidth=0.8,
            zorder=2,
        )

        body_bottom = min(
            row["open"],
            row["close"],
        )

        body_height = abs(
            row["close"] - row["open"]
        )

        if body_height < EPS:
            body_height = max(
                float(row["close"]) * 0.0005,
                EPS,
            )

        price_axis.add_patch(
            Rectangle(
                (
                    index - candle_width / 2,
                    body_bottom,
                ),
                candle_width,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.7,
                alpha=0.9,
                zorder=3,
            )
        )

    ma_styles = {
        "ma3": ("#9467BD", 1.0, "MA3"),
        "ma5": ("#FF7F0E", 1.1, "MA5"),
        "ma10": ("#17BECF", 1.1, "MA10"),
        "ma20": ("#1F77B4", 1.3, "MA20"),
        "ma60": ("#8C564B", 1.5, "MA60"),
    }

    for column, (
        color,
        width,
        label,
    ) in ma_styles.items():
        price_axis.plot(
            x_positions,
            data[column],
            color=color,
            linewidth=width,
            label=label,
            zorder=4,
        )

    level_specs = [
        (
            "support_20",
            "20-Day Support Level",
            "#2CA02C",
            "--",
        ),
        (
            "support_60",
            "60-Day Support Level",
            "#006400",
            "-.",
        ),
        (
            "resistance_20",
            "20-Day Resistance Level",
            "#FF7F0E",
            "--",
        ),
        (
            "resistance_60",
            "60-Day Resistance Level",
            "#8B0000",
            "-.",
        ),
    ]

    for (
        column,
        label,
        color,
        line_style,
    ) in level_specs:
        value = latest.get(column, np.nan)

        if pd.notna(value):
            price_axis.axhline(
                float(value),
                color=color,
                linestyle=line_style,
                linewidth=1.5,
                label=(
                    f"{label}: {float(value):.2f}"
                ),
                zorder=1,
            )

    current_close = float(latest["close"])

    price_axis.axhline(
        current_close,
        color="#111111",
        linestyle=":",
        linewidth=1.2,
        label=f"Current Close: {current_close:.2f}",
        zorder=1,
    )

    # -----------------------------------------------------
    # 历史紫色线：T-1 数据预测 T 日收盘价
    # -----------------------------------------------------

    predict_points = build_daily_predict_line_points(
        full_stock_panel=full_data,
        stock_forecast=stock_forecast,
        chart_start_position=chart_start_position,
        chart_length=len(data),
    )

    if not predict_points.empty:
        price_axis.plot(
            predict_points["x"],
            predict_points["predicted_next_close"],
            color="#A000FF",
            linestyle="-",
            linewidth=2.2,
            alpha=0.92,
            label=(
                "Daily Predicted Close "
                "(T-1 Data Predicts T)"
            ),
            zorder=9,
        )

        price_axis.scatter(
            predict_points["x"],
            predict_points["predicted_next_close"],
            color="#A000FF",
            s=9,
            alpha=0.75,
            zorder=10,
        )

    # -----------------------------------------------------
    # 最新交易日预测下一交易日
    # -----------------------------------------------------

    latest_predict_x = len(data)
    latest_next_close = np.nan
    latest_next_return = np.nan
    latest_signal_return = np.nan
    latest_probability = np.nan
    latest_status = "N/A"

    if latest_forecast_row is not None:
        latest_next_close = (
            latest_forecast_row.get(
                "predicted_next_close",
                np.nan,
            )
        )

        latest_next_return = (
            latest_forecast_row.get(
                "predicted_next_return",
                np.nan,
            )
        )

        latest_signal_return = (
            latest_forecast_row.get(
                "predicted_return",
                np.nan,
            )
        )

        latest_probability = (
            latest_forecast_row.get(
                "outperform_probability",
                np.nan,
            )
        )

        latest_status = (
            latest_forecast_row.get(
                "forecast_status_en",
                "Neutral",
            )
        )

        if (
            pd.notna(latest_next_close)
            and float(latest_next_close) > 0
        ):
            # 从最后一根真实 K 线收盘价出发。
            price_axis.plot(
                [
                    len(data) - 1,
                    latest_predict_x,
                ],
                [
                    current_close,
                    float(latest_next_close),
                ],
                color="#8000FF",
                linestyle="--",
                linewidth=2.8,
                marker="o",
                markersize=5,
                label=(
                    "Latest T+1 Predicted Close: "
                    f"{float(latest_next_close):.2f}"
                ),
                zorder=11,
            )

            price_axis.scatter(
                [latest_predict_x],
                [float(latest_next_close)],
                marker="*",
                s=220,
                color="#FF00FF",
                edgecolor="#4B0082",
                linewidth=1.0,
                label=(
                    "Latest Next-Day "
                    "Predicted Close"
                ),
                zorder=12,
            )

            price_axis.annotate(
                (
                    "Next-Day Forecast\n"
                    f"{float(latest_next_close):.2f}\n"
                    "T+1"
                ),
                xy=(
                    latest_predict_x,
                    float(latest_next_close),
                ),
                xytext=(-15, 25),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=9,
                color="#4B0082",
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#8000FF",
                },
            )

    price_axis.axvspan(
        len(data) - 0.5,
        len(data) + 0.5,
        color="#E6D5FF",
        alpha=0.22,
        label="Next Trading Day Forecast Zone",
        zorder=0,
    )

    ma_status = MA_STATUS_ENGLISH.get(
        determine_ma_alignment(latest),
        "Mixed MA Alignment",
    )

    price_axis.set_title(
        f"{thscode} ({code}) - "
        "T-1 Data Predicts T Daily Close\n"
        f"MA Status: {ma_status}"
        f" | T+1 Return: {format_pct(latest_next_return)}"
        f" | T+{horizon} Return: "
        f"{format_pct(latest_signal_return)}"
        f" | Outperform Probability: "
        f"{format_pct(latest_probability)}"
        f" | Status: {latest_status}"
    )

    price_axis.set_ylabel("Price")

    price_axis.grid(
        linestyle="--",
        alpha=0.20,
    )

    price_axis.set_xlim(
        -1,
        len(data) + 1,
    )

    visible_prices = [
        float(data["low"].min()),
        float(data["high"].max()),
    ]

    if not predict_points.empty:
        visible_prices.extend(
            predict_points[
                "predicted_next_close"
            ].dropna().tolist()
        )

    if (
        pd.notna(latest_next_close)
        and float(latest_next_close) > 0
    ):
        visible_prices.append(
            float(latest_next_close)
        )

    price_min = min(visible_prices)
    price_max = max(visible_prices)

    padding = max(
        (price_max - price_min) * 0.08,
        price_max * 0.02,
    )

    price_axis.set_ylim(
        max(0, price_min - padding),
        price_max + padding,
    )

    price_axis.legend(
        loc="upper left",
        ncol=3,
        fontsize=8,
        framealpha=0.90,
    )

    volume_axis.bar(
        x_positions,
        data["volume"],
        color=candle_colors,
        width=0.72,
        alpha=0.65,
    )

    volume_axis.set_ylabel("Volume")

    volume_axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.20,
    )

    volume_axis.axvspan(
        len(data) - 0.5,
        len(data) + 0.5,
        color="#E6D5FF",
        alpha=0.22,
    )

    tick_count = min(11, len(data))

    historical_ticks = np.unique(
        np.linspace(
            0,
            len(data) - 1,
            tick_count,
            dtype=int,
        )
    )

    tick_positions = list(historical_ticks)
    tick_labels = [
        data.loc[
            position,
            "date",
        ].strftime("%Y-%m-%d")
        for position in historical_ticks
    ]

    tick_positions.append(latest_predict_x)
    tick_labels.append("T+1")

    volume_axis.set_xticks(tick_positions)

    volume_axis.set_xticklabels(
        tick_labels,
        rotation=45,
        ha="right",
    )

    volume_axis.legend(
        handles=[
            Patch(
                facecolor=up_color,
                label="Up Candle",
            ),
            Patch(
                facecolor=down_color,
                label="Down Candle",
            ),
        ],
        loc="upper left",
        fontsize=8,
    )

    figure.tight_layout()

    figure.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(figure)


# =========================================================
# 图三：跑赢同行概率
# =========================================================

def plot_probability_history(
    stock_forecast: pd.DataFrame,
    output_file: Path,
    chart_days: int,
    horizon: int,
    dpi: int,
) -> None:
    data = (
        stock_forecast
        .sort_values("signal_date")
        .tail(chart_days)
        .copy()
    )

    if data.empty:
        return

    code = str(data["code"].iloc[-1])
    thscode = str(data["thscode"].iloc[-1])

    data["probability_ma5"] = (
        data["outperform_probability"]
        .rolling(5, min_periods=1)
        .mean()
    )

    figure, axis = plt.subplots(
        figsize=(15, 8)
    )

    axis.plot(
        data["signal_date"],
        data["outperform_probability"] * 100,
        color="#1F77B4",
        linewidth=1.2,
        label=(
            f"Daily T+{horizon} "
            "Outperform Probability"
        ),
    )

    axis.plot(
        data["signal_date"],
        data["probability_ma5"] * 100,
        color="#D62728",
        linewidth=2.0,
        label="5-Day Probability Average",
    )

    for value, color, style, label in [
        (60, "#8B0000", "--", "60% Bullish"),
        (52, "#FF7F0E", "--", "52% Positive"),
        (50, "#333333", ":", "50% Neutral"),
        (45, "#2CA02C", "--", "45% Bearish"),
    ]:
        axis.axhline(
            value,
            color=color,
            linestyle=style,
            linewidth=1,
            label=label,
        )

    resolved = data.dropna(
        subset=["target_outperform"]
    )

    if not resolved.empty:
        actual_y = np.where(
            resolved["target_outperform"] == 1,
            97,
            3,
        )

        actual_colors = np.where(
            resolved["target_outperform"] == 1,
            "#D62728",
            "#2CA02C",
        )

        axis.scatter(
            resolved["signal_date"],
            actual_y,
            c=actual_colors,
            s=15,
            alpha=0.65,
            label=(
                "Actual: Top=Outperform, "
                "Bottom=Underperform"
            ),
        )

    axis.set_ylim(0, 100)
    axis.set_ylabel("Probability (%)")
    axis.set_xlabel("Signal Date")

    axis.set_title(
        f"{thscode} ({code}) - "
        f"T+{horizon} Outperform Probability"
    )

    axis.grid(
        linestyle="--",
        alpha=0.25,
    )

    axis.legend(
        loc="upper left",
        ncol=2,
        fontsize=8,
    )

    axis.xaxis.set_major_locator(
        mdates.AutoDateLocator(
            minticks=6,
            maxticks=12,
        )
    )

    axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m-%d")
    )

    figure.autofmt_xdate()
    figure.tight_layout()

    figure.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(figure)


# =========================================================
# 最新预测汇总图
# =========================================================

def plot_latest_forecast_summary(
    latest_forecast: pd.DataFrame,
    output_file: Path,
    horizon: int,
    dpi: int,
) -> None:
    if latest_forecast.empty:
        return

    data = (
        latest_forecast
        .sort_values(
            "predicted_return",
            ascending=True,
        )
        .copy()
    )

    values = data["predicted_return"] * 100

    colors = np.where(
        data["predicted_return"] >= 0,
        "#D62728",
        "#2CA02C",
    )

    figure, axis = plt.subplots(
        figsize=(13, 9)
    )

    axis.barh(
        data["code"],
        values,
        color=colors,
        alpha=0.82,
    )

    axis.axvline(
        0,
        color="#333333",
        linewidth=1,
    )

    for index, value in enumerate(values):
        axis.text(
            value,
            index,
            f" {value:.2f}%",
            va="center",
            ha=(
                "left"
                if value >= 0
                else "right"
            ),
            fontsize=8,
        )

    signal_date = pd.Timestamp(
        data["signal_date"].max()
    ).strftime("%Y-%m-%d")

    axis.set_title(
        f"Latest T+{horizon} Predicted Return "
        f"- {signal_date}"
    )

    axis.set_xlabel(
        f"Predicted T+{horizon} Return (%)"
    )

    axis.set_ylabel("Stock Code")

    axis.grid(
        axis="x",
        linestyle="--",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(figure)


# =========================================================
# 生成全部图表
# =========================================================

def generate_all_visualizations(
    panel: pd.DataFrame,
    forecast_data: pd.DataFrame,
    latest_forecast: pd.DataFrame,
    visualization_path: Path,
    prediction_chart_days: int,
    kline_days: int,
    horizon: int,
    dpi: int,
) -> None:
    visualization_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n正在生成 V4 图表……")

    stock_codes = sorted(
        panel["code"]
        .dropna()
        .astype(str)
        .unique()
    )

    latest_map = {
        str(row["code"]): row
        for _, row in latest_forecast.iterrows()
    }

    for index, code in enumerate(
        stock_codes,
        start=1,
    ):
        stock_path = (
            visualization_path
            / safe_filename(code)
        )

        stock_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        stock_panel = panel.loc[
            panel["code"].astype(str) == code
        ].copy()

        stock_forecast = forecast_data.loc[
            forecast_data["code"].astype(str)
            == code
        ].copy()

        latest_row = latest_map.get(code)

        if not stock_forecast.empty:
            plot_prediction_vs_actual(
                stock_forecast,
                stock_path
                / "01_daily_prediction_vs_actual_v4.png",
                prediction_chart_days,
                horizon,
                dpi,
            )

            plot_probability_history(
                stock_forecast,
                stock_path
                / "03_probability_and_outcome_v4.png",
                prediction_chart_days,
                horizon,
                dpi,
            )

        plot_candlestick_with_levels(
            stock_panel,
            stock_forecast,
            latest_row,
            stock_path
            / "02_kline_daily_predict_line_v4.png",
            kline_days,
            horizon,
            dpi,
        )

        print(
            f"已生成 {index}/{len(stock_codes)}："
            f"{code}"
        )

    plot_latest_forecast_summary(
        latest_forecast,
        visualization_path
        / "00_latest_forecast_summary_v4.png",
        horizon,
        dpi,
    )


# =========================================================
# 主程序
# =========================================================

def main() -> int:
    arguments = parse_arguments()

    try:
        validate_arguments(arguments)

        database_path = find_database(
            arguments.db
        )

        output_path = resolve_output_path(
            arguments.output_path,
            database_path,
        )

        visualization_path = (
            output_path / "visualizations_v4"
        )

        output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        visualization_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("=" * 110)
        print("PCB Future Forecast V4")
        print("=" * 110)
        print(f"数据库路径：{database_path}")
        print(f"输出目录：{output_path}")
        print(f"图表目录：{visualization_path}")
        print(f"预测开始日期：{arguments.start}")
        print("紫色线：T-1 数据预测 T 日收盘价")
        print(
            f"中短期信号：T+{arguments.horizon}"
        )

        connection = duckdb.connect(
            str(database_path),
            read_only=True,
        )

        try:
            check_database(connection)

            effective_end_date = arguments.end

            if effective_end_date is None:
                latest_date = connection.execute(
                    """
                    SELECT MAX(CAST(date AS DATE))
                    FROM v_daily_qfq
                    """
                ).fetchone()[0]

                if latest_date is None:
                    raise RuntimeError(
                        "数据库中没有有效日期。"
                    )

                effective_end_date = pd.Timestamp(
                    latest_date
                ).strftime("%Y-%m-%d")

            print(
                f"数据库最新日期："
                f"{effective_end_date}"
            )

            daily_data = load_universe_daily(
                connection,
                PCB_UNIVERSE,
                arguments.start,
                effective_end_date,
            )

        finally:
            connection.close()

        if daily_data["code"].nunique() < 2:
            raise RuntimeError(
                "有效股票少于两只。"
            )

        print("\n正在构建特征和预测标签……")

        full_panel = build_feature_panel(
            daily_data,
            arguments.horizon,
        )

        full_panel = add_cross_section_features(
            full_panel
        )

        if full_panel.empty:
            raise RuntimeError(
                "特征面板为空。"
            )

        feature_columns = [
            column
            for column in MODEL_FEATURES
            if column in full_panel.columns
        ]

        if not feature_columns:
            raise RuntimeError(
                "没有可用模型特征。"
            )

        print(
            f"模型特征数量："
            f"{len(feature_columns)}"
        )

        forecast_data = run_daily_walk_forward(
            panel=full_panel,
            feature_columns=feature_columns,
            start_date=arguments.start,
            min_train_samples=(
                arguments.min_train_samples
            ),
            ridge_alpha=arguments.ridge_alpha,
            logistic_c=arguments.logistic_c,
        )

        if forecast_data.empty:
            raise RuntimeError(
                "每日预测结果为空。"
                "请尝试提前 --start 日期，"
                "或者降低 --min-train-samples。"
            )

        forecast_data = add_forecast_status(
            forecast_data
        )

        evaluation_data = evaluate_forecasts(
            forecast_data=forecast_data,
            split_date=arguments.split_date,
        )

        print_evaluation(
            evaluation_data
        )

        latest_forecast = get_latest_forecast(
            forecast_data=forecast_data,
            top_n=arguments.top_n,
        )

        current_technical_status = (
            build_current_technical_status(
                panel=full_panel,
                latest_forecast=latest_forecast,
            )
        )

        output_panel = full_panel.loc[
            full_panel["date"]
            >= pd.Timestamp(arguments.start)
        ].copy()

        # =====================================================
        # V4 输出文件
        # =====================================================

        feature_panel_file = (
            output_path
            / "pcb_daily_feature_panel_v4.csv"
        )

        forecast_file = (
            output_path
            / "pcb_daily_walk_forward_forecasts_v4.csv"
        )

        evaluation_file = (
            output_path
            / "pcb_daily_forecast_evaluation_v4.csv"
        )

        latest_file = (
            output_path
            / "pcb_latest_daily_forecast_v4.csv"
        )

        technical_status_file = (
            output_path
            / "pcb_current_technical_status_v4.csv"
        )

        feature_list_file = (
            output_path
            / "pcb_model_feature_list_v4.csv"
        )

        print(
            "\n正在保存 V4 CSV 文件……"
        )

        output_panel.to_csv(
            feature_panel_file,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
        )

        forecast_data.to_csv(
            forecast_file,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
        )

        evaluation_data.to_csv(
            evaluation_file,
            index=False,
            encoding="utf-8-sig",
        )

        latest_forecast.to_csv(
            latest_file,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
        )

        current_technical_status.to_csv(
            technical_status_file,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
        )

        pd.DataFrame(
            {
                "feature": feature_columns,
            }
        ).to_csv(
            feature_list_file,
            index=False,
            encoding="utf-8-sig",
        )

        # =====================================================
        # 生成 V4 图表
        # =====================================================

        generate_all_visualizations(
            panel=full_panel,
            forecast_data=forecast_data,
            latest_forecast=latest_forecast,
            visualization_path=visualization_path,
            prediction_chart_days=(
                arguments.prediction_chart_days
            ),
            kline_days=arguments.kline_days,
            horizon=arguments.horizon,
            dpi=arguments.chart_dpi,
        )

        print("\n" + "=" * 110)
        print("PCB Future Forecast V4 运行完成")
        print("=" * 110)

        print(
            f"输出目录：{output_path}"
        )

        print(
            f"图表目录：{visualization_path}"
        )

        print(
            f"每日特征面板："
            f"{feature_panel_file}"
        )

        print(
            f"每日预测明细："
            f"{forecast_file}"
        )

        print(
            f"模型评估结果："
            f"{evaluation_file}"
        )

        print(
            f"最新预测结果："
            f"{latest_file}"
        )

        print(
            f"当前技术状态："
            f"{technical_status_file}"
        )

        print(
            f"模型特征列表："
            f"{feature_list_file}"
        )

        print(
            "\n每只股票生成以下三个文件："
        )

        print(
            "01_daily_prediction_vs_actual_v4.png"
        )

        print(
            "02_kline_daily_predict_line_v4.png"
        )

        print(
            "03_probability_and_outcome_v4.png"
        )

        print(
            "\n紫色预测线说明："
        )

        print(
            "- 历史紫色点使用 T-1 日数据预测 T 日收盘价。"
        )

        print(
            "- 历史预测点按 next_target_date "
            "与 T 日 K 线严格对齐。"
        )

        print(
            "- 最新紫色预测点使用最新交易日数据，"
            "预测下一交易日收盘价。"
        )

        print(
            "- 最新预测点显示在 K 线右侧 T+1 位置。"
        )

        print(
            f"- 绝对收益、同行超额收益、跑赢概率和状态"
            f"使用 T+{arguments.horizon} 周期。"
        )

        print(
            "\n图表输出位置："
        )

        print(
            visualization_path
        )

        print(
            "\n主要 K 线预测图："
        )

        print(
            "visualizations_v4\\股票代码\\"
            "02_kline_daily_predict_line_v4.png"
        )

        return 0

    except KeyboardInterrupt:
        print(
            "\n程序已由用户中止。"
        )

        return 130

    except Exception as error:
        print("\n" + "=" * 110)
        print("程序运行失败")
        print("=" * 110)

        print(
            f"{type(error).__name__}：{error}"
        )

        traceback.print_exc()

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
