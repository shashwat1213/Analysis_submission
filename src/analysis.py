from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TRADING_FILE = DATA_DIR / "historical_data.csv"
SENTIMENT_FILE = DATA_DIR / "fear_greed_index.csv"
DOWNLOADS_FILE = Path.home() / "Downloads" / "historical_data.csv"


def ensure_file_exists(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {name}\n"
            f"Expected at: {path}\n"
            f"Place the file in the project data folder or download it there."
        )


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_trading_data(df: pd.DataFrame) -> pd.DataFrame:
    if "Timestamp IST" in df.columns:
        df["Timestamp IST"] = pd.to_datetime(df["Timestamp IST"], errors="coerce")
        df["date"] = df["Timestamp IST"].dt.date
    elif "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms", errors="coerce")
        df["date"] = df["Timestamp"].dt.date
    else:
        raise ValueError("No recognized timestamp column in trading dataset.")

    for col in ["Closed PnL", "Size USD", "Execution Price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["PnL Sign"] = np.select(
        [df["Closed PnL"] > 0, df["Closed PnL"] < 0],
        ["Win", "Loss"],
        default="Break-even",
    )

    if "Direction" not in df.columns and "Side" in df.columns:
        df["Direction"] = df["Side"]

    return df


def prepare_sentiment_data(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        first_col = df.columns[0]
        df["date"] = pd.to_datetime(df[first_col], errors="coerce").dt.date

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

    if "classification" not in df.columns and "class" in df.columns:
        df = df.rename(columns={"class": "classification"})

    return df


def aggregate_daily_trading(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("date").agg(
        daily_pnl=("Closed PnL", "sum"),
        avg_trade_pnl=("Closed PnL", "mean"),
        trade_count=("Closed PnL", "count"),
        total_volume=("Size USD", "sum"),
        avg_price=("Execution Price", "mean"),
    )
    return agg.round(2).reset_index()


def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("date").agg(
        fear_greed_value=("value", "mean"),
        classification=("classification", lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan),
    )
    return agg.reset_index()


def build_correlation_report(daily: pd.DataFrame, sentiment: pd.DataFrame) -> pd.Series:
    merged = daily.merge(sentiment, on="date", how="inner")
    if "fear_greed_value" not in merged.columns:
        return pd.Series(dtype=float)

    subset = merged[["daily_pnl", "fear_greed_value"]].dropna()
    if subset.empty:
        return pd.Series(dtype=float)

    return subset.corr()["daily_pnl"].drop("daily_pnl")


def save_results(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def print_table(title: str, df: pd.DataFrame, rows: int = 10) -> None:
    print(f"\n=== {title} ===")
    print(df.head(rows).to_string(index=False))


def main() -> None:
    ensure_file_exists(TRADING_FILE, "Trading dataset")
    ensure_file_exists(SENTIMENT_FILE, "Sentiment dataset")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trading_data = load_csv(TRADING_FILE)
    sentiment_data = load_csv(SENTIMENT_FILE)

    trading_data = prepare_trading_data(trading_data)
    sentiment_data = prepare_sentiment_data(sentiment_data)

    print("Loaded trading data:", trading_data.shape)
    print("Loaded sentiment data:", sentiment_data.shape)

    daily_trading = aggregate_daily_trading(trading_data)
    daily_sentiment = aggregate_daily_sentiment(sentiment_data)
    merged_daily = daily_trading.merge(daily_sentiment, on="date", how="left")

    save_results(trading_data, RESULTS_DIR / "trading_data_clean.csv")
    save_results(sentiment_data, RESULTS_DIR / "sentiment_data_clean.csv")
    save_results(daily_trading, RESULTS_DIR / "daily_trading.csv")
    save_results(daily_sentiment, RESULTS_DIR / "daily_sentiment.csv")
    save_results(merged_daily, RESULTS_DIR / "merged_daily_analysis.csv")

    print_table("Daily trading summary", daily_trading, rows=12)
    print_table("Daily sentiment summary", daily_sentiment, rows=12)

    print("\n=== Performance summary ===")
    total_pnl = trading_data["Closed PnL"].sum()
    avg_pnl = trading_data["Closed PnL"].mean()
    total_trades = len(trading_data)
    wins = (trading_data["Closed PnL"] > 0).sum()
    losses = (trading_data["Closed PnL"] < 0).sum()
    win_rate = wins / total_trades * 100 if total_trades else 0

    print(f"Total trades: {total_trades}")
    print(f"Winning trades: {wins}")
    print(f"Losing trades: {losses}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Total PnL: ${total_pnl:,.2f}")
    print(f"Average PnL per trade: ${avg_pnl:,.2f}")
    print(f"Max profit: ${trading_data['Closed PnL'].max():,.2f}")
    print(f"Max loss: ${trading_data['Closed PnL'].min():,.2f}")

    correlations = build_correlation_report(daily_trading, daily_sentiment)
    if not correlations.empty:
        print("\n=== Correlation report ===")
        print(correlations.to_string())
        print(f"Correlation between daily PnL and Fear/Greed value: {correlations['fear_greed_value']:.3f}")

    direction_stats = trading_data.groupby("Direction").agg(
        total_pnl=("Closed PnL", "sum"),
        avg_pnl=("Closed PnL", "mean"),
        trade_count=("Closed PnL", "count"),
    ).round(2).reset_index()
    save_results(direction_stats, RESULTS_DIR / "direction_performance.csv")
    print_table("Performance by direction", direction_stats, rows=10)

    coin_stats = trading_data.groupby("Coin").agg(
        total_pnl=("Closed PnL", "sum"),
        avg_pnl=("Closed PnL", "mean"),
        trade_count=("Closed PnL", "count"),
    ).round(2).reset_index()
    save_results(coin_stats, RESULTS_DIR / "coin_performance.csv")
    print_table("Performance by coin", coin_stats, rows=10)

    if "classification" in daily_sentiment.columns:
        classification_pnl = merged_daily.groupby("classification").agg(
            avg_daily_pnl=("daily_pnl", "mean"),
            total_days=("date", "count"),
        ).round(2).reset_index()
        save_results(classification_pnl, RESULTS_DIR / "classification_performance.csv")
        print_table("Performance by sentiment classification", classification_pnl, rows=10)

    summary_path = RESULTS_DIR / "analysis_summary.txt"
    corr_text = (
        f"{correlations['fear_greed_value']:.3f}"
        if "fear_greed_value" in correlations.index and not correlations.empty
        else "N/A"
    )
    summary_text = (
        f"Total trades: {total_trades}\n"
        f"Win rate: {win_rate:.2f}%\n"
        f"Total PnL: ${total_pnl:,.2f}\n"
        f"Average PnL per trade: ${avg_pnl:,.2f}\n"
        f"Correlation (daily PnL, fear_greed_value): {corr_text}\n"
        f"Data files saved to: {RESULTS_DIR}\n"
    )
    summary_path.write_text(summary_text)

    print(f"\nAnalysis complete. Results saved in {RESULTS_DIR}")
    print("Run python visualizations.py to create charts and images.")


if __name__ == "__main__":
    main()
