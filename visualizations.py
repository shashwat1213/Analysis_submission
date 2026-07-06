from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRADING_FILE = DATA_DIR / "historical_data.csv"
SENTIMENT_FILE = DATA_DIR / "fear_greed_index.csv"


def load_and_prepare():
    trading_data = pd.read_csv(TRADING_FILE)
    sentiment_data = pd.read_csv(SENTIMENT_FILE)

    trading_data["Timestamp IST"] = pd.to_datetime(trading_data["Timestamp IST"], errors="coerce")
    trading_data["date"] = trading_data["Timestamp IST"].dt.date
    trading_data["Closed PnL"] = pd.to_numeric(trading_data["Closed PnL"], errors="coerce")
    trading_data["Size USD"] = pd.to_numeric(trading_data["Size USD"], errors="coerce")
    trading_data["Execution Price"] = pd.to_numeric(trading_data["Execution Price"], errors="coerce")

    sentiment_data["date"] = pd.to_datetime(sentiment_data["date"], errors="coerce").dt.date
    sentiment_data["value"] = pd.to_numeric(sentiment_data["value"], errors="coerce")

    daily_trading = trading_data.groupby("date").agg(
        daily_pnl=("Closed PnL", "sum"),
        trade_count=("Closed PnL", "count"),
        avg_trade_pnl=("Closed PnL", "mean"),
        volume=("Size USD", "sum"),
    ).reset_index()

    daily_sentiment = sentiment_data.groupby("date").agg(
        fear_greed_value=("value", "mean"),
        classification=("classification", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"),
    ).reset_index()

    merged = daily_trading.merge(daily_sentiment, on="date", how="inner")
    return trading_data, sentiment_data, daily_trading, daily_sentiment, merged


def create_plots(merged, trading_data, sentiment_data):
    sns.set(style="whitegrid")

    correlation = merged["daily_pnl"].corr(merged["fear_greed_value"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Daily PnL over time
    axes[0, 0].plot(merged["date"], merged["daily_pnl"], marker="o", linestyle="-", color="#2a9d8f")
    axes[0, 0].set_title("Daily Trading PnL")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Daily PnL ($)")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # Sentiment vs daily PnL
    axes[0, 1].scatter(merged["fear_greed_value"], merged["daily_pnl"], color="#264653", alpha=0.75)
    axes[0, 1].set_title("Fear/Greed Sentiment vs Daily PnL")
    axes[0, 1].set_xlabel("Fear/Greed Index")
    axes[0, 1].set_ylabel("Daily PnL ($)")
    axes[0, 1].text(
        0.05,
        0.95,
        f"Correlation = {correlation:.3f}",
        transform=axes[0, 1].transAxes,
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Win/Loss trade count
    win_count = (trading_data["Closed PnL"] > 0).sum()
    loss_count = (trading_data["Closed PnL"] < 0).sum()
    axes[1, 0].bar(["Win", "Loss"], [win_count, loss_count], color=["#2a9d8f", "#e76f51"])
    axes[1, 0].set_title("Win vs Loss Trade Count")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].text(0.5, max(win_count, loss_count) * 0.85, f"Win rate: {win_count / (win_count + loss_count) * 100:.1f}%", ha="center", bbox=dict(facecolor="white", alpha=0.8))

    # Sentiment distribution
    sns.histplot(sentiment_data["value"], kde=False, bins=10, ax=axes[1, 1], color="#f4a261")
    axes[1, 1].set_title("Distribution of Fear/Greed Index")
    axes[1, 1].set_xlabel("Index Value")
    axes[1, 1].set_ylabel("Days")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "analysis_report.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Visualization saved: {RESULTS_DIR / 'analysis_report.png'}")


def main():
    trading_data, sentiment_data, daily_trading, daily_sentiment, merged = load_and_prepare()
    create_plots(merged, trading_data, sentiment_data)


if __name__ == "__main__":
    main()
