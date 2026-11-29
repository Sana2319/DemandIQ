"""
One command runs everything:  python run_pipeline.py
1. clean raw data + data-quality report + anomaly register
2. backtest, train, forecast, business rules, PMI what-if, validated submission
3. insights: reliability labels, forecast explanations, exceptions, macro lead/lag
"""
import time

from src import clean, forecast, insights

if __name__ == "__main__":
    start = time.time()
    clean.run()
    forecast.run()
    insights.run()
    print(f"Done in {(time.time() - start) / 60:.1f} min. Start the dashboard with: streamlit run dashboard/app.py")
