from backtest import run_backtest
from config import RESULTS_FOLDER
from data import load_prices
from report import save_outputs,summarize
prices = load_prices()
result = run_backtest(prices)#Because there are no overrides here it uses defaults from config.py
summary = summarize(result)
save_outputs(result,summary,RESULTS_FOLDER)
print(f"\nFiles saved in {RESULTS_FOLDER}")