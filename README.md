# MomentumBacktester_MCP
Backtests a momentum rotation strategy on Indian ETFs, using daily price data from Yahoo Finance.<br><br>

**Strategy (default settings)**<br>
- On the first trading day of each month, pick the top 5 ETFs by 12-month momentum among those trading above their 200-day moving average<br>
- Split the money equally between the picks<br>
- Sell any holding that closes below its 200-day average, without waiting for the next rebalance<br>
- Compare the result with buying and holding NIFTYBEES<br><br>

**Features**<br>
- Configurable holdings, lookback periods, rebalance frequency, commission and slippage<br>
- CAGR, Sharpe, Sortino, max drawdown, win rate and yearly returns<br>
- Equity curve and drawdown chart, with CSV and JSON exports<br>
- MCP server, so an AI assistant can run and compare backtests<br>
<h1>How to run this</h1><br><br>
- After downloading run pip install -r requirements.txt<br>
- Connect MCP AI Client to mcp_server.py
