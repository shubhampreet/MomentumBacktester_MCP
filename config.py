from pathlib import Path
PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER/"HistoricalData_India"
ETF_LIST_FILE = PROJECT_FOLDER/"ETF_List"/"india_etf_list.csv"
RESULTS_FOLDER = PROJECT_FOLDER/"results_india"
BENCHMARK = "NIFTYBEES"
#Strategy Settings
DEFAULTS = {
    #Money and costs
    "initial_capital":100_000,
    "commission":0.001,#0.1% of traded value paid on every buy and sell
    "slippage_bps":0.0,#slippage is when we buy/sell in low volume situations we get filled at worst price than we expect
    #(100bps = 1%)
    
    #Strategy settings
    "top_n":5,#Hold these many ETFs at max at one time
    "rebalance_months":1,#1 = every month, 3 = every quarter,6 = Jan and July, 12 = once a year
    "sma_period":200,#SMA means simple moving average of period 200 days calculated with closing price
    "momentum_period":252,#momentum is price change in percent over last 252 trading days(approx 1 calendar year)
    "investment_fraction":1,#Max investment is 100%
    "fixed_slots":False,#In many months we will have not 5 valid ETFs we might have 1 or 2 or none, so if its False will split the money between
    #ETFs which qualified means if we have 10k and 2 etf qualified both will get 5k each (approx) if its True then it will used a fixed fraction 
    #Always so if its 1 ETF which qualified it will still use 10k/5 which is 2k.
    
    #Trades settings
    "buy_fill" : "open",#Buys will occur at open of rebalance day
    "exit_fill" : "close",#Exits happen at days close
    "liquidate_at_end" : True,#Sell every holding on last day of backtest
    
    #Optional filter: skip ETFs below a certain volume threshold
    "min_volume":0.0,#minimum average daily traded volume in rupees
    "volume_window":60,#average volume averaged over 60 days
    
    #Misc settings
    "start":None,#If we want backtest to start from a certain date(None = as early as possible)
    "end":None,#When to end the backtest(None = until last day of data)
    "risk_free":0.0,#Used to calculate Sharpe and Sortino Ratio
    "benchmark":BENCHMARK,#Final comparison of results with benchmark or not   
}
def make_settings(overrides=None):#overrides=None ensures we can just use default settings otherwise we would have to send a dict containing custom settings
    overrides = overrides or {}#In Python, None counts as "falsy" (treated like False), while a non-empty dictionary is "truthy." 
    #If overrides is None, None or {} evaluates to {} (an empty dictionary). 
    #This guarantees overrides is always a real dictionary from this point onward so the next line won't crash.
    unknown = [name for name in overrides if name not in DEFAULTS]#Iterates through all keys in overrides and check if they exist in DEFAULTS. If not they are stored in unknown.
    if unknown:
        raise ValueError(f"Unknown setting(s) {unknown}. Valid settings: {sorted(DEFAULTS)}")  #sorted(DEFAULTS) will return sorted alphabetically keys of DEFAULT
    s = {**DEFAULTS,**overrides}#** does dictionary unpacking which unpacks both key and value, first DEFAULTS is unpacked then overrides, then the keys of overrides which match keys of
    #DEFAULTS replace the default value turning into a new dictionary s remember original DEFAULTS dict is not touched.
    if s["benchmark"]:
        s["benchmark"] = s["benchmark"].strip().upper()
    if s["buy_fill"] not in ("open","close"):
        raise ValueError("buy_fill must be 'open' or 'close'")
    if s["exit_fill"] not in ("close","next_open"):
        raise ValueError("exit_fill must be 'close' or 'next_open'")
    if s["top_n"]<1:
        raise ValueError("top_n must be at least 1")
    if not 1<=s["rebalance_months"]<=12:
        raise ValueError("rebalance_months must be between 1 and 12")
    if not 0<s["investment_fraction"]<=1:
        raise ValueError("investment_fraction must be above 0 and at most 1")
    if s["sma_period"] <2:
        raise ValueError("sma_period must be at least 2")
    if s["momentum_period"] <1:
        raise ValueError("momentum_period must be at least 1")
    if s["initial_capital"] <=0:
        raise ValueError("initial_capital must be above 0")
    if not 0<=s["commission"]<0.1:
        raise ValueError("Commission is a fraction per trade, e.g. 0.001 for 0.1%")
    if s["slippage_bps"]<0:
        raise ValueError("slippage_bps must be 0 or more")
    return s