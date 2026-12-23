#MCP Server lets an AI Client use it. Start it by python mcp_server.py.
#Never use print() in this file because the stdout carries the MCP messages. Use sys.stderr for logs.
import functools
import hashlib
import json
import os
import re
import sys
from datetime import date,datetime
from pathlib import Path
import numpy as np
import pandas as pd
try:#Try using old mcp version 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer,Image
    from mcp.server.fastmcp.exceptions import ToolError
except:#If user has installed new MCP 2.x
    from mcp.server.mcpserver import MCPServer,Image
    from mcp.server.mcpserver.exceptions import ToolError
import backtest#Importing entire file as module
from config import DEFAULTS,RESULTS_FOLDER,make_settings  
from data import load_etf_info,load_prices
from report import save_outputs,summarize,yearly_returns
# Every run is saved in its own folder, so runs survive a restart and can be compared later.
# (MOMENTUM_RUNS_DIR lets the tests save somewhere else.)
RUNS_FOLDER = Path(os.environ.get("MOMENTUM_RUNS_DIR") or RESULTS_FOLDER / "runs" )###
mcp = MCPServer(#Creating server object and saving it in mcp variable
    "momentum-backtester",#This is the server display name which AI Clients show in their connected tools list
    instructions=(#These are sent directly to AI clients to make them understand how this works
        #We can write these as """ """ multi-line string but multi-line string is taken literally meaning next-line
        #and other indentation spaces will be stored in the text itself as /n etc. Whereas multiple "" strings inside
        #() are conjoined into a single string          
        "Backtests a monthly ETF momentum strategy with a moving average trend filter on Indian ETFs."
        "Typical flow: get_default_settings -> run_backtest(optionally with overrides)->"
        "get_run_data/get_chart to look closer -> compare_runs to compare variants."
        "current_signals shows what the strategy would hold right now. Any parameter you leave out"
        "uses its default. Results are not indicative of future returns because most Indian ETFs are"
        "only launched few years ago so Initial years of backtest have few ETFs to choose from"
        "whereas later years have more diverse list to choose from."
    ),
)
def tool(function):
    #By default if a function registered with @mcp.tool raises a normal python error ex ValueError, the MCP framework catches it and sends back a 
    #generic Error executing tool error, hiding actual reason.This function translates them into ToolError which even AI can read
    @functools.wraps(function)#Copies the identity of our original function,name,docstring and parameter type hints on to the wrapper function below
    def wrapper(*args,**kwargs):#Creates inner function that actually runs whenever an AI client invokes tool
        #*args and **kwargs are used because @tool is reused on every tool function and each tool uses different number of arguments so rather than guessing that
        # we use these *args for positional arguments example, order("NIFTYBEES", 10)	Matched by order (1st value goes to 1st parameter, 2nd to 2nd).
        #**kwargs for keyword arguments, order(symbol="NIFTYBEES", shares=10)	Matched by name (symbol=..., shares=...)
        try:
            return function(*args,**kwargs)#Runs our original function with all arguments and returns results if no error happens
        except(ValueError,FileNotFoundError,KeyError) as error:#Catches these 3 specific errors
            raise ToolError(str(error)) from error#raise ToolError re-raises error using MCP`s special ToolError class so AI client can also see the error
            #str(error) extracts the original error message text from original exception, from error keeps the original error attached in server logs so we can trace where it originated
    return mcp.tool()(wrapper)#returns the final registered tool
_prices = None#Creates a module-level variable at top to hold dictionary returned by load_prices
#Small Helper functions
def get_prices(reload=False):#The MCP Server runs in the background, reading csv files every single time takes time and resources so using get_prices() we load it once on first tool call and reuse it
    #on every subsequent call unless we pass reload=True after lets say re-downloading fresh CSV data
    global _prices#we will be able to access the global variable defined above
    if _prices is None or reload:#If there is no price data this is first time data has been requested, or fresh CSVs were just downloaded so cached copy need to be replaced.
        _prices = load_prices()#load the prices using the load_prices() function
    return _prices    
def given_only(values):
    #So basically when we call a tool and send parameters, the way this MCP is written it automatically defaults the params not written by use as None which also replaces the pre-defined in config.py
    #this doesnt happen when we run the program on its own without the mcp server 
    return{name: value for name, value in values.items() if value is not None}#extract name,value from values dict if value is not None(if value is not None checks whether that parameter actually has a value (using is not None rather than if value, so legitimate falsy values like 0 or False are kept)         
    #and add them into a dictionary again.
def to_plain(x):
    #Converting numpy and pandas into basic data types like dict, list, str, int, float, bool, None) before the MCP server sends a tool's response over JSON.    
    if isinstance(x,dict):#If its a dictionary probably containing complex data structures like pandas dates or Numpy numbers.
        return {str(key): to_plain(value) for key,value in x.items()}#Open the dictionary extract key,value pairs and convert key to string and value back to the function(recursion)
    if isinstance(x,(list,tuple,set)):
        return [to_plain(value) for value in x]#If its list,tuple or set send value to to_plain and put it into a list
    if isinstance(x,date):#Checks if x is a date, this includes Python datetime and Pandas Timestamp as well
        return x.isoformat()[:10]#Convert date into an ISO String and retaining first 10 characters yyyy-mm-dd chopping off any time zone etc.
    if isinstance(x,(bool,np.bool_)):#Checks if x is a Python boolean or Numpy boolean
        return bool(x) #return plain python bool
        #Important detail: In Python, bool is technically a subtype of int (True is 1, False is 0). Putting the bool check above the int check ensures True stays True instead of turning into the number 1.
    if isinstance(x,(int,np.integer)):#If x is an integer or numpy integer
        return int(x)#return normal python integer
    if isinstance(x,(float,np.floating)):#Catches python float and np.float
        return round(float(x),6) if np.isfinite(x) else None#If number is finite and a real number not NaN,inf or -inf(JSON crashes on these),return plain Python float with upto 6 digits
    return x
def run_folder(run_id):
    #This takes a run ID string,verifies verifies it is safe and actually exists on disk and return the Path object pointing to that saved runs folder inside RUNS_FOLDER
    if not re.fullmatch(r"[0-9A-Za-z\-]+",run_id):#fullmatch means every single character from start to finish to match not just part of the string,r"" means raw string it stops it to treat #\ as escape sequence. This allows only 0-9, A-Z, a-z and hyphens(-),+ means one or more of those characters(so empty string is rejected)
        raise ValueError("Invalid run_id")#• stops the function right away with a ValueError if run_id has anything else in it—like /, \, ., or spaces. That blocks path traversal tricks such as ../../etc, where .. tries to jump up into parent folders.
    folder = RUNS_FOLDER/run_id
    if not folder.is_dir():
        raise FileNotFoundError(f"No such run: {run_id}. Use list_runs to see the runs")
    return folder
def run_overview(run_id):
    #This function reads a saved backtest`s summary.json file and extracts its performance matrics along with only the settings which differ from default settings
    saved = json.loads((run_folder(run_id)/"summary.json").read_text())#Extract the summary.json file for that particular run_folder and read text from it, json.loads()
    #converts that JSON text into a python object(in this case a dictionary)
    strategy,trading = saved["strategy"],saved["trading"]
    benchmark = saved.get("benchmark") or {}#Get benchmark if it exists, dict.get() is safer way it wont crash if "benchmark" doesnt exists
    changed = {k:v for k,v in saved["settings"].items() if DEFAULTS.get(k)!=v}#Go through keys and values of settings dictionary(which itself is nested in saved dictionary)
    #use the keys of that dictionary(which are also same as keys of DEFAULTS dict) to fetch values of DEFAULTS dict and compare it with values of settings dictionary, if that is not
    #same store that key:value pair in changed dictionary
    return{
        "run_id":run_id,"changed_settings":changed,
        "cagr":strategy["cagr"],"total_return":strategy["total_return"],
        "final_value":strategy["final_value"],"sharpe":strategy["sharpe"],
        "max_drawdown":strategy["max_drawdown"],"volatility":strategy["volatility"],
        "benchmark_cagr":benchmark.get("cagr"),"benchmark_max_drawdown":benchmark.get("max_drawdown"),
        "round_trips":trading["n_round_trips"],"win_rate":trading.get("win_rate"),
        "avg_exposure":trading["avg_exposure"]
    } 
#The tools
@tool
def get_default_settings() -> dict:#Type hints are used by MCP SDK to generate tool schema so they are important here
    """Return the default strategy and execution settings, used whenever a parameter is left out"""
    #Docstring is important in being the tool description which the AI will read and decide which tool to use
    return to_plain({"market":"INDIA","currency":"INR",**DEFAULTS})#dictionary unpacking of DEFAULTS and see the resultant dictionary to to_plain
    #which removes anything other than basic python JSON safe types

@tool
def run_backtest(
    top_n: int | None = None,
    sma_period: int | None = None,
    momentum_period: int | None = None,
    rebalance_months: int | None = None,
    investment_fraction: float | None = None,
    fixed_slots: bool | None = None,
    buy_fill: str | None = None,
    exit_fill: str | None = None,
    initial_capital: float | None = None,
    commission: float | None = None,
    slippage_bps: float | None = None,
    min_volume: float | None = None,
    liquidate_at_end: bool | None = None,
    start: str | None = None,
    end: str | None = None,
    risk_free: float | None = None,
    benchmark: str | None = None,
) -> dict:
    """
    Run a backtest and return performance vs the benchmark (buy and hold), trade statistics,
    calendar-year returns and the latest rebalances. The run is saved and gets a run_id that the
    other tools(get_run_data,get_chart,compare_runs) use. Leave a parameter out to use its default.
    
    Parameters:
    top_n: max number of ETFs held(default 5)
    sma_period: an ETF must close above its average of this many days to be held(200 is default)
    momentum_period: momentum lookback in trading days; 252 = 12 months, 126 = 6 months(default 252)
    rebalance_months:1 = monthly, 3 = quarterly, 6 = Jan/July, 12 = yearly (default 1)
    investment_fraction: share of the money invested, 0 to 1(default 0.98)
    fixed_slots: True = each position gets investment_fraction/top_n even if fewer ETFs qualify;
                 False = split equally between the ETFs that qualify(default False)
    buy_fill: 'open' (default) or 'close' - when monthly buys happen on the rebalance day
    exit_fill: 'close' (default) = trend exit at that day`s close; 'next_open' = at the next day`s open
    initial_capital: starting money (default 100000)
    commission: per-trade commission as a fraction, 0.001 = 0.1%(default)                
    slippage_bps: extra bad price move per trade in basis points (default 0)
    min_volume: minimum average daily traded value in rupees to be eligible; 0 = off (default)
    liquidate_at_end: sell everything on the last day and pay the exit costs (default True)
    start/end: dates as YYYY-MM-DD (default: all available data)
    risk_free: yearly risk-free rate as a fraction, e.g. 0.065(default 0)
    benchmark: symbol to comapare with (default NIFTYBEES)
    """
    overrides = given_only(locals())#locals() is a python function which returns the dictionary of all variable available in the local scope(like within this function) till now
    #it also return parameters of a function so till now no variable has been defined in this function so it will return the parameters of the function and given_only will remove
    #the parameters with None.
    settings = make_settings(overrides)#sending overrides dictionary in make_settings making final settings
    prices = get_prices()
    result = backtest.run_backtest(prices,settings)#This is the reason we imported whole backtest.py rather than just module because name of both functions is same
    summary = summarize(result)
    #The run_id is the current time + SHA encrypted digest of the settings so that if we run 2 backtests of same settings we get similar code
    code = hashlib.sha1(json.dumps(settings,sort_keys=True,default=str).encode()).hexdigest()[:6]
    #json.dumps convert settings dictionary into a string,sort_keys=True forces dictionary keys into alphabetical order(so that if values of those keys are same, the sha digest also same)
    #default=str automatically converts anything which json doesnt recognize automatically as string into string. .encode converts the json string into raw string what the hashlib requires
    #hashlib.sha1().hexdigest()[:6], computes a SHA1 digest and extracts first 6 digits from that
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{code}"#calculates current date time and appends it with the code making our run_id
    save_outputs(result,summary,RUNS_FOLDER/run_id)
    strategy_years = yearly_returns(result["equity"])
    years = {int(year):{"strategy":value} for year,value in strategy_years.items()}#Even though yearly_returns() only return the value but because its a pandas series
    #it automatically has index attached to it which can be fetched like a dictionary and we store into a new dictionary(year was numpy int so we converted into simple int)
    #value is also numpy float we convert it into normal float later on when we write return
    if result["benchmark"] is not None:
        benchmark_years = yearly_returns(result["benchmark"])
        for year in years:
            years[year]["benchmark"] = benchmark_years.get(year)
        #for year in years fetches key of years dict, then we in that key`s value store another nested dict where "benchmark" is key
        #and that particular key`s value in benchmark_years is stored as value
    return to_plain({
        "run_id":run_id,
        "market":"INDIA",
        "output_folder":str(RUNS_FOLDER/run_id),#converting Pathlib.Path object into a string
        "data_through":prices["close"].index[-1],
        "settings":settings,
        "strategy":summary["strategy"],
        "benchmark":summary.get("benchmark"),
        "trading":summary["trading"],
        "calender_year_returns":years,
        "latest_rebalances":result["rebalances"].tail(3).to_dict("records"),#fetches last 3 rebalances rows from a dict put them each into dict, into a big list.
        #records turn each row into a dictionary where column become the keys and all of them in a list
        "open_positions_at_end":result["open_positions"],
        "note":"Survivorship-biased universe  (only ETFs that exist today) that grows over time; "
                "treat results as optimistic.",        
    })       
@tool
def list_runs(limit: int = 20) -> dict:#20 is the limit for runs meaning we will show at most 20 runs.
    #List saved backtest runs (newest runs) with key metrics and which settings differ from defaults.
    runs = []
    if RUNS_FOLDER.is_dir():
        for folder in sorted(RUNS_FOLDER.iterdir(),reverse=True)[:limit]:
            #iterating through RUNS_FOLDER, sorted(reverse=True) sort those Path objects alphabetically in decending order
            #because we have named them with dates newest runs will come on top, [:limit] will cut off at limit number
            if(folder/"summary.json").exists():
                runs.append(run_overview(folder.name))
    return to_plain({"runs":runs,"count":len(runs)})  
@tool
def compare_runs(run_ids: list[str]) -> dict:
    #So this is interesting we expect AI to read this typehint and doctsring below and when asked to compare runs it will automatically collect run_ids
    #and put them into a list of strings, we dont have to write code for it anywhere!(run_ids dont exist anywhere the AI will pass to it looking at typehint)
    """Side-by-Side key metrics for several saved runs(pass their run_ids)."""
    return to_plain({"comparison":[run_overview(run_id) for run_id in run_ids]})
    #this function is primarily there for exactly comparing 2 runs, the previous function had a list of top 20 runs, if we wanted to do more runs we couldnt ALSO,
    #that list had multiple runs stores in there, here we can send 2 run_ids for comparison and get comparison of those 2 runs only!
@tool
def get_run_data(run_id:str,section:str="rebalances",limit:int = 50,offset:int=0,symbol:str|None=None) -> dict:
    #section is choosing what to view if omitted defaults to rebalances,limit is max number of rows to call in one call,offset chooses how many rows to skip reading from top
    #Optional ETF ticker accepting a string or None defaulting to None
    """Page through the details of a saved run.
    section: 'rebalances' (monthly picks), 'trades' (every fill), 'round_trips (profit per position)
    or 'equity_monthly' (month-end portfolio value).
    limit/offset: which rows to return. symbol: only show trades/round trips of this ETF.""" 
    files = {"rebalances":"rebalances.csv","trades":"trades.csv","round_trips":"round_trips.csv","equity_monthly":"equity_curve.csv"}
    if section not in files:
        raise ValueError(f"section must be one of {sorted(files)}")
    table = pd.read_csv(run_folder(run_id)/files[section])#Reads that particular run with that particular section csv file
    if section == "equity_monthly":
        #So equity_monthly is attached to equity_curve.csv which contains equity levels of every day which is too much so we will convert them into once per month equity levels
        table["date"] = pd.to_datetime(table["date"])#converting date to datetime so we can do operations on it.
        table = table.set_index("date").resample("ME").last().reset_index()#set date as index for the table for the resample(), resample("ME")(ME means MonthEnd).last() will pull last
        #date rows for each month,.reset_index() will reset index and move date out of index. 
    if symbol and "symbol" in table.columns:
        #If symbol name is passed in parameters and is not None and in table we have a column named symbol
        table = table[table["symbol"] == symbol.upper()]#Boolean filtering—checks every row's "symbol" column against symbol.upper() and keeps only the True rows.
    page = table.iloc[offset: offset + limit]#Uses .iloc (integer-position slicing) to grab a window of rows starting at offset and ending right before offset + limit.
    return to_plain({"run_id": run_id, "section": section, "total_rows": len(table), "offset": offset,
                         "returned": len(page), "rows": page.to_dict("records")})#page.to_dict Converts the page DataFrame into a list of dictionaries—one {column: value} dictionary per row.    
@tool
def get_chart(run_id: str) -> Image:
    #get_chart function is the only function in mcp server which is returning an image, so we take in a string and give out Image
    """The equity curve and drawdown chart (strategy vs benchmark) of a saved run, as a PNG image."""
    chart_file = run_folder(run_id) / "performance.png"
    if not chart_file.exists():
        raise FileNotFoundError("No chart was saved for this run")
    return Image(path=chart_file)#Instead, wrapping chart_file in Image(path=chart_file) hands the Path object to the MCP SDK, which automatically handles the image transport behind the scenes
@tool
def current_signals(
    top_n: int | None = None,
    sma_period: int | None = None,
    momentum_period: int | None = None,
    min_volume: float | None = None,
    as_of: str | None = None,#Lets you inspect historical signals on any past date, When None, it defaults to the most recent trading day
    show: int = 20,#Controls how many total eligible ETFs are returned across top_picks and next_in_line combined.
) -> dict:
    """What the strategy would hold if it rebalanced on the next trading day: the eligible ETFs ranked
    by momentum, the top picks, and how many ETFs are filtered out by the moving average.
    as_of: a date YYYY-MM-DD to look at an earlier day (default: the latest data).
    show: how many ranked ETFs to list in total. The other parameters work like in run_backtest."""
    settings=make_settings(given_only({"top_n": top_n, "sma_period": sma_period,
                                         "momentum_period": momentum_period,
                                         "min_volume": min_volume}))
    #Why given_only({...}) lists 4 keys explicitly instead of using locals(): In run_backtest(), every parameter belonged in settings, so given_only(locals()) worked directly. 
    #Here, as_of and show only control how current_signals() formats its output—they are not strategy parameters in config.DEFAULTS. Passing an explicit 4-key dictionary ensures only strategy overrides reach make_settings().
    prices = get_prices()
    sma, momentum, eligible = backtest.add_signals(prices, settings)
    dates = prices["close"].index
    if as_of is None:
            day = len(dates) - 1#Last available trading day
    else:
        day = dates.searchsorted(pd.Timestamp(as_of), side="right") - 1#If you pass as_of="2026-12-13" (a Sunday when the NSE was closed), an exact lookup like dates.get_loc("2026-12-13") would fail because Sunday isn't in dates
        #Finds index of as_of date
        if day < 0:
            raise ValueError("as_of is before the first date in the data")
    table = pd.DataFrame({"close": prices["close"].iloc[day], "sma": sma.iloc[day],
                              "momentum": momentum.iloc[day], "eligible": eligible.iloc[day]})#Adding all these values in a new dataframe called table.
    #Also see we are fetching using index day by using .iloc
    table = table.dropna(subset=["close"])                       # only ETFs that have a price that day
    table["pct_above_sma"] = table["close"] / table["sma"] - 1#Adds a new column showing how far above or below its moving average each ETF closed
    ranked = table[table["eligible"]].sort_values("momentum", ascending=False)#First filters table using boolean indexing to keep only ETFs where eligible is True (passed the SMA trend filter, momentum lookback, and volume threshold), then sorts them from highest momentum to lowest.
    #Also remember boolean indexing inner table["eligble"] checks true/false values,outer one actually does the filter
    n_below_sma = int((table["close"] <= table["sma"]).sum())#table["close"] <= table["sma"] produces a True/False Series, .sum() counts how many True values exist (True == 1, False == 0), and int(...) converts the resulting NumPy integer into a plain Python int.
    info = load_etf_info()
    
    def describe(rows, first_rank):
        out = []
        for rank, (symbol, row) in enumerate(rows.iterrows(), start=first_rank):
            # rows is a pandas DataFrame .iterrows() steps through that table one row at a time.
            # enumerate() wraps around .iterrows() to add a running counter.
            #start=first_rank tells Python where to begin counting instead of the default 0 (for example, if first_rank = 1, the counter goes 1, 2, 3...).
            #Because enumerate() wraps around .iterrows(), each step now produces a nested structure: (counter, (index, row_data)).
            out.append({"symbol": symbol, "name": info.get(symbol, {}).get("name"),
                        "category": info.get(symbol, {}).get("category"), "rank": rank,
                        "momentum": row["momentum"], "close": row["close"], "sma": row["sma"],
                        "pct_above_sma": row["pct_above_sma"]})
        return out          
    return to_plain({
            "as_of": dates[day],
            "data_through": dates[-1],
            "settings_used": {name: settings[name] for name in
                              ("top_n", "sma_period", "momentum_period", "min_volume")},
            "n_with_data": len(table),
            "n_eligible": len(ranked),
            "n_below_sma": n_below_sma,
            "top_picks": describe(ranked.head(settings["top_n"]), 1),
            "next_in_line": describe(ranked.iloc[settings["top_n"]: show], settings["top_n"] + 1),
            "note": "Signals as of that day's close; the backtest would act on them on the next rebalance day.",
        })
@tool
def list_etfs(category: str | None = None) -> dict:
    #This tool checks the list of ETFs in our file and check if they have price history or not
    """The ETFs that have price data, with name, category and the dates their data covers.
    category: only list ETFs whose category contains this text (needs the category column in the ETF list)."""
    prices = get_prices()
    info = load_etf_info()
    etfs = []
    for symbol in prices["close"].columns:
        details = info.get(symbol, {})
        if category and category.lower() not in str(details.get("category")).lower():
            continue
        closes = prices["close"][symbol].dropna()
        etfs.append({"symbol": symbol, "name": details.get("name"), "category": details.get("category"),
                     "first_date": closes.index[0], "last_date": closes.index[-1], "rows": len(closes)})
    return to_plain({"count": len(etfs), "etfs": etfs})
@tool
def refresh_data(symbols: list[str] | None = None) -> dict:
    #This tool refreshes data of all symbols from yfinance if no arguments are given, but if we pass arguments
    #then only those are downloaded
    """Re-download the full price history from Yahoo Finance (about a minute for all ETFs), then reload it.
    symbols: only refresh these (default: every symbol in the ETF list). Needs internet access."""
    from download_data import refresh          # imported here: it needs yfinance, which is only needed now
    outcome = refresh([s.upper() for s in symbols] if symbols else None)
    prices = get_prices(reload=True)
    return to_plain({**outcome, "data_through": prices["close"].index[-1],
                     "n_symbols": len(prices["close"].columns)})#**outcomes is doing dictionary unpacking so it is merged into a bigger dict
    #with data_through and n_symbols


if __name__ == "__main__":#executed when MCP AI Client runs this directly
    print("momentum-backtester MCP server starting", file=sys.stderr)#in general mcp uses sys.stdout to communicate with mcp client
    #so send this print message through stderr so that we dont end up breaking the communication
    mcp.run()#run mcp server
    
            
    
    
    
