#Turning a backtest result into numbers, a printed summary, CSV files and a chart
import json
from pathlib import Path
import numpy as np
import pandas as pd
TRADING_DAYS = 252
#Statistics
def drawdown(equity):
    #how far below its previous peak the value is on each day.
    return equity/equity.cummax() -1
    #cummax means cumulative maximum meaning in a series the highest number which we have seen so far, so daily equity/max equity number seen so far.
    #we get how far are we from max, -1 tells how much drawdown we have from top
def curve_stats(equity,risk_free=0.0):
    #Performance numbers for equity curve used for strategy and benchmark
    daily = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days/365.25
    #Substracting start timestamp from end timestamp converting into days and dividing by approx number of days in year and find number of years
    total_return = equity.iloc[-1]/equity.iloc[0] - 1#Calculates overall equity growth from start to finish in percentage
    cagr = (equity.iloc[-1]/equity.iloc[0])**(1/years) -1 if years>0 else np.nan#Yearly growth rate, ** means to the power in python
    volatility = daily.std() * np.sqrt(TRADING_DAYS)#std() is standard deviation, we calculate standard deviation of daily returns and multiply
    #by square root of TRADING_DAYS which gives us volatility which is how much prices go up or down w.r.t mean
    excess = daily - risk_free/TRADING_DAYS#risk_free rate which is defaulted to zero means if rather than investing in strategy we would have put money
    #in a risk_free environment like bank fixed deposits or govt bonds, so excess return is strategy daily return - risk_free/TRADING_DAYS
    sharpe = excess.mean()/daily.std()*np.sqrt(TRADING_DAYS) if daily.std()>0 else np.nan#Computes the Sharpe Ratio (excess return per unit of total volatility). 
    #Multiplying the daily ratio by √TRADING_DAYS annualizes it
    downside = np.sqrt((np.minimum(excess,0)**2).mean())*np.sqrt(TRADING_DAYS)#Measures annualized downside volatility ignoring upside price spikes
    #np.minimum(excess,0) selects every negative excess value we square it and find mean and then find sqrt then that is multiplied by sqrt of TRADING_DAYS
    #making it an annual figure.
    sortino = excess.mean()*TRADING_DAYS/downside if downside>0 else np.nan#Computes the Sortino Ratio by dividing annualized excess return (excess.mean() * TRADING_DAYS) 
    #by downside volatility—rewarding strategies that deliver gains without deep downward swings.
    max_drawdown = drawdown(equity).min()#max_drawdown means max fall from top because drawdown are in negative .min() will capture the biggest fall from top
    return{
        "start":equity.index[0].date(),"end":equity.index[-1].date(),"years":years,#Finding start and end dates, .date() removes any timezone related information and keeps only date
        "final_value":equity.iloc[-1],"total_return":total_return,"cagr":cagr,
        "volatility":volatility,"sharpe":sharpe,"sortino":sortino,"max_drawdown":max_drawdown,
        "calmar":cagr/abs(max_drawdown) if max_drawdown <0 else np.nan,#dividing cagr with abs(max_drawdown) converting it into positive number if max_drawdown less than 0 meaning there 
        #was actually a drawdown
        "best_day":daily.max(), "worst_day":daily.min()
    }
def yearly_returns(equity):
    #Return for each calender year(the first year only counts from calender day)
    year_end_value = equity.groupby(equity.index.year).last()#equity.index.year pulls the 4 digit year from each date in index, .groupby groups together rows belonging to same year together,
    #.last() extracts final equity value in each bucket(the last trading day)
    year_start_value = year_end_value.shift(1)
    year_start_value.iloc[0] = equity.iloc[0]
    return year_end_value/year_start_value -1

def trade_stats(result):
    trades,trips = result["trades"],result["round_trips"]
    years = (result["equity"].index[-1] - result["equity"].index[0]).days/365.25
    has_trades = len(trades)>0
    stats={
        "n_fills":len(trades),
        "n_round_trips":len(trips),
        "total_fees":float(trades["fee"].sum()) if has_trades else 0.0,
        "turnover_per_year":trades["value"].sum()/2/result["equity"].mean()/years if has_trades and years>0 else 0.0,#Measures how many times per year the strategy rotates through its entire capital:
        #trades["value"].sum() addds rupee value of both buy and sell, we divide it by 2 selling an already bought etf shouldnt count as 2 times, divide by mean of equity and by total number of years
        #which annualizes the figure
        "avg_exposure":float(result["exposure"].mean()),
        "pct_days_invested":float((result["n_positions"]>0).mean()),#check days when n_positions>0 is true or false when true then calculate mean
        #using total n_positions and convert it to float
        "avg_positions":float(result["n_positions"].mean()),
    }
    if len(trips)>0:
        wins = trips[trips["pnl"]>0]
        losses = trips[trips["pnl"]<=0]
        stats.update({
            "win_rate":len(wins)/len(trips),#dividing number of wins by total number of trips
            "avg_win":wins["return"].mean() if len(wins) else np.nan,
            "avg_loss":losses["return"].mean() if len(losses) else np.nan,
            "profit_factor":wins["pnl"].sum()/abs(losses["pnl"].sum()) if losses["pnl"].sum()!=0 else np.nan,#Values above 1.0 indicate net profitability (for example, 2.2 means ₹2.20 earned for every ₹1.00 lost).
            "avg_days_held":trips["days_held"].mean(),
        })
    return stats
def summarize(result):
    #All the results of a run summarized in one dict
    risk_free = result["settings"]["risk_free"]    
    summary = {"strategy":curve_stats(result["equity"],risk_free),"trading":trade_stats(result)}
    if result["benchmark"] is not None:#Writing is not None instead of if result["benchmark"]: is essential here 
        #because result["benchmark"] is a pandas Series, and testing a Series directly as a boolean raises error
        summary["benchmark"] = curve_stats(result["benchmark"],risk_free)
    return summary    
#Saving files and chart
def save_outputs(result,summary,folder):
    #write csv files, summary.json and performance.png into 'folder. Returns list of files.
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    curve = pd.DataFrame({"equity":result["equity"],"exposure":result["exposure"],"n_positions":result["n_positions"],"drawdown":drawdown(result["equity"])})
    if result["benchmark"] is not None:
        curve[result["benchmark"].name] = result["benchmark"]#Adding stuff to a dataframe is similar to dictionary key:value pair but there is a major difference
        #curve has trading dates as its row index (2024-01-01, 2024-01-02, ...).result["benchmark"] is a pandas Series that also has trading dates as its index.
        #When curve[result["benchmark"].name] = result["benchmark"] runs, pandas lines up every date in result["benchmark"] with the exact matching date row in curve 
        #(and if any date were ever missing from the benchmark, pandas would safely fill that cell with NaN rather than shifting the numbers onto the wrong dates).
    curve.to_csv(folder/"equity_curve.csv",index_label="date")
    #exports csv file and writes date as label of index which is date
    result["trades"].to_csv(folder/"trades.csv",index=False)#Here dates exist as regular columns rather than index so no need for index
    result["round_trips"].to_csv(folder/"round_trips.csv",index=False)
    result["rebalances"].to_csv(folder/"rebalances.csv",index=False)
    everything = {"settings":result["settings"],**summary}#dictionary unpacking to merge "settings" alongside "strategy", "trading", and "benchmark" at the top level of one combined dictionary.
    (folder/"summary.json").write_text(json.dumps(everything,indent=2,default=str))#json.dumps(everything, indent=2, default=str) Converts everything into a formatted JSON string: 
    #indent=2 pretty-prints the JSON across multiple lines with 2-space indentation instead of cramming it onto a single line.
    #default=str prevents TypeError crashes on non-JSON-native objects inside everything (such as datetime.date objects in strat["start"] / strat["end"] or Path objects inside settings),
    # instructing json.dumps to serialize any unrecognized type via str(...).
    #.write_text(...) Writes that JSON string directly to summary.json using pathlib's built-in file writer.
    draw_chart(result,folder/"performance.png")
    return sorted(folder.iterdir())

def draw_chart(result,path):
    #Top: growth of starting money in log scale, Bottom: drawdown
    import matplotlib
    matplotlib.use("Agg")#Switched to matplotlib non-interactive Agg mode.sets Matplotlib's rendering engine to Anti-Grain Geometry (Agg),
    #a non-interactive backend used for saving plots directly to files without opening a GUI window
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    equity,bench = result["equity"],result["benchmark"]
    fig,(top,bottom) = plt.subplots(2,1,figsize=(11,7.5),sharex=True,gridspec_kw={"height_ratios":[3,1.2]})
    #fig stands for figure which is the entire blank piece of paper or window that holds everything   
    #(top,bottom) are the two axes which are the actual graphs where we plot actual data
    #plt.subplots(2,1) defines the grid layout 2 means 2 rows(stacked vertically) 1 means 1 column
    #figsize=(11,7.5) sets the physical size of entire image in inches as (width,height)• Here, the canvas will be 11 inches wide and 7.5 inches tall.
    #sharex=True will link the horizontal x-axis of both charts together Both charts will use the exact same X-axis scale (for example, the same dates or time range).
    #By default stacked charts are made 50/50 split in height • gridspec_kw lets you pass custom layout rules to the grid. "height_ratios": [3, 1.2] 
    # tells Matplotlib to make the top graph 2.5 times taller than the bottom graph (3 ÷ 1.2 = 2.5).
    #figsize sets the size of the whole page, while gridspec_kw decides how to divide that page between the charts.
    #Changing one doesn't replace the other:
    #• If you make figsize taller—say (11, 15)—both charts get taller, still keeping the 3 : 1.2 split.
    #• If you drop gridspec_kw, the page stays 11 × 7.5, but the two charts split the height 50/50.
    top.plot(equity.index,equity, color="#257de0", linewidth=2, label="Momentum strategy")#top.plot draws chart on top axes, equity.index is x-axis values, equity is y-axis value
    #label is label,1. Nothing appears on screen until you call top.legend().
    bottom.plot(equity.index,drawdown(equity)*100,color="#257de0", linewidth=1.5)
    #bottom axes chart we are plotting actual equity return on top and drawdown on bottom axes.
    if bench is not None:
        top.plot(bench.index,bench,color="#f47230", linewidth=2, label=f"{bench.name} buy & hold")
        bottom.plot(bench.index,drawdown(bench)*100,color="#f47230", linewidth=1.5)
    top.set_yscale("log")#Switches the top vertical axis to a logarithmic scale. On a multi-year compounding chart, a log scale makes equal vertical distances represent equal percentage gains 
    #(doubling from ₹1,00,000 to ₹2,00,000 takes the exact same visual height as doubling from ₹5,00,000 to ₹10,00,000), keeping early years readable instead of squashing them flat at the bottom.   
    top.set_title(f"Growth of INR{result['settings']['initial_capital']:,.0f}(log scale)",loc="left")
    #top.set_title(loc="left") places a left-aligned title on top chart
    top.yaxis.set_major_formatter(FuncFormatter(lambda value, _:f"Rs.{value:,.0f}"))
    #By default Matplotlib log axis shows numbers as 10^5 instead of 100000 which is scientific notation, so we wrote a FuncFormatter in a lambda function where it is mandatory any function handed to 
    #it must accept 2 arguments the numeric value and tick index position so we write value for numeric value and we dont need tick index so we use _ which in python is used to ignore 
    top.legend(frameon=False,loc="upper left")#Places the legend of the graph on upper left and without any border, so frameon=False
    bottom.set_ylabel("Drawdown(%)")#sets label for bottom axes y-axis as Drawdown(%)
    bottom.set_ylim(top=0)#sets the top edge of y-axis of bottom axes as 0 because drawdown is negative value
    for axis in (top,bottom):
        axis.grid(axis="y",color="#e6e6e6")
    #we iterate through top and bottom axes and for each of them add grid-lines starting from values on y-axis(so basically horizontal lines)
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    #Saves the chart to path with clarity of 150 dots per inch,bbox_inches="tight" trims excess outer margins while ensuring axis labels and titles are never cut off.
    #facecolor="white" forces a solid white background so dark-colored axis labels stay legible even when viewed in dark-mode apps.
    plt.close(fig)