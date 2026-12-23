"""The backtest: walk through history one day at a time, the way a real investor would.

THE STRATEGY IN PLAIN ENGLISH
  1. On the first trading day of each month (the "rebalance day") look at YESTERDAY's data.
  2. An ETF is "eligible" if yesterday it closed above its 200-day average (it is in an uptrend).
  3. Rank the eligible ETFs by momentum (price change over ~12 months). Pick the best `top_n`.
  4. Sell what we hold but did not pick, and buy what we picked, in equal amounts.
  5. Every other day: if something we hold closes below its 200-day average, sell it.
     It is not bought again until the next rebalance day.

We only ever use data up to yesterday's close to decide, so there is no peeking into the future.

ORDER OF EVENTS INSIDE ONE DAY
  morning (open):  pending exits -> monthly sells -> monthly buys (if buy_fill is "open")
  evening (close): trend exits   -> monthly buys (if buy_fill is "close")
"""
import numpy as np
import pandas as pd
from config import make_settings
#Step 1: Indicators
def add_signals(prices,s):
    close = prices["close"]
    sma = close.rolling(s["sma_period"]).mean()#s["sma_period"] is from config.py which is 200 unless overridden,close.rolling() holds a rolling window
    #of 200 close prices today + 199 previous .mean() calculates average on that
    momentum = close/close.shift(s["momentum_period"])-1#close price is divided by close.shift(s["momentum_period"]) which is closing price s["momentum_period"] candles before
    #and -1 converts this price ratio into percentage.
    eligible = (close>sma) & momentum.notna()#an etf is eligible if its close is above simple moving average, and momentum is not NaN
    if s["min_volume"] > 0:#If the volume filter where an ETF must be above a certain volume is active
        traded_value = (close * prices["volume"]).rolling(s["volume_window"]).mean()#calculate close price * volume for rolling window of volume_window days
        #and average it
        eligible = eligible & (traded_value>=s["min_volume"])#Its eligible if it was eligible above and traded_value above min-volume
    return sma,momentum,eligible
def find_rebalance_days(dates,every_n_months):
    first_day_of_month = ~dates.to_period("M").duplicated()#.to_period("M") convert full dates into Month and Year, because each and every date in a month
    #is now just month and year so we will apply.duplicate() whick will have 1st date as false(because its first) and rest as true, the ~ symbol will flip this
    #and make 1st true and rest false so we will be able to extract just 1st date of month
    right_month = np.asarray((dates.month - 1) % every_n_months ==0)#dates.month-1 substracts 1 from current month so it goes from 1 to 12 to 0 to 11 which makes
    #0 month evenly divisible by every number so every rebalancing will include january. we divide this by every_n_months and get remainder,
    #If every_n_months = 1: Every number divided by 1 has remainder 0, so all 12 months are True. If every_n_months = 3 (quarterly): Remainder is 0 for 0 (Jan), 3 (Apr), 6 (Jul), and 9 (Oct).
    #If every_n_months = 6 (half-yearly): Remainder is 0 for 0 (Jan) and 6 (Jul).If every_n_months = 12 (yearly): Remainder is 0 only for 0 (Jan).
    return first_day_of_month & right_month #This will be true when its first day of a month and that month is the right month

class Portfolio:
    def __init__(self,symbols,cash,commission,slippage_bps):
        self.cash = cash
        self.shares = {symbol: 0 for symbol in symbols}#Uses a dictionary comprehension to build a ledger mapping every ETF ticker to 0 shares (e.g., {"NIFTYBEES": 0, "GOLDBEES": 0, ...}).
        #Pre-filling every ticker with 0 ensures the code can safely look up self.shares[symbol] for any ETF at any time without crashing with a KeyError.
        self.last_price={}#Creates an empty dictionary which serves as a backup if an ETF has missing price(NaN) we can use self.last_price to see last closing price
        self.commission = commission
        self.slippage = slippage_bps/10000#Converts basis points (bps) into a decimal multiplier. One basis point equals 0.01% (0.0001), so dividing by 10_000 turns 10 bps into 0.001 (0.1%)
        self.trades=[]#Records every buy and sell
        self.round_trips=[]#Records completed positions from initial purchase till the ETF is sold
        self.open_trips={}#Records open positions
    def held(self):
        #Symbols we currently own
        return [symbol for symbol, count in self.shares.items() if count>0]#for all symbols in self.shares dict get all which have count>0
    def value(self,prices_today):
        #Cash plus value of all shares at today`s price
        total = self.cash#Cash lying in account
        for symbol in self.held():
            price = prices_today[symbol]#today`s price of each held ETF
            if pd.isna(price):#if price is NaN
                price = self.last_price[symbol]#use available last price
            total+=self.shares[symbol]*price#multiply price with shares held and add in total which is actual total value
        return total
    def buy(self,symbol,wanted,price,date,reason):
        #Buy upto wanted shares fewer if we cant afford them
        if wanted<=0 or pd.isna(price) or price<=0:
            return
        fill_price = price*(1+self.slippage)#slippage happens when we buy at market price and there is no seller on other side at same price so
        #we got filled at a bit higher price where there was a seller its called a slippage
        affordable = int(self.cash//(fill_price*(1+self.commission)))#we add commission into fill_price which is charged by broker for executing our trade
        #at the exchange, this total cost divides the cash which we have left in account, and this is floor division so it gives the lower whole number
        #because we cant buy fractional shares in India, this result is a float number which is converted into a integer.
        count = min(wanted,affordable)#minimum of shares we wanted or we can afford
        if count<=0:
            return
        cost = count*fill_price
        fee = cost*self.commission
        self.cash-=cost+fee
        self.shares[symbol]+=count
        self.last_price[symbol] = price
        trip = self.open_trips.setdefault(symbol,{"entry":date,"cost":0.0,"proceeds":0.0})#dict.set_default() returns value of key if it already exists or inserts
        #key with default value in dictionary
        trip["cost"]+=cost+fee
        self._record(date,symbol,"BUY",count,fill_price,fee,reason)
        #This is a internal helper method which allows to save data in self.trades without having to write it in both functions
    def sell(self,symbol,wanted,price,date,reason):
        #Sell upto wanted shares not more than we own
        count = min(wanted,self.shares[symbol])
        if count<=0 or pd.isna(price) or price<=0:
            return
        fill_price = price*(1-self.slippage)#The opposite from slippage on buy side where we sell the ETF get sold at lower price than we expect
        proceeds = count*fill_price
        fee = proceeds*self.commission
        self.cash+=proceeds-fee#substracting fee from cash we receive
        self.shares[symbol]-=count
        trip = self.open_trips[symbol]#Fetching the dictionary and from it the key symbol which was stored in it when we bought the ETF
        trip["proceeds"]+=proceeds-fee#Storing proceeds in dict
        if self.shares[symbol]==0:#This will work if we have sold all shares of the symbol
            self.round_trips.append({
                "symbol":symbol,"entry_date":trip["entry"],"exit_date":date,"days_held":(date-trip["entry"]).days,#subtracts two pandas Timestamp dates to get a time duration (Timedelta), then .days extracts the exact integer number of calendar days the position was held
                "cost":trip["cost"],"proceeds":trip["proceeds"],
                "pnl":trip["proceeds"]-trip["cost"],"return":trip["proceeds"]/trip["cost"]-1,
                "exit_reason":reason,})
            del self.open_trips[symbol]#The position is closed so we will delete the symbol and its info from open_trips
        self._record(date,symbol,"SELL",count,fill_price,fee,reason)
    def _record(self,date,symbol,side,count,fill_price,fee,reason):
        self.trades.append({"date":date,"symbol":symbol,"side":side,
                            "shares":count,"price":fill_price,"value":count*fill_price,
                            "fee":fee,"reason":reason})
def money_per_position(s,total_value,n_picked):
    #How many rupees each picked etf should get
    slots = s["top_n"] if s["fixed_slots"] else max(n_picked,1)#fixed_slots true will cause us to get a fixed fraction of cash always irrespective of number of valid ETFs
    #example "top_n" is 5 but for a month valid ETFs are 2 we will still have both of them  getting 1/5th of balance each where if its false it will divide available
    #balance by number of valid etfs so 2 valid etfs they will each get 50%
    #max(1) is there if n_picked ==0 then divisible by zero can cause error
    return total_value*s["investment_fraction"]/slots#investment_fraction is how much of balance we want to invest 1 will mean 100%
def buy_picks(portfolio,s,picks,prices_now,date,skip=()):
    #Buy each picked ETF upto its target amount.Best-ranked first, so if cash run out the worst miss out.
    if not picks:
        return
    target_money = money_per_position(s,portfolio.value(prices_now),len(picks))#Final target size that every picked ETF should reach when rebalance ends
    slippage = s["slippage_bps"]/10_000
    for symbol in picks:
        price = prices_now[symbol]
        if symbol in skip or pd.isna(price):
            continue
        missing_money = target_money-portfolio.shares[symbol]*price# for a symbol we are buying new then portfolio.shares[symbol]*price will be zero and for that symbol missing_money = target_money,
        #and if in a new month we are asked to buy more etf units of an already held etf then it will be target_money-portfolio.shares[symbol]*price
        count = int(missing_money//(price*(1+slippage)))#floor division will pick lower value after division and int converts resultant floar value into int
        portfolio.buy(symbol,count,price,date,"rebalance_buy")

def closed_below_sma(close_today,sma_today,symbol):
    close,sma = close_today[symbol],sma_today[symbol]
    return not pd.isna(close) and not pd.isna(sma) and close<sma#Returns boolean True or False. Returns True if close is not NaN, sma is not NaN and close<sma

#Actual Backtest Loop
def run_backtest(prices,settings=None):
    s=make_settings(settings)
    close_prices,open_prices = prices["close"],prices["open"]
    symbols = list(close_prices.columns)#Extracting ETF names which are columns in data.py where date is index, rest columns are name of ETFs and it show for each ETF
    #closing price on a particular date
    if s["benchmark"] and s["benchmark"] not in symbols:#If benchmark comparison is enabled and benchmark not in symbols
        raise ValueError(f"Benchmark {s['benchmark']!r}) has no price file in the data folder"
                         f"(found{len(symbols)} symbols, e.g. {symbols[:5]})."
                         f"Check BENCHMARK in config.py, or turn the benchmark off")#!r prints string with quotes around it.
    sma,momentum,eligible = add_signals(prices,s)
    dates = close_prices.index#For any confusion here or above here is what prices from data.py look like {
        #"open":   DataFrame(rows=Dates, columns=["NIFTYBEES", "GOLDBEES", "BANKBEES", ...]),
        #"close":  DataFrame(rows=Dates, columns=["NIFTYBEES", "GOLDBEES", "BANKBEES", ...]),
        #"volume": DataFrame(rows=Dates, columns=["NIFTYBEES", "GOLDBEES", "BANKBEES", ...]),
#}
    #Date (row index)	NIFTYBEES (col)	GOLDBEES (col)	BANKBEES (col)
    #2024-01-02	241.80	53.10	482.00
    #2024-01-03	240.20	53.40	479.50
    #2024-01-04	243.10	53.25	485.10
    is_rebalance_day = find_rebalance_days(dates,s["rebalance_months"])#This wouldnt remove non-rebalance days it will just make it false
    # Day 0 is skipped because every decision needs a "yesterday". We start on the first rebalance day
    # where at least one ETF was eligible yesterday.
    earliest = 1#This is index of the date, because we require at least 1 day before today so starting from index 1 not 0 which is taken as earliest date index
    stop = len(dates)#This is when to stop the index of end date
    if s["start"]:#if we were given a custom start date in config.py
        earliest = max(earliest,dates.searchsorted(pd.Timestamp(s["start"])))#pd.Timestamp converts a possible string date into a proper pandas date object
        #dates.searchsorted finds the exact index in dates where the date is located, max(earliest) compare the entered date index with earliest if user entered a date
        #whose index is before the earliest date index we will automatically choose max which is earliest so we dont accidently choose date before data is available
    if s["end"]:#If we gave a custom end date
        stop = dates.searchsorted(pd.Timestamp(s["end"]),side="right")#converting end into pd.Timestamp and choosing an index to right which is next index of end because
        #end is exclusive also we dont need to use min here because if a date is higher than the index of last date searchsorted will return len(dates) which is equal to
        #last date index+1 which is what we wrote above!
    first_day = None
    for i in range(earliest, stop):
        if is_rebalance_day[i] and eligible.iloc[i - 1].any():#Even after s["start"], the strategy waits until the first scheduled rebalance day (is_rebalance_day[i]) where at least one ETF passed the filter on the previous day (eligible.iloc[i - 1].any()
            first_day = i#.iloc[i - 1] is pandas' integer-position lookup—it grabs row i - 1 (yesterday). .any() returns True if at least one column in that row is True.
            break             #break stops the search loop as soon as first_day is found. If the loop finishes without ever finding one, first_day stays None and raises a ValueError.

    if first_day is None:
        raise ValueError("No rebalance day with an eligible ETF in the chosen period.")
    portfolio = Portfolio(symbols, s["initial_capital"], s["commission"], s["slippage_bps"])#Creates the portfolio tracker object starting with your initial cash, commission rules, and slippage settings.
    pending_exits = set()# Creates an empty Python set (an unordered collection of unique items) to remember any ETFs that triggered a sell signal at today's close and need to be sold at tomorrow morning's open only used when exit_fill = "next_open".
    rebalance_log = []
    
    # The equity curve starts as 100% cash on the day before the first rebalance.
    curve_dates = [dates[first_day - 1]]
    equity_list, exposure_list, positions_list = [s["initial_capital"]], [0.0], [0]
    #Four parallel lists that record one entry per day. They are seeded with Day 0 of the chart (dates[first_day - 1]), showing 100% initial cash, 0.0 market exposure, and 0 held positions right before the first trade happens.
    for i in range(first_day, stop):#Steps forward one trading day at a time from first_day up to stop - 1, remember these are date indexes not dates themselves.
        today = dates[i]
        open_today, close_today, sma_today = open_prices.iloc[i], close_prices.iloc[i], sma.iloc[i]
        buy_at_close = []#Resets a temporary list each morning to hold any rebalance picks scheduled to be bought at the end of the day instead of at the open.

        # ---------------- MORNING ----------------
        # 1) Sell the ETFs that closed below their average yesterday (only when exit_fill = "next_open").
        for symbol in portfolio.held():
            if symbol in pending_exits:
                portfolio.sell(symbol, portfolio.shares[symbol], open_today[symbol], today, "sma_exit")
        pending_exits.clear()
        #remember portfolio is the object of class Portfolio and 
        #Loops through every ETF currently held in the portfolio. If that ticker was in pending_exits yesterday evening, sells all shares (portfolio.shares[symbol]) at today's opening price (open_today[symbol]) with reason "sma_exit".
        # pending_exits.clear() empties the set once those morning sells are done. .clear is a built in method in sets
        
        # 2) The monthly rebalance. Decisions use yesterday's numbers only.
        if is_rebalance_day[i]:#Checks of today is a rebalance day because remember it gets from find_rebalance_days which return true false values for [i] index
            yesterday_eligible, yesterday_momentum = eligible.iloc[i - 1], momentum.iloc[i - 1]
            candidates = [symbol for symbol in symbols if yesterday_eligible[symbol]]#Builds a list of all ETFs whose eligibility was True yesterday.
            candidates.sort(key=lambda symbol: yesterday_momentum[symbol], reverse=True)#Sorts the eligible ETFs by looking up each ticker's momentum score (yesterday_momentum[symbol]). reverse=True puts the highest momentum scores at the front of the list.
            picks = candidates[: s["top_n"]]#Slices the top N strongest ETFs (for example, candidates[:3] picks the top 3).
            held_before = portfolio.held()

            # Sell the ETFs we no longer want, and trim the ones that are too big.
            target_money = money_per_position(s, portfolio.value(open_today), len(picks))
            #Calculates how much rupee capital each chosen ETF should ideally receive based on total portfolio value at today's open.
            for symbol in held_before:
                price = open_today[symbol]
                if pd.isna(price):
                    continue#If an ETF didn't trade at the open (NaN price), continue skips it safely instead of dividing by NaN
                wanted_shares = int(target_money // price) if symbol in picks else 0#If symbol is still in your picks, target_money // price (floor division) calculates the whole number of shares that fit inside target_money.
                #If symbol dropped out of picks, wanted_shares is 0.
                too_many = portfolio.shares[symbol] - wanted_shares
                if too_many > 0:
                    reason = "rebalance_sell" if wanted_shares == 0 else "rebalance_trim"
                    portfolio.sell(symbol, too_many, price, today, reason)#If you currently own more shares than wanted_shares, sells only the excess (too_many), labeling it "rebalance_sell" if exiting completely or "rebalance_trim" if simply reducing an overweight winner.

            # Buy the picks now, or this evening at the close.
            if s["buy_fill"] == "open":
                buy_picks(portfolio, s, picks, open_today, today)
            else:
                buy_at_close = picks
            #Depending on your buy_fill setting, either buys the picks right now at open_today or saves them in buy_at_close to buy at the end of the day.    

            rebalance_log.append({
                "date": today,
                "n_eligible": len(candidates),
                "selected": ",".join(picks),
                "momentum": ",".join(f"{yesterday_momentum[symbol]:.1%}" for symbol in picks),
                "kept": ",".join(symbol for symbol in picks if symbol in held_before),
                "bought": ",".join(symbol for symbol in picks if symbol not in held_before),
                "sold": ",".join(symbol for symbol in held_before if symbol not in picks),
            })
        
        # ---------------- EVENING ----------------
        # 3) Trend exit: sell anything that closed below its moving average today.
        exited_today = []
        for symbol in portfolio.held():
            if closed_below_sma(close_today, sma_today, symbol):
                if s["exit_fill"] == "close":
                    portfolio.sell(symbol, portfolio.shares[symbol], close_today[symbol], today, "sma_exit")
                else:
                    pending_exits.add(symbol)          # sell at tomorrow's open instead
                exited_today.append(symbol)
        #Checks every held ETF at the end of the day. If its closing price fell below its moving average (closed_below_sma(...)):
        #When exit_fill == "close", sells immediately at close_today[symbol].
        #Otherwise ("next_open"), adds symbol to pending_exits so tomorrow morning's Step 1 will sell it at the open.
        #Records symbol in exited_today so Step 4 won't accidentally buy it right back seconds later.        

        # 4) Monthly buys at the close, but never an ETF that is below its moving average right now.
        if buy_at_close:
            skip = [symbol for symbol in buy_at_close if closed_below_sma(close_today, sma_today, symbol)]
             #It checks every ETF on the shopping list (buy_at_close) even ones you didn't own before today and puts any ticker that closed below its moving average today into skip
            buy_picks(portfolio, s, buy_at_close, close_today, today, skip=skip + exited_today)
            #In Python, using + between two lists glues them together end-to-end into one bigger list
            #skip catches new picks you didn't own yet

        # 5) On the very last day, optionally sell everything.
        if i == stop - 1 and s["liquidate_at_end"]:
            for symbol in portfolio.held():
                price = close_today[symbol]
                if pd.isna(price):
                    price = portfolio.last_price[symbol]
                portfolio.sell(symbol, portfolio.shares[symbol], price, today, "end_of_backtest")
            pending_exits.clear()
            #On the final day of the backtest (i == stop - 1), if liquidate_at_end is True, 
            #closes out every remaining position so all trades appear in round_trips. If a symbol has no closing quote on that exact last day (pd.isna(price)), 
            # falls back to its most recent known price (portfolio.last_price[symbol]).

        # 6) End of day: record how much everything is worth.
        total = portfolio.value(close_today)
        curve_dates.append(today)
        equity_list.append(total)
        exposure_list.append((total - portfolio.cash) / total if total > 0 else 0.0)
        positions_list.append(len(portfolio.held()))
        portfolio.last_price.update(close_today.dropna().to_dict())
        #total = portfolio.value(close_today) computes cash plus the market value of all held shares at today's close.
        #Appends today's date, total equity, invested fraction ((total - portfolio.cash) / total), and position count to the four daily tracking lists.
        #portfolio.last_price.update(close_today.dropna().to_dict()) drops any NaN prices from close_today, 
        #converts the valid prices into a {symbol: price} dictionary, and updates portfolio.last_price so the portfolio always remembers each ETF's latest valid price.
    # ---- Package the results ----
    index = pd.DatetimeIndex(curve_dates)
    result = {
        "settings": s,
        "equity": pd.Series(equity_list, index, name="equity"),
        #pd.series convert Converts the raw Python lists into labeled pandas Series (indexed by DatetimeIndex) and DataFrame tables.
        "exposure": pd.Series(exposure_list, index, name="exposure"),
        "n_positions": pd.Series(positions_list, index, name="n_positions"),
        "trades": pd.DataFrame(portfolio.trades, columns=["date", "symbol", "side", "shares", "price",
                                                          "value", "fee", "reason"]),
        #pd.Dataframe converts into 2-d table which is made of multiple 1-d series. We are able to access trades because it is defined in __init__
        "round_trips": pd.DataFrame(portfolio.round_trips, columns=[
            "symbol", "entry_date", "exit_date", "days_held", "cost", "proceeds", "pnl", "return", "exit_reason"]),
        "rebalances": pd.DataFrame(rebalance_log),
        "open_positions": {symbol: portfolio.shares[symbol] for symbol in portfolio.held()},
        #open_positions uses a dictionary comprehension to map {symbol: share_count} for any ETFs still held when the backtest ended.
        "benchmark": None,
    }
    if s["benchmark"]:        # buy-and-hold of the benchmark ETF, scaled to the same starting money
        bench_prices = close_prices[s["benchmark"]].reindex(index).ffill()
        #Pulls the benchmark ETF's closing prices, aligns them to the exact same index dates as strategy's equity curve (.reindex(index)), and forward-fills any missing holiday/gap days (.ffill()).
        result["benchmark"] = (s["initial_capital"] * bench_prices / bench_prices.iloc[0]).rename(s["benchmark"])
        #Dividing every day's price by the Day 0 price (bench_prices.iloc[0]) gives cumulative growth (1.00, 1.05, 1.20, ...), and multiplying by initial_capital scales the buy-and-hold benchmark 
        #so it starts at the exact same rupee amount as the strategy. .rename(s["benchmark"]) attaches the ticker name to Series.name before returning result.
    return result
        