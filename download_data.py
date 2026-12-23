import random
import sys
import time
import pandas as pd
from config import DATA_FOLDER,ETF_LIST_FILE
from data import EXCHANGE_SUFFIXES,clean_symbol
COLUMNS = ["Date","Close","High","Low","Open","Volume"]
def symbols_from_list():
    if not ETF_LIST_FILE.exists():#ETF_LIST_FILE is a csv file containing name of ETFs available in market with their category and full name
        raise FileNotFoundError(f"ETF list not found: {ETF_LIST_FILE}\n"
                                f"Create it with the columns Category,Symbol,ETF Name(only Symbol is required).")
    table = pd.read_csv(ETF_LIST_FILE)
    symbol_column = next((c for c in table.columns if str(c).strip().lower() == "symbol"),None)#for c in table.columns iterate through columns of file 
    #like Category,Symbol,ETF Name, if str(c).strip().lower() =="symbol" converts into string remove whitespaces lowercases it and compare to "symbol"
    #if its true 'c' hands back the value 'next' stores the very first iteration of it and throws everything else away which is symbol if not found None 
    # stop from crashing, the very same logic can be implemented using an if inside for loop with break.
    if symbol_column is None:
        raise ValueError(f"{ETF_LIST_FILE.name} needs a 'Symbol' column found ({list(table.columns)})")
    symbols = [str(s).strip() for s in table[symbol_column].dropna() if str(s).strip()]
    #s in table[symbol_column].dropna() iterates through the symbol_column in table and drops any NaN values, if str(s).strip() meaning if the value is non empty
    #because an empty string is false so only non-empty values will be true so if its non empty we will return str(s).strip we will return symbol stringed and removed
    #any whitespaces
    if not symbols:
        raise ValueError(f"{ETF_LIST_FILE} has no symbols yet - add your ETFs, one Symbol per row.")
    return list(dict.fromkeys(symbols))#this is like list(set(symbols)) which removes duplicates but set juggles the order, dict.fromkeys create a temporary dict with ticker
    #name as keys because there can not be duplicate keys so it removes duplicates and retains order this is then converted back to list using list()

def yahoo_tickers(symbol):
    #Yfinance dont fetch Indian tickers automatically, it needs suffixes like .NS(NSE), .BO(BSE)
    symbol = symbol.strip().upper()#Removing whitespace and uppercasing name of symbol
    if symbol.endswith(EXCHANGE_SUFFIXES):#.endswith accepts strings or tuple of strings, if passed a tuple it will check with every element in tuple and return True if any string in tuple matches it.
        #so this checks if csv already has exchange_suffixes
        return [symbol]#if yes return name of symbol in list
    return [f"{symbol}.NS",f"{symbol}.BO"]#if not then create a list with 2 names first with suffix .NS and other with .BO this is a fallback list,first we will try using first suffix if it doesnt work we 
    #will try second.

def _fetch(ticker): #This underscore is a naming convention in python telling its an internal helper function inside download_data.py rather than be imported from outside
    #Fetches one ticker`s full history, returns a table or none if nothing exists
    import yfinance as yf # imported here so the rest of the project works without yfinance installed
    table = yf.Ticker(ticker).history(period="max",interval="1d",auto_adjust = True,actions=False)#Fetches the ticker data from yfinance api, with period="max" meaning full data from starting to end available in api,
    #interval tells it should be daily data(Open,High,Low,Close) of full day, auto_adjust=True automatically adjusts the price of tickers w.r.t. splits and dividends, its makes it close to the chart data we see on charting 
    #softwares. actions=False create separate columns for corporate actions like splits and dividends but we dont need any info about them as price data is already adjust w.r.t. that.
    if table is None or table.empty:
        return None#in different versions of yfinance if data for ticker is not there or there is some other error we can either get empty dataframe or None.
    table = table.reset_index()#yfinance dont by default move date column as column like others which can be save into csv, this moves the date into column.
    table = table.rename(columns={table.columns[0]:"Date"})#Fetching the first column of table and renaming it to Date, depending on versions it might be named Date,Datetime,index etc.
    table["Date"] = table["Date"].astype(str).str[:10]#This fetches all dates from Date column convert them into strings and do string slicing starting from start till first 10 characters 
    #which is actual date yyyy-mm-dd rest which mostly is timezones and other data is thrown away.
    for column in ("Open","High","Low","Close"):
        table[column] = pd.to_numeric(table[column],errors="coerce")
        #Go through each price column in table and convert them into numbers int or float(just in case there is some in string or other type),but if its empty or somewhere its written N/A
        #instead of crashing we write NaN in that place
    table["Volume"] = pd.to_numeric(table["Volume"],errors="coerce").fillna(0)#same thing convert volume into numbers but instead of writing NaN replace with zero, because volume could 
    #not be reported for a day, for price 0 is bad it means price crashed to zero next day but volume 0 is not illegal, there could be certain ticker where volume is not available so turning it to 0 is fine
    table = table.dropna(subset=["Close"])#Check if any close price column has NaN drop that whole row
    table = table[table["Close"]>0].drop_duplicates("Date",keep="last").sort_values("Date")
    #Take values from Close column which are greater than zero, then drop duplicate Date rows keep the last one and sort the table by Date from oldest to newest.
    return table[COLUMNS] if not table.empty else None#Using list columns return only these columns because sometimes we can have more columns in data which are not required,
    #also irrespective of how api sends them back they will be returned in this order only. Also because we have put full list inside this it will extract full table
def download_one(symbol,retries=3):
    #Full history for one symbol(NSE first, then BSE) or none if both fail
    for ticker in yahoo_tickers(symbol):#for each symbol picking up .NS or .BO suffix(.NS first because its written before)
        for attempt in range(1,retries+1):#These are retries if we fail, starting from 1 and ending at retries +1(because end is exclusive)
            try: #Try block
                table = _fetch(ticker)#We fetch data of that ticker with the suffix
                if table is not None:
                    return table#If we received data we get out of function
                break#If table is None but there was no error as well meaning api is working but probably the symbol suffix is wrong, meaning the symbol is on BSE(.BO) rather than NSE(.NS)
                     #So this will make us exit the inner for loop which does multiple attempts because there is need to re-try if the symbol doesnt exist on the exchange, so we exit inner for
                     #loop and enter outer for loop which does it through another suffix(.BO)  
            except Exception:#This will be triggered in an actual error situation rate limits, or connection timeout etc.
                time.sleep(2*attempt)#So this will timeout w.r.t. attempt number so 1st attempt 2 sec timeout, 2nd 4 sec, 3rd 6 sec timeout
    return None            
def refresh(symbols=None,on_progress=None):
    #Download given symbols, default: the whole ETF list. An old file is only replaced if new download worked.
    symbols = list(dict.fromkeys(symbols)) if symbols else symbols_from_list()#so if we passed symbols here it will remove duplicates and without changing order send them to list, else it will just use
    #the ETFs provided in the file
    DATA_FOLDER.mkdir(parents=True,exist_ok=True)#So we are creating the DATA_FOLDER where csvs will be saved it will also create parent directories and if already exist its okay.
    updated,failed = {},[]
    for number,raw_symbol in enumerate(symbols,start=1):
        symbol = clean_symbol(raw_symbol)#The file here is without the suffix which will be used when we save our file
        table = download_one(raw_symbol)#download symbol from api
        if table is None:
            failed.append(symbol)#if download failed append symbol to failed list
            message = f"[{number}/{len(symbols)}] {symbol}: FAILED (any existing file is left untouched)"
        else:
            table.to_csv(DATA_FOLDER/f"{symbol}.csv",index=False)#If it was successful save it to DATA_FOLDER with name of symbol and .csv extention,index=False prevents any auto indexing like 0,1,2
            updated[symbol] = len(table)#In updated dict save symbol as key and length of table(number of days) as value
            message = (f"[{number}/{len(symbols)}] {symbol}: {len(table)} rows," f"{table['Date'].iloc[0]} -> {table['Date'].iloc[-1]}")
        if on_progress:
            on_progress(message) 
        time.sleep(random.uniform(0.3,0.8))#random.uniform will generate random float numbers between 2 numbers and time.sleep will make us stop after each ticker until we send next api request
    return {"updated":updated,"failed":failed}                          

if __name__ =="__main__":#This will only execute if the program is run directly in command line like python download_data.py
    outcome = refresh(sys.argv[1:] or None, on_progress=print)#When we are running in cli, sys.argv is python`s list of everthing we typed sys.argv[0] is the filename "download_date.py" so doing slicing [1:]
    #means everything after that is taken as arguement in refresh but if sys.argv[1:] is an empty list its None so instead of arguments load symbols from etf_list csv
    #Hands print to on_progress function so it will now print at each step
    if outcome["failed"]:
        print("\nFailed:"," ".join(outcome["failed"]))#.join will convert the list into string
        sys.exit(1)#we will exit with code 1,normally exiting with code 0 it means success 1 means at least 1 download failed.
        