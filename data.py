from pathlib import Path
import pandas as pd
import sys
from config import DATA_FOLDER,ETF_LIST_FILE
EXCHANGE_SUFFIXES = (".NS",".BO")#If we want to fetch Indian tickers we have to use suffixes like .NS(NSE) and .BO(BSE)
MAX_GAP_DAYS = 5 #for a particular ETF there can be few days of missing price data max_gap_days is used to fill those missing dates
#with prices of last available price but only till max_gap_days for gap more than that we use NaN
NEEDED_COLUMNS=["date","open","high","low","close","volume"]
def clean_symbol(name):
    #This will convert niftybees.ns to 'NIFTYBEES'
    symbol = name.strip().upper()#.strip() removes leading or trailing spaces, .upper() will turn into uppercase
    for suffix in EXCHANGE_SUFFIXES:
        if symbol.endswith(suffix):
            symbol = symbol[: -len(suffix)]#String slicing, text[start:stop], so from empty(start) till length of suffix but -(meaning start from behind)
            #so from start till last 3 characters .NS is 3 characters
    return symbol
def fix_decimal_shifts(table, name=""):
    """Repair prices that are 10x or 100x too low for a few days (decimal point slipped)."""
    #This function was written because upon testing it was found out that some days in data of few etfs had accidental decimal shift to left making it look like
    #price crashed 99% in one day and it recovers 2 days later it was a data glitch(pretty common in free apis like Yfinance)
    table = table.copy()
    for column in ["open", "high", "low", "close"]:
        prices = table[column]
        typical = prices.rolling(21, center=True, min_periods=5).median()   # middle price of the nearby days
        ratio = prices / typical                                            # 1.0 = normal, 0.1 = a tenth of normal
        one_place = ratio.between(0.05, 0.2)       # about 1/10   -> decimal slipped 1 place
        two_places = ratio.between(0.005, 0.02)    # about 1/100  -> decimal slipped 2 places (99% "crash")
        if one_place.any() or two_places.any():
            table[column] = prices.mask(one_place, prices * 10).mask(two_places, prices * 100)
            print(f"[data] {name}: repaired {one_place.sum() + two_places.sum()} {column} price(s), "
                  f"first {prices.index[one_place | two_places][0].date()}", file=sys.stderr)
    return table
def read_one_csv(csv_file):
    table = pd.read_csv(csv_file)
    table.columns = [str(c).strip().lower() for c in table.columns]#Take columns of table and remove whitespace and lowercase so "Close ", "CLOSE", "close" all work.
    missing = [c for c in NEEDED_COLUMNS if c not in table.columns]  
    if missing:
        raise ValueError(f"{csv_file.name} is missing column(s) {missing}.")
    table = table[NEEDED_COLUMNS].copy()#extracting only required columns and copying them
    table["date"] = pd.to_datetime(table["date"].astype(str).str[:10])#extracting date converting it to string,extracting first 10 characters yyyy-mm-dd cutting out any
    #timezone +05:30 etc after date,.str[:10] was necessary because without .str rather than first 10 chars we would doing 1st 10 rows, then we convert all of the date to pd datetime object.
    table = table.drop_duplicates("date",keep="last").sort_values("date").set_index("date")#drop duplicate date keeping only last occurance,sort_values orders w.r.t date from oldest to newest      
    #and setting date column as index rather than 0,1,2
    table = table[(table[["open","high","low","close"]]>0).all(axis=1)]#Selects 4 columns from the dataframe,checks if they are above 0 if yes then true otherwise false,
    # If you tried table["open", "high", "low", "close"], pandas would look for a single column literally named ("open", "high", "low", "close") and throw a KeyError.
    # Using double brackets (table[[ ... ]]) tells pandas you want a subset of multiple columns, which returns a 2D DataFrame.
    #.all(axis=1) will check in every column in each row even if 1 column in any row is zero or negative the whole row is false. The outer table[] will only get rows which are true discarding others.
    return fix_decimal_shifts(table, csv_file.name)
def load_prices(folder=DATA_FOLDER):
    folder = Path(folder)
    if not folder.is_dir():#Checks whether folder doesnt exist or is not a directory
        raise FileNotFoundError(f"Data folder not found: {folder}\n"
                                f"Run download_data.py or put ETF csv files there")
    per_etf={}
    for csv_file in sorted(folder.glob("*.csv")):
        per_etf[clean_symbol(csv_file.stem)] = read_one_csv(csv_file)
    if not per_etf:
        raise FileNotFoundError(f"No CSV files found in the {folder}. Run download_data.py first")  
     # One shared list of dates: every day on which at least one ETF traded.      
    all_dates = pd.DatetimeIndex(sorted(set().union(*[t.index for t in per_etf.values()])))#per_etf.values() contain all dataframes of each etf file
    #t.index grabs date(which we made as an index before) the * does list unpacking which unpacks every single date from the list and send them individually 
    # into set().union() its a fast alternative to a for loop, because set receives one arguement at a time, .union combines all of these different unpacked 
    #dates and throws it into set which removes duplicates sorted sorts dates from oldest to newest, pd.DatetimeIndex converts it back into DatetimeIndex.
    def one_table(column):
        table = pd.DataFrame({symbol: t[column] for symbol,t in per_etf.items()}).reindex(all_dates)#from symbol and dataframes from per_etf dict extract symbol and df[column]
        #then convert into DataFrame and reindex w.r.t. all_dates and forces table to match master all_dates any date where an ETF had no data becomes NaN
        if column == "volume":
            return table.fillna(0.0)#If column is volume replace all NaN with 0.0 because 0 volume is legal(scrip didnt trade that day) where 0 price makes no sense
        #so it will be NaN
        return table.ffill(limit=MAX_GAP_DAYS)#This return will only be applicable on open and close(volume already exited above), ffill fills NaN values with last known applicable value
        #limit=MAX_GAP_DAYS will ensure that it will replace NaN values with last known price upto 5 days or whatever value of max_gap_days rest will remain NaN
    return {"open": one_table("open"), "close":one_table("close"), "volume":one_table("volume")}            
def load_etf_info(path=ETF_LIST_FILE):
    info = {}
    if not Path(path).exists():
        return info
    table = pd.read_csv(path)
    for _,row in table.iterrows():
        #Looping over dataframe row by row it outputs a tuple (index,Series).• In Python, a single underscore is a naming convention for a "throwaway" variable. 
        # Because .iterrows() returns two values (index and row), you must unpack both. Using _ signals to other programmers that you are ignoring the row's index and only care about the data inside the row.
        info[clean_symbol(str(row["Symbol"]))] = {"name":row.get("ETF Name"),"category":row.get("Category")}
        #extract each symbol and store in info as key of dict and create another dict for getting name and category.Using row.get("ETF Name") instead of row["ETF Name"] is a safe lookup: 
        # if a user's CSV only has a Symbol column and omits ETF Name or Category, .get() quietly returns None instead of crashing with a KeyError.
    return info    