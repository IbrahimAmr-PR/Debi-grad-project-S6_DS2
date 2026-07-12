import os
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def update_stock_data():
    db_path = "AI_Trader_System/data/live_raw_database.csv"
    temp_path = "AI_Trader_System/data/temp_new_stocks.csv"
    
    if not os.path.exists(db_path):
        print(f"Error: Database {db_path} not found.")
        return
        
    df = pd.read_csv(db_path)
    df['date'] = pd.to_datetime(df['date'])
    
    last_date = df['date'].max()
    print(f"Last date in database: {last_date.strftime('%Y-%m-%d')}")
    
    start_date = last_date + timedelta(days=1)
    end_date = datetime.now()
    
    if start_date.date() > end_date.date():
        print("Database is already up to date for today!")
        # Create empty temp file
        pd.DataFrame().to_csv(temp_path, index=False)
        return
        
    start_str = start_date.strftime('%Y-%m-%d')
    # Add 1 day to end_date because yfinance end date is exclusive
    end_str = (end_date + timedelta(days=1)).strftime('%Y-%m-%d')
    
    tickers = ["NVDA", "INTC", "AMD"]
    print(f"Fetching data for {tickers} from {start_str} to {end_date.strftime('%Y-%m-%d')}...")
    
    new_data = []
    
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        # Fetch data
        hist = stock.history(start=start_str, end=end_str)
        
        if hist.empty:
            print(f"No new data found for {ticker}.")
            continue
            
        hist = hist.reset_index()
        # Ensure date is timezone-naive to match our DB
        hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)
        
        for _, row in hist.iterrows():
            new_data.append({
                'date': row['Date'].strftime('%Y-%m-%d'),
                'ticker': ticker,
                'open': row['Open'],
                'high': row['High'],
                'low': row['Low'],
                'close': row['Close'],
                'volume': row['Volume']
            })
            
    df_new = pd.DataFrame(new_data)
    
    if df_new.empty:
        print("Market might be closed. No new data fetched.")
    else:
        print(f"Successfully fetched {len(df_new)} new rows.")
        
    df_new.to_csv(temp_path, index=False)
    print(f"Saved temporary stock data to {temp_path}")

if __name__ == "__main__":
    update_stock_data()
