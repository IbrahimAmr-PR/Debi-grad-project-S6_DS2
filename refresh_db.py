"""
refresh_db.py — Syncs the live database with the latest yfinance data.
- Adds any missing trading days.
- UPDATES existing rows with the latest OHLCV (e.g. replaces interim close with final close).
"""
import pandas as pd
import yfinance as yf
import os
import sys

DB_PATH = os.path.join(os.path.dirname(__file__), "AI_Trader_System", "data", "live_raw_database.csv")

def refresh():
    if not os.path.exists(DB_PATH):
        print(f"ERROR: Database not found at {DB_PATH}")
        return {"status": "error", "message": "Database not found"}

    df_db = pd.read_csv(DB_PATH)
    df_db['date'] = pd.to_datetime(df_db['date'])

    tickers = ["NVDA", "INTC", "AMD"]
    
    # Fetch last 10 trading days to cover any gaps + update today's interim data
    added = 0
    updated = 0

    for ticker in tickers:
        print(f"[{ticker}] Fetching latest data from Yahoo Finance...")
        try:
            hist = yf.Ticker(ticker).history(period="10d")
        except Exception as e:
            print(f"[{ticker}] yfinance error: {e}")
            continue

        if hist.empty:
            print(f"[{ticker}] No data returned from yfinance.")
            continue

        hist = hist.reset_index()
        hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)

        for _, row in hist.iterrows():
            date_val = pd.to_datetime(row['Date'].strftime('%Y-%m-%d'))
            mask = (df_db['date'] == date_val) & (df_db['ticker'] == ticker)

            new_ohlcv = {
                'open': row['Open'],
                'high': row['High'],
                'low': row['Low'],
                'close': row['Close'],
                'volume': row['Volume'],
            }

            if mask.any():
                # UPDATE existing row with fresh OHLCV
                for col, val in new_ohlcv.items():
                    df_db.loc[mask, col] = val
                updated += 1
            else:
                # INSERT new row
                new_row = {
                    'date': date_val,
                    'ticker': ticker,
                    **new_ohlcv,
                    'political_score': 0.5,
                    'economic_score': 0.5,
                    'technical_score': 0.5,
                }
                df_db = pd.concat([df_db, pd.DataFrame([new_row])], ignore_index=True)
                added += 1
                print(f"[{ticker}] Added missing day: {date_val.strftime('%Y-%m-%d')}")

    # Save
    df_db = df_db.sort_values(['date', 'ticker']).reset_index(drop=True)
    df_db['date'] = df_db['date'].dt.strftime('%Y-%m-%d')
    df_db.to_csv(DB_PATH, index=False)

    msg = f"Sync complete: {added} rows added, {updated} rows updated."
    print(msg)
    return {"status": "success", "added": added, "updated": updated, "message": msg}

if __name__ == "__main__":
    refresh()
