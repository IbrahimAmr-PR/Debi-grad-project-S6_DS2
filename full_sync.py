"""
full_sync.py — Runs the COMPLETE pipeline after market close:
  Step 1: Force-update OHLCV from Yahoo Finance (even if today exists)
  Step 2: Scrape news for today
  Step 3: Score news with Gemini AI
  Step 4: Merge everything into the main database

Should be run AFTER market close (4:00 PM ET / 11:00 PM Cairo).
"""
import sys
import os
import json
import time
import shutil
import pandas as pd
import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(ROOT_DIR, "AI_Trader_System", "data", "live_raw_database.csv")
TEMP_STOCKS = os.path.join(ROOT_DIR, "AI_Trader_System", "data", "temp_new_stocks.csv")
TEMP_NEWS = os.path.join(ROOT_DIR, "AI_Trader_System", "data", "temp_new_news.csv")
TEMP_SCORES = os.path.join(ROOT_DIR, "AI_Trader_System", "data", "temp_new_scores.csv")

TICKERS = ["NVDA", "INTC", "AMD"]


def safe_write_csv(df, path):
    """Write CSV safely, handling Windows file locking issues."""
    tmp_path = path + ".tmp"
    try:
        df.to_csv(tmp_path, index=False)
        try:
            os.replace(tmp_path, path)  # atomic on Windows
        except PermissionError:
            # os.replace failed — file may be locked by another reader
            # Fallback: write directly using open()
            import gc
            gc.collect()  # free any lingering pandas file handles
            time.sleep(0.5)
            content = open(tmp_path, 'r', encoding='utf-8').read()
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            os.remove(tmp_path)
    except Exception as e:
        # Last resort: direct write
        print(f"  Write warning: {e}, trying direct write...")
        df.to_csv(path, index=False)


def step1_update_prices():
    """Force-refresh today's OHLCV data from Yahoo Finance."""
    print("=" * 50)
    print("  STEP 1: Fetching latest stock prices")
    print("=" * 50)
    
    try:
        import yfinance as yf
        from datetime import datetime, timedelta
    except ImportError as e:
        return False, f"Import error: {e}"
    
    if not os.path.exists(DB_PATH):
        return False, f"Database not found: {DB_PATH}"
    
    df = pd.read_csv(DB_PATH)
    df['date'] = pd.to_datetime(df['date'])
    
    last_date = df['date'].max()
    today = pd.Timestamp(datetime.now().date())
    
    # Fetch from last_date (to update its close) through today+1 (yfinance end is exclusive)
    start_date = last_date.strftime('%Y-%m-%d')
    end_date = (today + timedelta(days=1)).strftime('%Y-%m-%d')
    
    print(f"  DB last date: {last_date.strftime('%Y-%m-%d')}")
    print(f"  Fetching: {start_date} to {today.strftime('%Y-%m-%d')}")
    
    updated_rows = []
    
    for ticker in TICKERS:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(start=start_date, end=end_date)
            
            if hist.empty:
                print(f"  {ticker}: No data from Yahoo (market closed?)")
                continue
            
            hist = hist.reset_index()
            hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)
            
            for _, row in hist.iterrows():
                date_str = row['Date'].strftime('%Y-%m-%d')
                updated_rows.append({
                    'date': date_str,
                    'ticker': ticker,
                    'open': row['Open'],
                    'high': row['High'],
                    'low': row['Low'],
                    'close': row['Close'],
                    'volume': int(row['Volume'])
                })
                
            print(f"  {ticker}: Got {len(hist)} day(s) from Yahoo")
        except Exception as e:
            print(f"  {ticker}: Error - {str(e)[:100]}")
    
    if updated_rows:
        df_new = pd.DataFrame(updated_rows)
        
        # Update existing rows (overwrite close/high/low/volume with latest Yahoo data)
        for _, new_row in df_new.iterrows():
            mask = (df['date'] == pd.Timestamp(new_row['date'])) & (df['ticker'] == new_row['ticker'])
            if mask.any():
                # Update existing row with latest OHLCV
                idx = df[mask].index[0]
                df.loc[idx, 'open'] = new_row['open']
                df.loc[idx, 'high'] = new_row['high']
                df.loc[idx, 'low'] = new_row['low']
                df.loc[idx, 'close'] = new_row['close']
                df.loc[idx, 'volume'] = new_row['volume']
                print(f"  Updated {new_row['ticker']} {new_row['date']}: close={new_row['close']:.2f}")
            else:
                # New day — add it
                new_entry = new_row.to_dict()
                new_entry['political_score'] = 0.5
                new_entry['economic_score'] = 0.5
                new_entry['technical_score'] = 0.5
                df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
                print(f"  Added new row: {new_row['ticker']} {new_row['date']}")
        
        df = df.sort_values(['date', 'ticker']).reset_index(drop=True)
        safe_write_csv(df, DB_PATH)
        
        # Save temp for news scraper
        df_new.to_csv(TEMP_STOCKS, index=False)
        return True, f"Updated {len(updated_rows)} rows"
    else:
        # Save empty temp
        pd.DataFrame().to_csv(TEMP_STOCKS, index=False)
        return True, "No new data (market may be closed)"


def step2_scrape_news():
    """Scrape news for tickers for the dates we just fetched."""
    print("\n" + "=" * 50)
    print("  STEP 2: Scraping financial news")
    print("=" * 50)
    
    try:
        import yfinance as yf
    except ImportError as e:
        return False, f"Import error: {e}"
    
    # Get target dates from temp stocks or from DB (today)
    target_dates = set()
    if os.path.exists(TEMP_STOCKS):
        df_stocks = pd.read_csv(TEMP_STOCKS)
        if not df_stocks.empty:
            target_dates = set(pd.to_datetime(df_stocks['date']).dt.date)
    
    if not target_dates:
        # Fall back to today
        from datetime import datetime
        target_dates = {datetime.now().date()}
    
    print(f"  Target dates: {sorted(target_dates)}")
    
    news_data = []
    for ticker in TICKERS:
        try:
            stock = yf.Ticker(ticker)
            news_items = stock.news or []
            
            count = 0
            for item in news_items:
                content = item.get('content', {})
                if not content:
                    continue
                pub_date_str = content.get('pubDate')
                if not pub_date_str:
                    continue
                
                pub_date = pd.to_datetime(pub_date_str).date()
                
                if pub_date in target_dates:
                    news_data.append({
                        'date': pub_date.strftime('%Y-%m-%d'),
                        'ticker': ticker,
                        'title': content.get('title', ''),
                        'publisher': content.get('provider', {}).get('displayName', '')
                    })
                    count += 1
            
            print(f"  {ticker}: Found {count} relevant news items")
        except Exception as e:
            print(f"  {ticker}: News error - {str(e)[:100]}")
    
    df_news = pd.DataFrame(news_data)
    
    if not df_news.empty:
        # Aggregate multiple headlines per day per ticker
        df_news = df_news.groupby(['date', 'ticker'])['title'].apply(lambda x: ' | '.join(x)).reset_index()
        df_news.rename(columns={'title': 'combined_news'}, inplace=True)
        print(f"  Aggregated news for {len(df_news)} ticker-day(s)")
    else:
        print("  No matching news found")
    
    df_news.to_csv(TEMP_NEWS, index=False)
    return True, f"Found {len(news_data)} news items"


def step3_score_sentiment():
    """Score news headlines using Gemini or mock scoring."""
    print("\n" + "=" * 50)
    print("  STEP 3: Scoring news with AI")
    print("=" * 50)
    
    if not os.path.exists(TEMP_NEWS):
        print("  No news file. Skipping.")
        return True, "No news to score"
    
    df_news = pd.read_csv(TEMP_NEWS)
    if df_news.empty or 'combined_news' not in df_news.columns:
        print("  Empty news file. Skipping.")
        pd.DataFrame().to_csv(TEMP_SCORES, index=False)
        return True, "No news to score"
    
    # Try Gemini, fall back to mock
    model = None
    try:
        import google.generativeai as genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-2.0-flash')
            print("  Using Gemini API for scoring")
        else:
            print("  GEMINI_API_KEY not set. Using mock scoring.")
    except Exception as e:
        print(f"  Gemini import error: {e}. Using mock scoring.")
    
    import random
    scored_data = []
    
    for _, row in df_news.iterrows():
        text = row['combined_news']
        
        if model:
            try:
                prompt = f"""You are a financial sentiment analysis AI.
Analyze this news and assign three scores:
1. Political Score (-1 negative, 0 neutral, 1 positive)
2. Economic Score (-1 negative, 0 neutral, 1 positive) 
3. Technical Score (-1 negative, 0 neutral, 1 positive)
Return ONLY valid JSON: {{"political_score": N, "economic_score": N, "technical_score": N}}
News: {text}"""
                response = model.generate_content(prompt)
                result_str = response.text.strip().removeprefix('```json').removesuffix('```').strip()
                scores = json.loads(result_str)
                scored_data.append({
                    'date': row['date'],
                    'ticker': row['ticker'],
                    'political_score': int(scores.get('political_score', 0)),
                    'economic_score': int(scores.get('economic_score', 0)),
                    'technical_score': int(scores.get('technical_score', 0))
                })
                print(f"  Scored {row['ticker']} {row['date']}: {scores}")
                continue
            except Exception as e:
                print(f"  Gemini error for {row['ticker']}: {e}. Using mock.")
        
        # Mock scoring
        scores = {
            'political_score': random.choice([-1, 0, 1]),
            'economic_score': random.choice([-1, 0, 1]),
            'technical_score': random.choice([-1, 0, 1])
        }
        scored_data.append({
            'date': row['date'],
            'ticker': row['ticker'],
            **scores
        })
        print(f"  Mock scored {row['ticker']} {row['date']}: {scores}")
    
    df_scores = pd.DataFrame(scored_data)
    df_scores.to_csv(TEMP_SCORES, index=False)
    return True, f"Scored {len(scored_data)} items"


def step4_merge_sentiment():
    """Merge sentiment scores into the main database."""
    print("\n" + "=" * 50)
    print("  STEP 4: Merging sentiment into database")
    print("=" * 50)
    
    if not os.path.exists(TEMP_SCORES):
        print("  No scores to merge.")
        return True, "No scores"
    
    df_scores = pd.read_csv(TEMP_SCORES)
    if df_scores.empty:
        print("  Empty scores file. Nothing to merge.")
        return True, "No scores"
    
    df_db = pd.read_csv(DB_PATH)
    
    merged_count = 0
    for _, score_row in df_scores.iterrows():
        mask = (df_db['date'] == score_row['date']) & (df_db['ticker'] == score_row['ticker'])
        if mask.any():
            idx = df_db[mask].index[0]
            df_db.loc[idx, 'political_score'] = score_row['political_score']
            df_db.loc[idx, 'economic_score'] = score_row['economic_score']
            df_db.loc[idx, 'technical_score'] = score_row['technical_score']
            merged_count += 1
            print(f"  Updated sentiment: {score_row['ticker']} {score_row['date']} -> p={score_row['political_score']}, e={score_row['economic_score']}, t={score_row['technical_score']}")
    
    safe_write_csv(df_db, DB_PATH)
    
    # Cleanup temp files
    for f in [TEMP_STOCKS, TEMP_NEWS, TEMP_SCORES]:
        if os.path.exists(f):
            os.remove(f)
    
    print(f"  Merged {merged_count} sentiment rows")
    return True, f"Merged {merged_count} sentiment rows"


def full_sync():
    """Run the complete pipeline: Prices -> News -> Score -> Merge."""
    start_time = time.time()
    results = {}
    
    # Step 1
    ok, msg = step1_update_prices()
    results["1_data_update"] = {"success": ok, "output": msg}
    
    # Step 2 (run even if step 1 had no new days — we still want today's news)
    ok, msg = step2_scrape_news()
    results["2_news_scraper"] = {"success": ok, "output": msg}
    
    # Step 3
    ok, msg = step3_score_sentiment()
    results["3_gemini_scorer"] = {"success": ok, "output": msg}
    
    # Step 4
    ok, msg = step4_merge_sentiment()
    results["4_merge"] = {"success": ok, "output": msg}
    
    elapsed = round(time.time() - start_time, 1)
    results["status"] = "success"
    results["message"] = f"Full pipeline completed in {elapsed}s"
    results["elapsed_seconds"] = elapsed
    
    print(f"\n{'=' * 50}")
    print(f"  PIPELINE COMPLETE - {elapsed}s")
    print(f"{'=' * 50}\n")
    
    return results


if __name__ == "__main__":
    result = full_sync()
    print(json.dumps(result, indent=2))
