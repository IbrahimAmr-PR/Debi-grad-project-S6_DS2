import os
import sys
import time

def print_header(title):
    print("\n" + "="*50)
    print(f" 🚀 {title}")
    print("="*50 + "\n")

def main():
    print_header("AI TRADER SYSTEM STARTING")
    
    # Ask user for specific company
    target = input("Which company do you want to predict? (NVDA, INTC, AMD, or type ALL): ").strip().upper()
    if target not in ["NVDA", "INTC", "AMD", "ALL"]:
        print(f"Warning: '{target}' not recognized. Defaulting to ALL.")
        target = "ALL"
        
    print(f"\n[System] Target selected: {target}")
    print("[System] Step 1/4: Updating Stock Data...")
    os.system("python pipeline/1_data_updater.py")
    time.sleep(1)
    
    print("\n[System] Step 2/4: Scraping Latest News...")
    os.system("python pipeline/2_news_scraper.py")
    time.sleep(1)
    
    print("\n[System] Step 3/4: Generating AI Sentiment Scores (Gemini)...")
    os.system("python pipeline/3_gemini_scorer.py")
    time.sleep(1)
    
    print("\n[System] Step 4/4: Feature Engineering & Inference...")
    os.system(f"python pipeline/4_auto_engine.py {target}")
    
    print_header("PIPELINE COMPLETED SUCCESSFULLY")
    input("Press Enter to exit...")

if __name__ == "__main__":
    main()
