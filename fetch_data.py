import time
import requests
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("THU THẬP DỮ LIỆU TỪ COINGECKO API")
print("=" * 70)

class CryptoDataCollector:
    """Class để thu thập dữ liệu cryptocurrency từ CoinGecko API"""
    
    def __init__(self):
        self.base_url = "https://api.coingecko.com/api/v3"
        
    def get_top_coins(self, limit=100):
        """Lấy danh sách top coins theo market cap"""
        url = f"{self.base_url}/coins/markets"
        params = {
            'vs_currency': 'usd',
            'order': 'market_cap_desc',
            'per_page': limit,
            'page': 1,
            'sparkline': False,
            'price_change_percentage': '1h,24h,7d,30d'
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            df = pd.DataFrame(data)
            print(f"✓ Đã lấy thành công dữ liệu {len(df)} coins")
            return df
        except Exception as e:
            print(f"✗ Lỗi khi lấy dữ liệu: {e}")
            return None
    
    def get_historical_data(self, coin_id, days=365):
        """Lấy dữ liệu lịch sử giá của một coin"""
        url = f"{self.base_url}/coins/{coin_id}/market_chart"
        params = {
            'vs_currency': 'usd',
            'days': days,
            'interval': 'daily'
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            df = pd.DataFrame({
                'timestamp': [x[0] for x in data['prices']],
                'price': [x[1] for x in data['prices']],
                'market_cap': [x[1] for x in data['market_caps']],
                'volume': [x[1] for x in data['total_volumes']]
            })
            
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['coin_id'] = coin_id
            return df
        except Exception as e:
            print(f"✗ Lỗi khi lấy dữ liệu lịch sử {coin_id}: {e}")
            return None

def main():
    # Thu thập dữ liệu
    collector = CryptoDataCollector()
    df_coins = collector.get_top_coins(100)
    
    # Lưu dữ liệu top coins
    if df_coins is not None:
        df_coins.to_csv('data/top_coins.csv', index=False)
        print("✓ Đã lưu dữ liệu top coins vào data/top_coins.csv")
    
    print("\nLấy dữ liệu lịch sử cho top 10 coins...")
    top_coins = df_coins.head(10)['id'].tolist()
    historical_data = []
    
    for coin_id in top_coins:
        hist_df = collector.get_historical_data(coin_id, days=365)
        if hist_df is not None:
            historical_data.append(hist_df)
            print(f"✓ Đã lấy dữ liệu lịch sử cho {coin_id}")
        time.sleep(20)  # Tránh rate limit của API
    
    # Gộp và lưu dữ liệu lịch sử
    if historical_data:
        df_historical = pd.concat(historical_data, ignore_index=True)
        df_historical.to_csv('data/historical_data.csv', index=False)
        print("✓ Đã lưu dữ liệu lịch sử vào data/historical_data.csv")

if __name__ == "__main__":
    # Tạo thư mục data nếu chưa tồn tại
    import os
    os.makedirs('data', exist_ok=True)
    main()
    print("\n✅ Hoàn tất thu thập và lưu trữ dữ liệu!")