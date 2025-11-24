import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
from datetime import datetime, timedelta
from wordcloud import WordCloud
import networkx as nx
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_style('whitegrid')

# ==================== PHẦN 1: ĐỌC DỮ LIỆU ====================
print("=" * 70)
print("BƯỚC 1: ĐỌC DỮ LIỆU TỪ FILES")
print("=" * 70)

try:
    df_coins = pd.read_csv('data/top_coins.csv')
    df_historical = pd.read_csv('data/historical_data.csv')
    
    df_historical['date'] = pd.to_datetime(df_historical['date'])
    
    print(f"✓ Đã đọc dữ liệu {len(df_coins)} coins")
    print(f"✓ Đã đọc dữ liệu lịch sử cho {len(df_historical['coin_id'].unique())} coins")
except:
    print(f"Fetch data error")

print(df_historical)

# ==================== PHẦN 2: XỬ LÝ & CHUẨN HÓA DỮ LIỆU ====================
print("\n" + "=" * 70)
print("BƯỚC 2: XỬ LÝ & CHUẨN HÓA DỮ LIỆU")
print("=" * 70)

print("\nKiểm tra giá trị thiếu:")
print(df_coins.isnull().sum())

df_coins['ath_change_percentage'].fillna(0, inplace=True)
df_coins['atl_change_percentage'].fillna(0, inplace=True)
df_coins['price_change_percentage_1h_in_currency'].fillna(0, inplace=True)

print("\nTạo các cột đặc trưng mới...")

# 1. Volatility Score 
df_coins['volatility_score'] = (
    abs(df_coins['price_change_percentage_24h_in_currency']) + 
    abs(df_coins['price_change_percentage_7d_in_currency'])
) / 2

# 2. Market Dominance (%)
total_market_cap = df_coins['market_cap'].sum()
df_coins['market_dominance'] = (df_coins['market_cap'] / total_market_cap) * 100

# 3. Volume to Market Cap Ratio
df_coins['volume_to_mcap_ratio'] = df_coins['total_volume'] / df_coins['market_cap']

# 4. Price Performance Score (30 days)
df_coins['performance_score'] = df_coins['price_change_percentage_30d_in_currency']

# 5. Risk Category
def categorize_risk(volatility):
    if volatility < 5:
        return 'Low Risk'
    elif volatility < 15:
        return 'Medium Risk'
    else:
        return 'High Risk'

df_coins['risk_category'] = df_coins['volatility_score'].apply(categorize_risk)

# 6. Market Cap Category
def categorize_market_cap(mcap):
    if mcap > 100_000_000_000:
        return 'Large Cap'
    elif mcap > 10_000_000_000:
        return 'Mid Cap'
    else:
        return 'Small Cap'

df_coins['market_cap_category'] = df_coins['market_cap'].apply(categorize_market_cap)

print(f"✓ Đã tạo {len(df_coins.columns)} cột dữ liệu")
print(f"✓ Các cột mới: volatility_score, market_dominance, volume_to_mcap_ratio, performance_score, risk_category, market_cap_category")

numerical_cols = ['current_price', 'market_cap', 'total_volume', 'price_change_percentage_24h']
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_coins[numerical_cols])
scaled_cols = [col + '_scaled' for col in numerical_cols]
df_coins[scaled_cols] = scaled_data

# ==================== PHẦN 3: TRỰC QUAN HÓA DỮ LIỆU ====================
print("\n" + "=" * 70)
print("BƯỚC 3: TẠO CÁC BIỂU ĐỒ TRỰC QUAN")
print("=" * 70)

import os
os.makedirs('charts', exist_ok=True)

# ========== 1. HISTOGRAM / BOXPLOT / VIOLIN ==========
print("\n1. Tạo Histogram, Boxplot, Violin Plot...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Histogram - Price Distribution
axes[0, 0].hist(df_coins['current_price'], bins=30, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Distribution of Current Prices', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Price (USD)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_yscale('log')

# Histogram - 24h Change
axes[0, 1].hist(df_coins['price_change_percentage_24h'], bins=30, color='lightcoral', edgecolor='black')
axes[0, 1].set_title('Distribution of 24h Price Change (%)', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Price Change (%)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)

# Boxplot - Price by Risk Category
df_coins.boxplot(column='volatility_score', by='risk_category', ax=axes[1, 0])
axes[1, 0].set_title('Volatility Score by Risk Category', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Risk Category')
axes[1, 0].set_ylabel('Volatility Score')
plt.sca(axes[1, 0])
plt.xticks(rotation=45)

# Violin Plot
sns.violinplot(data=df_coins, x='market_cap_category', y='volume_to_mcap_ratio', ax=axes[1, 1])
axes[1, 1].set_title('Volume/Market Cap Ratio by Market Cap Category', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Market Cap Category')
axes[1, 1].set_ylabel('Volume/Market Cap Ratio')

plt.tight_layout()
plt.savefig('charts/1_histogram_boxplot_violin.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/1_histogram_boxplot_violin.png")
plt.close()

# ========== 2. LINE / AREA CHART (Time Series) ==========
print("\n2. Tạo Line và Area Chart...")

# Lấy top 5 coins
top5_coins = df_coins.head(5)['id'].tolist()
df_top5_hist = df_historical[df_historical['coin_id'].isin(top5_coins)]

# Line Chart
fig = px.line(df_top5_hist, x='date', y='price', color='coin_id',
              title='Price Evolution of Top 5 Cryptocurrencies (1 Year)',
              labels={'price': 'Price (USD)', 'date': 'Date', 'coin_id': 'Coin'},
              template='plotly_white')
fig.update_layout(hovermode='x unified', height=600)
fig.write_html('charts/2_line_chart_interactive.html')
print("✓ Đã lưu: charts/2_line_chart_interactive.html")

# Area Chart
fig, ax = plt.subplots(figsize=(14, 7))
for coin in top5_coins[:3]:
    coin_data = df_top5_hist[df_top5_hist['coin_id'] == coin]
    ax.fill_between(coin_data['date'], coin_data['price'], alpha=0.3, label=coin)
    ax.plot(coin_data['date'], coin_data['price'], linewidth=2)

ax.set_title('Price Area Chart - Top 3 Cryptocurrencies', fontsize=16, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price (USD)', fontsize=12)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('charts/2_area_chart.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/2_area_chart.png")
plt.close()

# ========== 3. SCATTER + REGRESSION ==========
print("\n3. Tạo Scatter Plot với Regression...")

fig = px.scatter(df_coins.head(50), 
                 x='market_cap', 
                 y='total_volume',
                 size='current_price',
                 color='price_change_percentage_24h',
                 hover_name='name',
                 title='Market Cap vs Trading Volume (Top 50 Coins)',
                 labels={'market_cap': 'Market Cap (USD)', 
                        'total_volume': '24h Trading Volume (USD)',
                        'price_change_percentage_24h': '24h Change (%)'},
                 color_continuous_scale='RdYlGn',
                 template='plotly_white')
fig.update_layout(height=600)
fig.write_html('charts/3_scatter_interactive.html')
print("✓ Đã lưu: charts/3_scatter_interactive.html")

fig, ax = plt.subplots(figsize=(12, 7))

X = df_coins['market_cap'].values.reshape(-1, 1)
y = df_coins['total_volume'].values.reshape(-1, 1)

mask = ~(np.isnan(X.flatten()) | np.isnan(y.flatten()))
X_clean = X[mask].reshape(-1, 1)
y_clean = y[mask].reshape(-1, 1)

model = LinearRegression()
model.fit(X_clean, y_clean)
y_pred = model.predict(X_clean)

scatter = ax.scatter(df_coins['market_cap'], df_coins['total_volume'], 
                    c=df_coins['price_change_percentage_24h'], 
                    cmap='RdYlGn', s=100, alpha=0.6, edgecolors='black')
ax.plot(X_clean, y_pred, color='red', linewidth=3, label=f'Regression Line (R² = {model.score(X_clean, y_clean):.3f})')

ax.set_title('Market Cap vs Volume with Regression', fontsize=16, fontweight='bold')
ax.set_xlabel('Market Cap (USD)', fontsize=12)
ax.set_ylabel('24h Trading Volume (USD)', fontsize=12)
ax.set_xscale('log')
ax.set_yscale('log')
plt.colorbar(scatter, ax=ax, label='24h Price Change (%)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('charts/3_scatter_regression.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/3_scatter_regression.png")
plt.close()

# ========== 4. HEATMAP CORRELATION ==========
print("\n4. Tạo Heatmap Tương quan...")

corr_cols = ['current_price', 'market_cap', 'total_volume', 
             'price_change_percentage_24h_in_currency', 'price_change_percentage_7d_in_currency',
             'volatility_score', 'volume_to_mcap_ratio']

correlation_matrix = df_coins[corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Correlation Heatmap - Cryptocurrency Metrics', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('charts/4_heatmap_correlation.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/4_heatmap_correlation.png")
plt.close()

# ========== 5. TREEMAP ==========
print("\n5. Tạo Treemap...")

fig = px.treemap(df_coins.head(30), 
                 path=['market_cap_category', 'name'], 
                 values='market_cap',
                 color='price_change_percentage_24h',
                 color_continuous_scale='RdYlGn',
                 title='Cryptocurrency Market Cap Treemap (Top 30)',
                 hover_data={'market_cap': ':,.0f', 'price_change_percentage_24h': ':.2f'})
fig.update_layout(height=700)
fig.write_html('charts/5_treemap_interactive.html')
print("✓ Đã lưu: charts/5_treemap_interactive.html")

fig = px.sunburst(df_coins.head(30),
                  path=['market_cap_category', 'risk_category', 'name'],
                  values='market_cap',
                  color='price_change_percentage_24h',
                  color_continuous_scale='RdYlGn',
                  title='Cryptocurrency Market Hierarchy (Sunburst Chart)')
fig.update_layout(height=700)
fig.write_html('charts/5_sunburst_interactive.html')
print("✓ Đã lưu: charts/5_sunburst_interactive.html")

# ========== 6. WORDCLOUD ==========
print("\n6. Tạo WordCloud...")

text = ' '.join(df_coins['name'].tolist())

wordcloud = WordCloud(width=1600, height=800, 
                      background_color='white',
                      colormap='viridis',
                      max_words=100).generate(text)

fig, ax = plt.subplots(figsize=(16, 8))
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis('off')
ax.set_title('Cryptocurrency Names WordCloud', fontsize=20, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('charts/6_wordcloud.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/6_wordcloud.png")
plt.close()

# ========== 7. NETWORK GRAPH ==========
print("\n7. Tạo Network Graph...")

G = nx.Graph()

top_20 = df_coins.head(20)
for _, row in top_20.iterrows():
    G.add_edge(row['risk_category'], row['market_cap_category'])
    G.add_edge(row['market_cap_category'], row['name'])

fig, ax = plt.subplots(figsize=(16, 12))
pos = nx.spring_layout(G, k=0.5, iterations=50)

node_colors = []
for node in G.nodes():
    if node in df_coins['risk_category'].unique():
        node_colors.append('lightcoral')
    elif node in df_coins['market_cap_category'].unique():
        node_colors.append('lightblue')
    else:
        node_colors.append('lightgreen')

nx.draw_networkx(G, pos, 
                 node_color=node_colors,
                 node_size=1000,
                 font_size=9,
                 font_weight='bold',
                 edge_color='gray',
                 alpha=0.8,
                 ax=ax)

ax.set_title('Cryptocurrency Network: Risk -> Market Cap -> Coins', 
             fontsize=16, fontweight='bold', pad=20)
ax.axis('off')
plt.tight_layout()
plt.savefig('charts/7_network_graph.png', dpi=300, bbox_inches='tight')
print("✓ Đã lưu: charts/7_network_graph.png")
plt.close()

# ========== BONUS: INTERACTIVE DASHBOARD ==========
print("\n8. Tạo Interactive Dashboard...")

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Top 10 by Market Cap', 
                    'Price Change 24h Distribution',
                    'Volume vs Market Cap',
                    'Performance Score by Category'),
    specs=[[{'type': 'bar'}, {'type': 'histogram'}],
           [{'type': 'scatter'}, {'type': 'box'}]]
)

# Bar chart - Top 10 Market Cap
top10 = df_coins.head(10)
fig.add_trace(
    go.Bar(x=top10['name'], y=top10['market_cap'], name='Market Cap',
           marker_color='skyblue'),
    row=1, col=1
)

# Histogram - 24h Change
fig.add_trace(
    go.Histogram(x=df_coins['price_change_percentage_24h'], name='24h Change',
                 marker_color='lightcoral'),
    row=1, col=2
)

# Scatter - Volume vs Market Cap
fig.add_trace(
    go.Scatter(x=df_coins['market_cap'], y=df_coins['total_volume'],
               mode='markers', name='Coins',
               marker=dict(size=8, color=df_coins['price_change_percentage_24h'],
                          colorscale='RdYlGn', showscale=True),
               text=df_coins['name']),
    row=2, col=1
)

# Boxplot - Performance by Category
for category in df_coins['market_cap_category'].unique():
    cat_data = df_coins[df_coins['market_cap_category'] == category]
    fig.add_trace(
        go.Box(y=cat_data['performance_score'], name=category),
        row=2, col=2
    )

fig.update_layout(height=900, showlegend=False, title_text="Cryptocurrency Dashboard")
fig.write_html('charts/8_interactive_dashboard.html')
print("✓ Đã lưu: charts/8_interactive_dashboard.html")

df_coins.to_csv('cryptocurrency_data.csv', index=False)