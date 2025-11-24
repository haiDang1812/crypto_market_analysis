import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import networkx as nx
import plotly.figure_factory as ff
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Crypto Market Analysis",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
        .story-text {
            font-size: 18px;
            line-height: 1.6;
            color: #31333F;
            background: #f0f2f6;
            padding: 20px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .metric-card {
            background: white;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=300)  
def load_data():
    try:
       
        df_coins = pd.read_csv('data/top_coins.csv')
        df_hist = pd.read_csv('data/historical_data.csv')
        
       
        df_hist['date'] = pd.to_datetime(df_hist['date'])
        
        # Calculate additional metrics
        # 1. Volatility Score
        df_coins['volatility_score'] = (
            abs(df_coins['price_change_percentage_24h_in_currency']) + 
            abs(df_coins['price_change_percentage_7d_in_currency'])
        ) / 2

        # 2. Market Dominance
        total_market_cap = df_coins['market_cap'].sum()
        df_coins['market_dominance'] = (df_coins['market_cap'] / total_market_cap) * 100

        # 3. Volume to Market Cap Ratio
        df_coins['volume_to_mcap_ratio'] = df_coins['total_volume'] / df_coins['market_cap']

        # 4. Performance Score (30 days)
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
        market_cap_bins = [0, 1e9, 10e9, 100e9, np.inf]
        market_cap_labels = ['< $1B', '$1B-$10B', '$10B-$100B', '> $100B']
        df_coins['market_cap_category'] = pd.cut(df_coins['market_cap'], 
                                               bins=market_cap_bins, 
                                               labels=market_cap_labels)
        
        return df_coins, df_hist
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None

df_coins, df_hist = load_data()

if df_coins is not None and df_hist is not None:
    # Title and Introduction
    st.title("📊 Crypto Market Analysis Dashboard")
    
    st.markdown("""
        <div class='story-text'>
        Welcome to our Crypto Market Analysis Dashboard! This interactive visualization tells the story
        of the current cryptocurrency market landscape. We'll explore market capitalization, price movements,
        and trading volumes of the top cryptocurrencies to understand market trends and patterns.
        </div>
    """, unsafe_allow_html=True)

    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Total Market Cap", 
                 f"${df_coins['market_cap'].sum()/1e12:.2f}T",
                 f"{df_coins['price_change_percentage_24h_in_currency'].mean():.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("24h Volume", 
                 f"${df_coins['total_volume'].sum()/1e9:.2f}B",
                 "Trading Activity")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        btc_dom = (df_coins.iloc[0]['market_cap'] / df_coins['market_cap'].sum()) * 100
        st.metric("Bitcoin Dominance",
                 f"{btc_dom:.1f}%",
                 f"{df_coins.iloc[0]['price_change_percentage_24h_in_currency']:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col4:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Active Cryptocurrencies",
                 len(df_coins),
                 "Tracked Coins")
        st.markdown("</div>", unsafe_allow_html=True)

    # Market Overview Story
    st.markdown("""
        <div class='story-text'>
        <h3>📈 Market Overview</h3>
        The cryptocurrency market is highly dynamic, with Bitcoin maintaining its position as the dominant force.
        The market is segmented into different capitalization tiers, from the giants like Bitcoin and Ethereum
        to emerging projects. Let's explore how market value is distributed across these segments.
        </div>
    """, unsafe_allow_html=True)

    # Plot 1: Market Cap Treemap
    st.subheader("Market Capitalization Distribution")
    df_top30 = df_coins.head(30).copy()
    fig_treemap = px.treemap(
        df_top30,
        path=['market_cap_category', 'name'],
        values='market_cap',
        color='price_change_percentage_24h_in_currency',
        color_continuous_scale=['red', 'yellow', 'green'],
        title='Market Cap Treemap (Top 30 Cryptocurrencies)'
    )
    fig_treemap.update_layout(height=600)
    st.plotly_chart(fig_treemap, use_container_width=True)

    # Price Trends Story
    st.markdown("""
        <div class='story-text'>
        <h3>💹 Price Trends Analysis</h3>
        Understanding price movements is crucial in the crypto market. The following chart shows
        the price evolution of the top 5 cryptocurrencies, revealing their relative performance
        and market dynamics over time.
        </div>
    """, unsafe_allow_html=True)

    # Distributions Analysis
    st.subheader("Price and Volatility Distributions")
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hist_price = px.histogram(
            df_coins,
            x='current_price',
            title='Distribution of Current Prices',
            labels={'current_price': 'Price (USD)'},
            log_y=True
        )
        fig_hist_price.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_hist_price, use_container_width=True)
    
    with col2:
        fig_hist_change = px.histogram(
            df_coins,
            x='price_change_percentage_24h',
            title='Distribution of 24h Price Change (%)',
            labels={'price_change_percentage_24h': 'Price Change (%)'}
        )
        fig_hist_change.add_vline(x=0, line_color='red', line_dash='dash')
        fig_hist_change.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_hist_change, use_container_width=True)

    # Risk Analysis
    st.subheader("Risk Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        risk_dist = df_coins['risk_category'].value_counts()
        fig_risk = px.pie(
            values=risk_dist.values,
            names=risk_dist.index,
            title='Distribution of Risk Categories',
            color_discrete_sequence=['red', 'yellow', 'green']
        )
        st.plotly_chart(fig_risk, use_container_width=True)
    
    with col2:
        fig_box = px.box(
            df_coins,
            x='risk_category',
            y='volatility_score',
            title='Volatility Score by Risk Category',
            color='risk_category',
            color_discrete_sequence=['red', 'yellow', 'green']
        )
        st.plotly_chart(fig_box, use_container_width=True)

    # Price Evolution
    st.subheader("Price Evolution of Top Cryptocurrencies")
    top5_coins = df_coins.head().name.tolist()
    df_top5_hist = df_hist[df_hist['coin_id'].isin(top5_coins)]
    
    if not df_top5_hist.empty:
        fig_line = px.line(
            df_top5_hist,
            x='date',
            y='price',
            color='coin_id',
            labels={'price': 'Price (USD)', 'date': 'Date', 'coin_id': 'Cryptocurrency'},
            title='Price Evolution - Top 5 Cryptocurrencies'
        )
        fig_line.update_layout(height=500)
        st.plotly_chart(fig_line, use_container_width=True)
        
    # Correlation Heatmap
    st.subheader("Correlation Analysis")
    corr_cols = ['current_price', 'market_cap', 'total_volume', 
                 'price_change_percentage_24h_in_currency', 'price_change_percentage_7d_in_currency',
                 'volatility_score', 'volume_to_mcap_ratio']
    correlation_matrix = df_coins[corr_cols].corr()
    
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=correlation_matrix,
        x=corr_cols,
        y=corr_cols,
        text=correlation_matrix.round(2),
        texttemplate='%{text}',
        textfont={'size': 10},
        colorscale='RdBu',
        zmin=-1,
        zmax=1
    ))
    fig_heatmap.update_layout(
        title='Correlation Heatmap - Cryptocurrency Metrics',
        height=600
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    # Market Activity Story
    st.markdown("""
        <div class='story-text'>
        <h3>📊 Market Activity Analysis</h3>
        Trading volume is a key indicator of market activity and liquidity. The following visualization
        shows the relationship between market cap and trading volume, helping identify which cryptocurrencies
        are most actively traded relative to their size.
        </div>
    """, unsafe_allow_html=True)

    # Market Structure Analysis
    st.subheader("Market Structure Analysis")
    
    # Market Cap vs Volume with Regression
    df_top50 = df_coins.head(50).copy()
    
    # Prepare data for regression
    X = df_top50['market_cap'].values.reshape(-1, 1)
    y = df_top50['total_volume'].values.reshape(-1, 1)
    
    # Remove NaN values
    mask = ~(np.isnan(X.flatten()) | np.isnan(y.flatten()))
    X_clean = X[mask].reshape(-1, 1)
    y_clean = y[mask].reshape(-1, 1)
    
    # Fit regression
    model = LinearRegression()
    model.fit(X_clean, y_clean)
    y_pred = model.predict(X_clean)
    
    # Create scatter plot with regression line
    fig_scatter = go.Figure()
    
    # Add scatter points
    fig_scatter.add_trace(
        go.Scatter(
            x=df_top50['market_cap'],
            y=df_top50['total_volume'],
            mode='markers',
            marker=dict(
                size=10,
                color=df_top50['price_change_percentage_24h_in_currency'],
                colorscale='RdYlGn',
                showscale=True,
                colorbar=dict(title='24h Price Change %')
            ),
            text=df_top50['name'],
            name='Coins'
        )
    )
    
    # Add regression line
    fig_scatter.add_trace(
        go.Scatter(
            x=X_clean.flatten(),
            y=y_pred.flatten(),
            mode='lines',
            line=dict(color='red', width=2),
            name=f'Regression (R² = {model.score(X_clean, y_clean):.3f})'
        )
    )
    
    fig_scatter.update_layout(
        title='Market Cap vs Trading Volume (Top 50) with Regression',
        xaxis_title='Market Cap (USD)',
        yaxis_title='24h Trading Volume (USD)',
        xaxis_type='log',
        yaxis_type='log',
        height=600
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Market Hierarchy (Sunburst)
    st.subheader("Market Hierarchy Analysis")
    fig_sunburst = px.sunburst(
        df_coins.head(30),
        path=['market_cap_category', 'risk_category', 'name'],
        values='market_cap',
        color='price_change_percentage_24h_in_currency',
        color_continuous_scale=['red', 'yellow', 'green'],
        title='Cryptocurrency Market Hierarchy'
    )
    fig_sunburst.update_layout(height=700)
    st.plotly_chart(fig_sunburst, use_container_width=True)
    
    # Network Analysis
    st.subheader("Network Analysis")
    st.markdown("""
        This network graph shows the relationships between Risk Categories, Market Cap Categories, 
        and the Top 20 cryptocurrencies, helping visualize the market structure and risk distribution.
    """)
    
    # Create network
    G = nx.Graph()
    top_20 = df_coins.head(20)
    
    # Add nodes and edges
    for _, row in top_20.iterrows():
        G.add_edge(row['risk_category'], row['market_cap_category'])
        G.add_edge(row['market_cap_category'], row['name'])
    
    # Convert networkx graph to plotly
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)
        if node in df_coins['risk_category'].unique():
            node_color.append('red')
        elif node in df_coins['market_cap_category'].unique():
            node_color.append('blue')
        else:
            node_color.append('green')
    
    # Create the network visualization
    fig_network = go.Figure()
    
    # Add edges
    fig_network.add_trace(
        go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
    )
    
    # Add nodes
    fig_network.add_trace(
        go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            marker=dict(
                size=20,
                color=node_color,
                line_width=2
            ),
            text=node_text,
            hoverinfo='text',
            textposition="bottom center",
            textfont=dict(size=10)
        )
    )
    
    fig_network.update_layout(
        title='Cryptocurrency Network: Risk -> Market Cap -> Coins',
        showlegend=False,
        hovermode='closest',
        margin=dict(b=0,l=0,r=0,t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=800
    )
    
    st.plotly_chart(fig_network, use_container_width=True)

    # WordCloud
    st.subheader("Cryptocurrency Names WordCloud")
    text = ' '.join(df_coins['name'].tolist())
    
    wordcloud = WordCloud(width=1600, height=800,
                         background_color='white',
                         colormap='viridis',
                         max_words=100).generate(text)
    
    fig_wordcloud, ax = plt.subplots(figsize=(16, 8))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig_wordcloud)
    
    # Interactive Dashboard Summary
    st.subheader("Market Overview Dashboard")
    
    fig_dashboard = make_subplots(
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
    fig_dashboard.add_trace(
        go.Bar(x=top10['name'], y=top10['market_cap'], name='Market Cap',
               marker_color='skyblue'),
        row=1, col=1
    )
    
    # Histogram - 24h Change
    fig_dashboard.add_trace(
        go.Histogram(x=df_coins['price_change_percentage_24h'], name='24h Change',
                     marker_color='lightcoral'),
        row=1, col=2
    )
    
    # Scatter - Volume vs Market Cap
    fig_dashboard.add_trace(
        go.Scatter(x=df_coins['market_cap'], y=df_coins['total_volume'],
                   mode='markers', name='Coins',
                   marker=dict(size=8, 
                             color=df_coins['price_change_percentage_24h'],
                             colorscale='RdBu', 
                             showscale=True),
                   text=df_coins['name']),
        row=2, col=1
    )
    
    # Boxplot - Performance by Category
    for category in df_coins['market_cap_category'].unique():
        cat_data = df_coins[df_coins['market_cap_category'] == category]
        fig_dashboard.add_trace(
            go.Box(y=cat_data['performance_score'], name=category),
            row=2, col=2
        )
    
    fig_dashboard.update_layout(height=900, showlegend=False, 
                              title_text="Interactive Market Dashboard")
    st.plotly_chart(fig_dashboard, use_container_width=True)
    
    # Area Chart for Top 3
    st.subheader("Price Area Chart - Top 3 Cryptocurrencies")
    
    if not df_hist.empty:
        top3_coins = df_coins.head(3)['id'].tolist()
        df_top3_hist = df_hist[df_hist['coin_id'].isin(top3_coins)]
        
        fig_area = go.Figure()
        
        for coin in top3_coins:
            coin_data = df_top3_hist[df_top3_hist['coin_id'] == coin]
            fig_area.add_trace(
                go.Scatter(
                    x=coin_data['date'],
                    y=coin_data['price'],
                    name=coin,
                    fill='tonexty',
                    mode='lines'
                )
            )
        
        fig_area.update_layout(
            title='Price Evolution with Area - Top 3 Cryptocurrencies',
            xaxis_title='Date',
            yaxis_title='Price (USD)',
            height=500
        )
        st.plotly_chart(fig_area, use_container_width=True)

    # Conclusion
    st.markdown("""
        <div class='story-text'>
        <h3>🎯 Key Takeaways</h3>
        <ul>
            <li>The crypto market is highly concentrated, with the top few cryptocurrencies holding a significant portion of the total market cap.</li>
            <li>Trading volumes show varying levels of market activity across different market cap segments.</li>
            <li>Price movements over time reveal the volatile nature of cryptocurrency markets.</li>
            <li>Market activity patterns suggest both mature and emerging market segments.</li>
        </ul>
        This dashboard provides a comprehensive view of the cryptocurrency market, helping you understand
        the current state and trends in this dynamic space.
        </div>
    """, unsafe_allow_html=True)

else:
    st.error("Unable to load data. Please check if the data files exist in the 'data' folder.")