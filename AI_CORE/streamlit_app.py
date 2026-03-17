"""
Streamlit Frontend for the Adaptive Portfolio Management Agent.
Run: streamlit run streamlit_app.py  (from AI_CORE directory)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import pandas as pd

from data.raw.asset_universe import ASSETS
from services.data_services import fetch_multi_asset_data, load_multi_asset_data
from services.feature_engineering import add_features
from services.regime_detection import detect_market_regime
from services.risk_manager import RiskManager
from services.rebalancer import should_rebalance, get_regime_target_weights
from services.portfolio_backtest import backtest_portfolio
from services.investor_profile import InvestorProfile
from models.portfolio_optimizer import optimize_portfolio, min_variance_portfolio
from models.regime_model import MarketRegimeDetector
from models.dqn_agent import DQNAgent
from env.portfolio_env import PortfolioEnvironment


# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Management Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Adaptive Portfolio Management Agent")
st.caption("AI-powered portfolio optimization with regime detection & reinforcement learning")

# ── Sidebar ───────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Investor Profile", "Market Data", "Portfolio Optimizer", "Regime Detection", "RL Agent", "Risk Monitor"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Assets Universe**")
st.sidebar.code(", ".join(ASSETS))


# ── Helper: Load Data ────────────────────────────────────────────
@st.cache_data(ttl=300)
def get_price_data(fetch_new=False):
    if fetch_new:
        return fetch_multi_asset_data(ASSETS)
    try:
        return load_multi_asset_data()
    except FileNotFoundError:
        return fetch_multi_asset_data(ASSETS)


# ═══════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ═══════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.header("🏠 Dashboard")

    try:
        price_df = get_price_data()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.info("Go to **Market Data** page and fetch data first.")
        st.stop()

    col1, col2, col3 = st.columns(3)
    col1.metric("Assets Tracked", len(price_df.columns))
    col2.metric("Data Points", len(price_df))
    col3.metric("Date Range", f"{str(price_df.index[0])[:10]} → {str(price_df.index[-1])[:10]}")

    # Price chart
    st.subheader("📈 Asset Prices (Normalized)")
    normalized = price_df / price_df.iloc[0] * 100
    st.line_chart(normalized)

    # Quick optimization
    st.subheader("⚡ Quick Portfolio Summary")
    returns = price_df.pct_change().dropna()
    weights, exp_ret, exp_vol = optimize_portfolio(returns)

    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{exp_ret:.2%}")
    col2.metric("Expected Annual Volatility", f"{exp_vol:.2%}")
    col3.metric("Sharpe Ratio", f"{(exp_ret - 0.02) / (exp_vol + 1e-9):.2f}")

    # Weights bar chart
    weight_df = pd.DataFrame({"Asset": price_df.columns, "Weight": weights})
    st.bar_chart(weight_df.set_index("Asset"))


# ═══════════════════════════════════════════════════════════════════
# PAGE: Investor Profile
# ═══════════════════════════════════════════════════════════════════
elif page == "Investor Profile":
    st.header("👤 Investor Profiling")

    col1, col2 = st.columns(2)

    with col1:
        risk_tolerance = st.select_slider(
            "Risk Tolerance", options=["low", "medium", "high"], value="medium"
        )
        investment_horizon = st.slider("Investment Horizon (years)", 1, 30, 5)

    with col2:
        income_level = st.select_slider(
            "Income Level", options=["low", "medium", "high"], value="medium"
        )
        liquidity_need = st.select_slider(
            "Liquidity Need", options=["low", "medium", "high"], value="low"
        )

    if st.button("Analyze Profile", type="primary"):
        profile = InvestorProfile(
            risk_tolerance=risk_tolerance,
            investment_horizon=investment_horizon,
            income_level=income_level,
            liquidity_need=liquidity_need,
        )

        score = profile.calculate_risk_score()
        investor_type = profile.get_investor_type()

        st.markdown("---")

        col1, col2 = st.columns(2)
        col1.metric("Risk Score", f"{score} / 16")
        col2.metric("Investor Type", investor_type)

        # Visual indicator
        if investor_type == "Conservative":
            st.success("🛡️ **Conservative** — Focus on capital preservation. Prefer bonds, gold, and stable ETFs.")
        elif investor_type == "Moderate":
            st.info("⚖️ **Moderate** — Balanced mix of growth and safety. Diversified across stocks and bonds.")
        else:
            st.warning("🚀 **Aggressive** — High growth focus. Overweight equities, accept higher volatility.")


# ═══════════════════════════════════════════════════════════════════
# PAGE: Market Data
# ═══════════════════════════════════════════════════════════════════
elif page == "Market Data":
    st.header("📥 Market Data")

    col1, col2 = st.columns([2, 1])

    with col2:
        if st.button("🔄 Fetch Fresh Data", type="primary"):
            with st.spinner("Downloading from Yahoo Finance..."):
                price_df = fetch_multi_asset_data(ASSETS)
                st.cache_data.clear()
            st.success(f"Fetched {price_df.shape[0]} rows for {price_df.shape[1]} assets!")

    try:
        price_df = get_price_data()
    except Exception:
        st.warning("No data available. Click **Fetch Fresh Data** above.")
        st.stop()

    with col1:
        st.metric("Total Data Points", f"{price_df.shape[0]} days × {price_df.shape[1]} assets")

    # Show data
    tab1, tab2, tab3 = st.tabs(["📊 Price Chart", "📋 Raw Data", "📉 Returns"])

    with tab1:
        st.line_chart(price_df)

    with tab2:
        st.dataframe(price_df.tail(50), use_container_width=True)

    with tab3:
        returns = price_df.pct_change().dropna()
        st.line_chart(returns.tail(100))

        st.subheader("Return Statistics")
        st.dataframe(returns.describe().round(4), use_container_width=True)

    # Feature engineering preview
    st.subheader("🔧 Feature Engineering Preview (AAPL)")
    aapl_df = pd.DataFrame({"Close": price_df["AAPL"]})
    aapl_features = add_features(aapl_df)
    st.dataframe(aapl_features.tail(20), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: Portfolio Optimizer
# ═══════════════════════════════════════════════════════════════════
elif page == "Portfolio Optimizer":
    st.header("🎯 Portfolio Optimization (Markowitz)")

    try:
        price_df = get_price_data()
    except Exception:
        st.error("No data. Go to Market Data and fetch first.")
        st.stop()

    returns = price_df.pct_change().dropna()

    # Optimization
    opt_weights, exp_ret, exp_vol = optimize_portfolio(returns)
    min_var_weights = min_variance_portfolio(returns)

    tab1, tab2 = st.tabs(["Max Sharpe Portfolio", "Min Variance Portfolio"])

    with tab1:
        col1, col2, col3 = st.columns(3)
        col1.metric("Annual Return", f"{exp_ret:.2%}")
        col2.metric("Annual Volatility", f"{exp_vol:.2%}")
        col3.metric("Sharpe Ratio", f"{(exp_ret - 0.02) / (exp_vol + 1e-9):.2f}")

        st.subheader("Optimal Weights")
        weight_df = pd.DataFrame({
            "Asset": price_df.columns,
            "Weight": [f"{w:.2%}" for w in opt_weights],
            "Weight_val": opt_weights,
        })
        st.bar_chart(weight_df.set_index("Asset")["Weight_val"])
        st.dataframe(weight_df[["Asset", "Weight"]], use_container_width=True, hide_index=True)

    with tab2:
        min_ret = np.dot(min_var_weights, returns.mean() * 252)
        min_vol = np.sqrt(np.dot(min_var_weights.T, np.dot(returns.cov() * 252, min_var_weights)))

        col1, col2 = st.columns(2)
        col1.metric("Annual Return", f"{min_ret:.2%}")
        col2.metric("Annual Volatility", f"{min_vol:.2%}")

        mv_df = pd.DataFrame({
            "Asset": price_df.columns,
            "Weight": [f"{w:.2%}" for w in min_var_weights],
            "Weight_val": min_var_weights,
        })
        st.bar_chart(mv_df.set_index("Asset")["Weight_val"])
        st.dataframe(mv_df[["Asset", "Weight"]], use_container_width=True, hide_index=True)

    # Backtest
    st.markdown("---")
    st.subheader("📈 Backtest: Optimized Portfolio")

    portfolio_values, results = backtest_portfolio(price_df, opt_weights)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Value", f"${results['Final Portfolio Value']:,.0f}")
    col2.metric("Total Return", f"{results['Total Return (%)']:.2f}%")
    col3.metric("Sharpe Ratio", f"{results['Sharpe Ratio']:.2f}")
    col4.metric("Max Drawdown", f"{results['Max Drawdown (%)']:.2f}%")

    st.line_chart(portfolio_values)


# ═══════════════════════════════════════════════════════════════════
# PAGE: Regime Detection
# ═══════════════════════════════════════════════════════════════════
elif page == "Regime Detection":
    st.header("🔍 Market Regime Detection (HMM)")

    try:
        price_df = get_price_data()
    except Exception:
        st.error("No data. Go to Market Data and fetch first.")
        st.stop()

    n_states = st.slider("Number of Regime States", 2, 5, 3)

    if st.button("Detect Regimes", type="primary"):
        with st.spinner("Training HMM..."):
            regime_df = pd.DataFrame({"Close": price_df.iloc[:, 0]})
            regime_df = detect_market_regime(regime_df, n_states=n_states)

        regimes = regime_df["regime"].values
        current = int(regimes[-1])

        regime_labels = {0: "Bull 🟢", 1: "Bear 🔴", 2: "Sideways 🟡"}

        col1, col2 = st.columns(2)
        col1.metric("Current Regime", regime_labels.get(current, f"State {current}"))

        unique, counts = np.unique(regimes, return_counts=True)
        dist_df = pd.DataFrame({
            "Regime": [regime_labels.get(int(r), f"State {r}") for r in unique],
            "Days": counts,
            "Percentage": [f"{c / len(regimes) * 100:.1f}%" for c in counts],
        })
        col2.dataframe(dist_df, use_container_width=True, hide_index=True)

        # Regime timeline
        st.subheader("Regime Timeline")
        chart_df = pd.DataFrame({
            "Price": regime_df["Close"].values,
            "Regime": regimes,
        }, index=regime_df.index)

        st.line_chart(chart_df["Price"])

        # Color-coded scatter
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 4))
        scatter = ax.scatter(
            range(len(regimes)), regime_df["Close"].values,
            c=regimes, cmap="RdYlGn", s=3, alpha=0.7
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.set_title("Market Regimes (Color-Coded)")
        plt.colorbar(scatter, label="Regime", ax=ax)
        st.pyplot(fig)


# ═══════════════════════════════════════════════════════════════════
# PAGE: RL Agent
# ═══════════════════════════════════════════════════════════════════
elif page == "RL Agent":
    st.header("🤖 Reinforcement Learning Agent (DQN)")

    try:
        price_df = get_price_data()
    except Exception:
        st.error("No data. Go to Market Data and fetch first.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        episodes = st.slider("Training Episodes", 5, 100, 20)
    with col2:
        action_labels = {0: "Hold", 1: "Equal Weight", 2: "Overweight Stocks", 3: "Overweight Defensive"}

    tab1, tab2 = st.tabs(["🏋️ Train Agent", "▶️ Run Agent"])

    with tab1:
        if st.button("Start Training", type="primary"):
            env = PortfolioEnvironment(price_df)
            state_size = len(env.reset())
            action_size = 4
            agent = DQNAgent(state_size, action_size)

            progress_bar = st.progress(0)
            status = st.empty()
            episode_results = []

            for e in range(episodes):
                state = env.reset()
                done = False
                total_reward = 0

                while not done:
                    action = agent.act(state)
                    next_state, reward, done, info = env.step(action)
                    agent.remember(state, action, reward, next_state, done)
                    state = next_state
                    total_reward += reward
                    agent.replay()

                if (e + 1) % 5 == 0:
                    agent.update_target()

                episode_results.append({
                    "Episode": e + 1,
                    "Portfolio Value": env.portfolio_value,
                    "Total Reward": total_reward,
                    "Epsilon": agent.epsilon,
                })

                progress_bar.progress((e + 1) / episodes)
                status.text(f"Episode {e+1}/{episodes} | Value: ${env.portfolio_value:,.0f} | ε: {agent.epsilon:.3f}")

            agent.save()
            st.success("Training complete! Agent saved.")

            results_df = pd.DataFrame(episode_results)
            st.line_chart(results_df.set_index("Episode")["Portfolio Value"])

    with tab2:
        if st.button("Run Trained Agent"):
            env = PortfolioEnvironment(price_df)
            state = env.reset()
            state_size = len(state)

            try:
                agent = DQNAgent.load()
                agent.epsilon = 0.0
                st.success("Loaded trained agent.")
            except Exception:
                st.warning("No trained agent found. Using random agent.")
                agent = DQNAgent(state_size, 4)
                agent.epsilon = 1.0

            done = False
            portfolio_values = []
            actions_log = []

            while not done:
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                portfolio_values.append(info["portfolio_value"])
                actions_log.append(action_labels[action])
                state = next_state

            col1, col2 = st.columns(2)
            col1.metric("Final Portfolio Value", f"${portfolio_values[-1]:,.0f}")
            col2.metric("Total Return", f"{(portfolio_values[-1] / 10000 - 1) * 100:.2f}%")

            st.subheader("Portfolio Value Over Time")
            st.line_chart(portfolio_values)

            # Action distribution
            st.subheader("Action Distribution")
            action_counts = pd.Series(actions_log).value_counts()
            st.bar_chart(action_counts)


# ═══════════════════════════════════════════════════════════════════
# PAGE: Risk Monitor
# ═══════════════════════════════════════════════════════════════════
elif page == "Risk Monitor":
    st.header("🛡️ Risk Management")

    try:
        price_df = get_price_data()
    except Exception:
        st.error("No data. Go to Market Data and fetch first.")
        st.stop()

    returns = price_df.pct_change().dropna()
    weights, _, _ = optimize_portfolio(returns)

    portfolio_values, bt_results = backtest_portfolio(price_df, weights)
    port_returns = portfolio_values.pct_change().dropna().values

    risk_mgr = RiskManager()
    metrics = risk_mgr.check_risk(portfolio_values.values, port_returns)

    # Metrics display
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.3f}")
    col2.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
    col3.metric("VaR (95%)", f"{metrics['var_95']:.4f}")
    col4.metric("Volatility", f"{metrics['volatility']:.2%}")

    # Risk status
    if metrics["risk_ok"]:
        st.success("✅ All risk limits within acceptable bounds.")
    else:
        st.error(f"⚠️ Risk breaches detected: **{', '.join(metrics['breaches'])}**")

    st.markdown("---")

    # Drawdown chart
    st.subheader("📉 Drawdown Analysis")
    cummax = portfolio_values.cummax()
    drawdown = (portfolio_values - cummax) / cummax * 100

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    ax.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Portfolio Drawdown")
    st.pyplot(fig)

    # Correlation matrix
    st.subheader("🔗 Asset Correlation Matrix")
    corr = returns.corr()
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    im = ax2.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(corr.columns)))
    ax2.set_yticks(range(len(corr.columns)))
    ax2.set_xticklabels(corr.columns, rotation=45)
    ax2.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax2.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax2)
    ax2.set_title("Correlation Matrix")
    st.pyplot(fig2)

    # Rebalancing check
    st.markdown("---")
    st.subheader("🔄 Rebalancing Status")

    regime_df = pd.DataFrame({"Close": price_df.iloc[:, 0]})
    regime_df = detect_market_regime(regime_df)
    current_regime = int(regime_df["regime"].values[-1])

    regime_labels = {0: "Bull 🟢", 1: "Bear 🔴", 2: "Sideways 🟡"}
    target = get_regime_target_weights(current_regime, len(price_df.columns))
    needs = should_rebalance(weights, target)

    col1, col2 = st.columns(2)
    col1.metric("Current Regime", regime_labels.get(current_regime, f"State {current_regime}"))
    col2.metric("Rebalance Needed", "Yes ⚠️" if needs else "No ✅")

    if needs:
        compare_df = pd.DataFrame({
            "Asset": price_df.columns,
            "Current": [f"{w:.2%}" for w in weights],
            "Target": [f"{t:.2%}" for t in target],
            "Drift": [f"{abs(w-t):.2%}" for w, t in zip(weights, target)],
        })
        st.dataframe(compare_df, use_container_width=True, hide_index=True)
