"""
============================================================================
  SMART TOURIST SPOT AVAILABILITY & CROWD PREDICTION SYSTEM
  ─────────────────────────────────────────────────────────────
  A full-stack, production-ready Streamlit dashboard with:
      • Multi-page sidebar navigation
      • SQLite-backed tourist spot & history management
      • Real-time crowd analytics & KPI cards
      • scikit-learn Linear Regression crowd forecasting
      • Plotly interactive charts throughout

  Author   : Senior Full-Stack / ML Engineer
  Tech     : Python 3.10+ | Streamlit | SQLite | scikit-learn | Plotly
  Run      : streamlit run app.py
============================================================================
"""

import sqlite3
import os
import math
import pickle
import warnings
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import plotly.graph_objects as go
from collections import Counter

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tourist_data.db")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crowd_model.pkl")

CLR = {
    "bg": "#0e1117",
    "card": "#1e2130", 
    "border": "#2d3748",
    "text": "#fafafa",
    "muted": "#a0aec0",
    "blue": "#4299e1",
    "teal": "#38b2ac",
    "amber": "#ed8936",
    "red": "#fc8181",
    "green": "#48bb78",
}

CROWD_LOW = 40
CROWD_MEDIUM = 70

PAGES = [
    "📊 Dashboard",
    "➕ Add Tourist Spot",
    "📋 Manage Spots",
    "📈 Historical Data",
    "🤖 Crowd Prediction",
    "ℹ️ System Info"
]

# ═══════════════════════════════════════════════════════════════
# DATABASE LAYER
# ═══════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS spots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            location TEXT,
            current_visitors INTEGER DEFAULT 0,
            max_capacity INTEGER NOT NULL,
            rating REAL DEFAULT 4.0,
            best_time TEXT,
            category TEXT DEFAULT 'General'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            spot_id INTEGER NOT NULL,
            visit_date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            visitors INTEGER NOT NULL,
            FOREIGN KEY(spot_id) REFERENCES spots(id),
            UNIQUE(spot_id, visit_date, hour)
        )
    """)
    conn.commit()
    conn.close()

def add_spot(name, location, current, capacity, rating, best_time, category):
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO spots (name, location, current_visitors, max_capacity, rating, best_time, category) VALUES (?,?,?,?,?,?,?)",
            (name, location, current, capacity, rating, best_time, category)
        )
        conn.commit()
        conn.close()
        return True
    except:
        return False

def get_all_spots():
    conn = get_db()
    df = pd.read_sql_query("SELECT * FROM spots ORDER BY name", conn)
    conn.close()
    return df

def update_spot_visitors(spot_id, visitors):
    conn = get_db()
    conn.execute("UPDATE spots SET current_visitors = ? WHERE id = ?", (visitors, spot_id))
    conn.commit()
    conn.close()

def delete_spot(spot_id):
    conn = get_db()
    conn.execute("DELETE FROM history WHERE spot_id = ?", (spot_id,))
    conn.execute("DELETE FROM spots WHERE id = ?", (spot_id,))
    conn.commit()
    conn.close()

def add_history(spot_id, date, hour, visitors):
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO history (spot_id, visit_date, hour, visitors) VALUES (?,?,?,?)",
            (spot_id, date, hour, visitors)
        )
        conn.commit()
        conn.close()
        return True
    except:
        return False

def get_history(spot_id):
    conn = get_db()
    df = pd.read_sql_query(
        "SELECT * FROM history WHERE spot_id = ? ORDER BY visit_date DESC, hour DESC",
        conn, params=(spot_id,)
    )
    conn.close()
    return df

def seed_data():
    spots_data = [
        ("Eiffel Tower", "Paris, France", 420, 1200, 4.8, "Morning (8-11 AM)", "Landmark"),
        ("Colosseum", "Rome, Italy", 310, 900, 4.7, "Early Morning", "Historical"),
        ("Taj Mahal", "Agra, India", 280, 800, 4.9, "Dawn (6-8 AM)", "Historical"),
        ("Great Wall", "Beijing, China", 510, 1500, 4.6, "Morning", "Historical"),
        ("Machu Picchu", "Peru", 220, 500, 4.8, "Early Morning", "Natural"),
    ]
    
    for s in spots_data:
        add_spot(*s)
    
    np.random.seed(42)
    conn = get_db()
    spot_ids = [r["id"] for r in conn.execute("SELECT id, max_capacity FROM spots").fetchall()]
    caps = {r["id"]: r["max_capacity"] for r in conn.execute("SELECT id, max_capacity FROM spots").fetchall()}
    
    today = datetime.now()
    for sid in spot_ids:
        mx = caps[sid]
        for day in range(90, 0, -1):
            d = (today - timedelta(days=day)).strftime("%Y-%m-%d")
            for hour in range(24):
                base = mx * 0.15 * math.exp(-0.5 * ((hour - 10) / 3.5) ** 2)
                noise = np.random.normal(0, mx * 0.04)
                visitors = max(0, int(base + noise))
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO history (spot_id, visit_date, hour, visitors) VALUES (?,?,?,?)",
                        (sid, d, hour, visitors)
                    )
                except:
                    pass
    conn.commit()
    conn.close()

# ═══════════════════════════════════════════════════════════════
# MACHINE LEARNING
# ═══════════════════════════════════════════════════════════════

def build_features(df):
    df = df.copy()
    df["visit_date"] = pd.to_datetime(df["visit_date"])
    df["dow"] = df["visit_date"].dt.dayofweek
    df["weekend"] = (df["dow"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    X = df[["hour", "dow", "weekend", "hour_sin", "hour_cos"]].values
    y = df["visitors"].values
    return X, y

def train_model(spot_id):
    df = get_history(spot_id)
    if len(df) < 24:
        return None
    
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))
    
    models = load_models()
    models[spot_id] = model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(models, f)
    
    return {"rmse": rmse, "r2": r2, "mae": mae, "train_size": len(X_train), "test_size": len(X_test)}

def load_models():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return {}

def predict(spot_id, hour, dow):
    models = load_models()
    if spot_id not in models:
        return None
    weekend = 1 if dow >= 5 else 0
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    X = np.array([[hour, dow, weekend, hour_sin, hour_cos]])
    return float(models[spot_id].predict(X)[0])

# ═══════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════

def crowd_status(pct):
    if pct < CROWD_LOW:
        return "LOW", CLR["green"]
    elif pct < CROWD_MEDIUM:
        return "MEDIUM", CLR["amber"]
    return "HIGH", CLR["red"]

def page_title(title, subtitle):
    st.markdown(f"""
        <h1 style='color:{CLR['blue']};margin-bottom:0;'>{title}</h1>
        <p style='color:{CLR['muted']};margin-top:5px;'>{subtitle}</p>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════════

def page_dashboard():
    page_title("📊 Dashboard", "Real-time overview of tourist spots")
    
    spots = get_all_spots()
    if spots.empty:
        st.warning("⚠️ No spots yet. Add some or seed sample data.")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Spots", len(spots))
    with col2:
        st.metric("Avg Rating", f"{spots['rating'].mean():.1f} ⭐")
    with col3:
        st.metric("Total Capacity", f"{spots['max_capacity'].sum():,}")
    with col4:
        st.metric("Current Visitors", f"{spots['current_visitors'].sum():,}")
    
    st.markdown("---")
    
    data = []
    for _, r in spots.iterrows():
        pct = (r["current_visitors"] / r["max_capacity"] * 100) if r["max_capacity"] else 0
        status, _ = crowd_status(pct)
        data.append({
            "Name": r["name"],
            "Location": r["location"] or "—",
            "Current": r["current_visitors"],
            "Max": r["max_capacity"],
            "Crowd %": f"{pct:.1f}%",
            "Status": status,
            "Rating": f"{r['rating']} ⭐"
        })
    
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        labels = []
        for _, r in spots.iterrows():
            pct = (r["current_visitors"] / r["max_capacity"] * 100) if r["max_capacity"] else 0
            lbl, _ = crowd_status(pct)
            labels.append(lbl)
        
        counts = Counter(labels)
        fig = go.Figure(data=[go.Pie(
            labels=list(counts.keys()),
            values=list(counts.values()),
            hole=0.4,
            marker=dict(colors=[CLR["green"], CLR["amber"], CLR["red"]])
        )])
        fig.update_layout(
            title="Crowd Distribution",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=CLR["text"]),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col_b:
        top = spots.nlargest(5, "current_visitors")
        fig = go.Figure(data=[go.Bar(
            x=top["name"],
            y=top["current_visitors"],
            marker_color=CLR["blue"]
        )])
        fig.update_layout(
            title="Top 5 Busiest Spots",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=CLR["text"]),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

def page_add():
    page_title("➕ Add Tourist Spot", "Register a new destination")
    
    col1, col2 = st.columns(2)
    
    with col1:
        name = st.text_input("Spot Name *", placeholder="e.g., Eiffel Tower")
        location = st.text_input("Location", placeholder="e.g., Paris, France")
        category = st.selectbox("Category", ["Landmark", "Historical", "Natural", "Cultural", "Beach"])
    
    with col2:
        current = st.number_input("Current Visitors", 0, value=0, step=10)
        capacity = st.number_input("Max Capacity *", 1, value=500, step=50)
        rating = st.number_input("Rating (0-5)", 0.0, 5.0, 4.0, 0.1)
    
    best_time = st.text_input("Best Visiting Time", placeholder="e.g., Morning (8-11 AM)")
    
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("✅ Save Spot", type="primary", use_container_width=True):
            if not name.strip():
                st.error("Name is required")
            elif capacity < 1:
                st.error("Capacity must be ≥ 1")
            else:
                if add_spot(name, location, current, capacity, rating, best_time, category):
                    st.success(f"✅ '{name}' added successfully!")
                    st.rerun()
                else:
                    st.error("Spot already exists")
    
    with col_b:
        if st.button("🔄 Seed Sample Data", use_container_width=True):
            seed_data()
            st.success("✅ Sample data added!")
            st.rerun()

def page_manage():
    page_title("📋 Manage Spots", "Update or delete tourist destinations")
    
    spots = get_all_spots()
    if spots.empty:
        st.warning("No spots available")
        return
    
    st.dataframe(spots[["id", "name", "location", "current_visitors", "max_capacity", "rating"]], 
                 use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚡ Update Visitors")
        spot_names = spots["name"].tolist()
        sel = st.selectbox("Select Spot", spot_names, key="upd_sel")
        row = spots[spots["name"] == sel].iloc[0]
        new_val = st.number_input("New visitor count", 0, int(row["max_capacity"]), 
                                   int(row["current_visitors"]), key="upd_val")
        if st.button("💾 Update", key="upd_btn"):
            update_spot_visitors(int(row["id"]), new_val)
            st.success("Updated!")
            st.rerun()
    
    with col2:
        st.subheader("🗑️ Delete Spot")
        sel_del = st.selectbox("Select Spot", spot_names, key="del_sel")
        if st.button("🚫 Delete (Permanent)", key="del_btn", type="secondary"):
            spot_id = spots[spots["name"] == sel_del].iloc[0]["id"]
            delete_spot(int(spot_id))
            st.success("Deleted!")
            st.rerun()

def page_history():
    page_title("📈 Historical Data", "View and manage visitor records")
    
    spots = get_all_spots()
    if spots.empty:
        st.warning("No spots available")
        return
    
    tabs = st.tabs(["📊 View", "➕ Add Entry", "📉 Visualize"])
    
    with tabs[0]:
        spot_names = spots["name"].tolist()
        spot_ids = dict(zip(spot_names, spots["id"]))
        sel = st.selectbox("Select Spot", spot_names, key="hist_view")
        
        df = get_history(spot_ids[sel])
        if df.empty:
            st.info("No historical data")
        else:
            st.write(f"**{len(df)} records**")
            st.dataframe(df[["visit_date", "hour", "visitors"]], use_container_width=True, hide_index=True)
    
    with tabs[1]:
        spot_names = spots["name"].tolist()
        spot_ids = dict(zip(spot_names, spots["id"]))
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            h_spot = st.selectbox("Spot", spot_names, key="hist_add_spot")
        with col2:
            h_date = st.date_input("Date", key="hist_add_date")
        with col3:
            h_hour = st.number_input("Hour (0-23)", 0, 23, 10, key="hist_add_hour")
        with col4:
            h_vis = st.number_input("Visitors", 0, value=50, key="hist_add_vis")
        
        if st.button("💾 Add Entry"):
            if add_history(spot_ids[h_spot], str(h_date), h_hour, h_vis):
                st.success("Entry added!")
                st.rerun()
            else:
                st.error("Duplicate entry")
    
    with tabs[2]:
        spot_names = spots["name"].tolist()
        spot_ids = dict(zip(spot_names, spots["id"]))
        sel_vis = st.selectbox("Select Spot", spot_names, key="hist_vis")
        
        df = get_history(spot_ids[sel_vis])
        if df.empty:
            st.info("No data to visualize")
        else:
            df["visit_date"] = pd.to_datetime(df["visit_date"])
            last30 = df[df["visit_date"] >= (datetime.now() - timedelta(days=30))]
            daily = last30.groupby("visit_date")["visitors"].sum().reset_index()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=daily["visit_date"],
                y=daily["visitors"],
                mode="lines+markers",
                marker=dict(color=CLR["blue"])
            ))
            fig.update_layout(
                title="Daily Visitors (Last 30 Days)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=CLR["text"]),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

def page_predict():
    page_title("🤖 Crowd Prediction", "ML-powered visitor forecasting")
    
    spots = get_all_spots()
    if spots.empty:
        st.warning("No spots available")
        return
    
    spot_names = spots["name"].tolist()
    spot_ids = dict(zip(spot_names, spots["id"]))
    
    sel = st.selectbox("Select Tourist Spot", spot_names)
    sel_id = spot_ids[sel]
    
    hist = get_history(sel_id)
    if len(hist) < 24:
        st.warning(f"Need ≥24 records to train. Currently: {len(hist)}")
        return
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if st.button("🏋️ Train Model", type="primary"):
            result = train_model(sel_id)
            if result:
                st.session_state["metrics"] = result
                st.success("Model trained!")
            else:
                st.error("Training failed")
    
    with col2:
        models = load_models()
        if sel_id in models:
            st.info("✅ Model exists for this spot")
        else:
            st.info("⚠️ No model yet - click Train")
    
    if "metrics" in st.session_state:
        m = st.session_state["metrics"]
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("R² Score", f"{m['r2']:.3f}")
        with col_b:
            st.metric("RMSE", f"{m['rmse']:.1f}")
        with col_c:
            st.metric("MAE", f"{m['mae']:.1f}")
    
    st.markdown("---")
    
    st.subheader("🎯 Make Prediction")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        pred_hour = st.slider("Hour of Day", 0, 23, 10)
    with col_p2:
        dow_labels = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        pred_dow = st.selectbox("Day of Week", dow_labels)
        pred_dow_i = dow_labels.index(pred_dow)
    
    if st.button("🔮 Predict", type="primary"):
        val = predict(sel_id, pred_hour, pred_dow_i)
        if val is None:
            st.error("No model found - train first")
        else:
            val = max(0, val)
            spot_row = spots[spots["id"] == sel_id].iloc[0]
            pct = (val / spot_row["max_capacity"] * 100) if spot_row["max_capacity"] else 0
            status, clr = crowd_status(pct)
            
            st.markdown(f"""
                <div style='background:{CLR['card']};padding:20px;border-radius:10px;border:2px solid {clr}'>
                    <h2 style='color:{clr};margin:0'>Predicted: {int(val):,} visitors</h2>
                    <p style='color:{CLR['text']};margin:5px 0'>Crowd: {pct:.1f}% ({status})</p>
                    <p style='color:{CLR['muted']};margin:0'>{pred_dow}, {pred_hour:02d}:00</p>
                </div>
            """, unsafe_allow_html=True)
            
            hours = list(range(24))
            preds = [max(0, predict(sel_id, h, pred_dow_i) or 0) for h in hours]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hours,
                y=preds,
                mode="lines+markers",
                line=dict(color=CLR["blue"], width=3),
                marker=dict(size=8)
            ))
            fig.add_hline(y=spot_row["max_capacity"], line_dash="dash", 
                         line_color=CLR["red"], annotation_text="Max Capacity")
            fig.update_layout(
                title=f"24-Hour Forecast - {sel} ({pred_dow})",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=CLR["text"]),
                xaxis_title="Hour",
                yaxis_title="Visitors",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

def page_info():
    page_title("ℹ️ System Info", "Technical details and statistics")
    
    st.markdown(f"""
    ### 📦 Tech Stack
    - **Language**: Python 3.10+
    - **Web Framework**: Streamlit
    - **Database**: SQLite
    - **ML Engine**: scikit-learn (LinearRegression)
    - **Charts**: Plotly
    
    ### 🗄️ Database Stats
    """)
    
    conn = get_db()
    n_spots = pd.read_sql_query("SELECT COUNT(*) as c FROM spots", conn).iloc[0]["c"]
    n_hist = pd.read_sql_query("SELECT COUNT(*) as c FROM history", conn).iloc[0]["c"]
    conn.close()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tourist Spots", n_spots)
    with col2:
        st.metric("History Records", f"{n_hist:,}")
    with col3:
        models = load_models()
        st.metric("Trained Models", len(models))

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="TourGuard - Smart Crowd System",
        page_icon="🗺️",
        layout="wide"
    )
    
    init_db()
    
    st.markdown(f"""
        <style>
        .stApp {{
            background-color: {CLR['bg']};
            color: {CLR['text']};
        }}
        [data-testid="stSidebar"] {{
            background-color: {CLR['card']};
        }}
        </style>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown(f"""
            <div style='text-align:center;padding:20px 0'>
                <h1 style='color:{CLR['blue']};margin:0'>🗺️ TourGuard</h1>
                <p style='color:{CLR['muted']};margin:5px 0'>Crowd Intelligence</p>
            </div>
        """, unsafe_allow_html=True)
        
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    
    if page == PAGES[0]:
        page_dashboard()
    elif page == PAGES[1]:
        page_add()
    elif page == PAGES[2]:
        page_manage()
    elif page == PAGES[3]:
        page_history()
    elif page == PAGES[4]:
        page_predict()
    elif page == PAGES[5]:
        page_info()

if __name__ == "__main__":
    main()
