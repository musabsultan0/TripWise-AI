from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.config import FEATURES, TARGETS
from src.data import load_dataset
from src.model import load_artifacts, train_and_save, predict_costs

st.set_page_config(page_title="TripWise AI | Smart Travel Planner", page_icon="✈️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--ink:#edf3ff;--muted:#9eacc5;--cyan:#48d7e8;--violet:#a78bfa;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:radial-gradient(ellipse at 82% 0%,#25345f 0%,#111b35 34%,#0a1020 76%);color:var(--ink);}
[data-testid="stSidebar"]{background:#0c1427;border-right:1px solid #263655;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:#f4f7ff;}
p,label{color:#d5def0;}
.hero{padding:30px 32px;border:1px solid #34466e;border-radius:24px;background:linear-gradient(115deg,rgba(35,56,99,.96),rgba(17,29,57,.96) 60%,rgba(67,49,102,.9));box-shadow:0 20px 60px rgba(0,0,0,.22);margin-bottom:22px;}
.eyebrow{font-size:11px;letter-spacing:2.6px;color:#5fe3ed;font-weight:700;text-transform:uppercase;}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:40px;font-weight:700;color:white;margin:8px 0;}
.hero-sub{font-size:15px;color:#c4d1e9;max-width:780px;}
.metric{background:linear-gradient(145deg,#1a2948,#121d35);border:1px solid #304467;border-radius:17px;padding:17px;min-height:108px;}
.metric-label{font-size:11px;color:#9fb2d2;letter-spacing:1px;text-transform:uppercase;}
.metric-value{font-family:'Space Grotesk';font-size:26px;color:#fff;font-weight:700;margin-top:7px;}
.metric-note{font-size:11px;color:#61d9e7;margin-top:3px;}
.panel{background:#121e36;border:1px solid #2b3e60;border-radius:17px;padding:18px;}
.kicker{font-size:11px;letter-spacing:2px;color:#5fe3ed;font-weight:700;text-transform:uppercase;}
div[data-testid="stForm"]{background:#121e36;border:1px solid #2b3e60;border-radius:17px;padding:18px;}
.stButton>button,.stDownloadButton>button{background:linear-gradient(90deg,#18b9ce,#7765e8);color:white;border:0;border-radius:11px;font-weight:700;}
.stButton>button:hover,.stDownloadButton>button:hover{color:white;border:1px solid #72e8ef;}
div[data-testid="stMetric"]{background:#15223d;border:1px solid #304467;padding:12px;border-radius:14px;}
div[data-testid="stMetricLabel"]{color:#aabbd5;}
hr{border-color:#2a3c5c;}
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

def metric_card(label, value, note):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def money(v):
    return f"₹{v:,.0f}"

@st.cache_resource(show_spinner=False)
def ensure_model():
    model, pre, meta = load_artifacts()
    if model is None:
        with st.spinner("Training the TripWise demo ANN for first launch..."):
            model, pre, meta = train_and_save(epochs=35)
    return model, pre, meta

model, preprocessor, metadata = ensure_model()
dataset = load_dataset()

with st.sidebar:
    st.markdown("## ✈️ TRIPWISE AI")
    st.caption("INTELLIGENT TRAVEL PLANNER")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Overview", "Plan Your Trip", "Cost Analytics", "Batch Estimator", "Model Lab", "About Project"], label_visibility="collapsed")
    st.markdown("---")
    st.success("ANN prediction engine ready")
    st.caption("Demo model · Synthetic illustrative dataset")
    st.markdown("---")
    st.caption("Plan smarter. Travel wiser.")

if page == "Overview":
    st.markdown("""<div class="hero">
    <div class="eyebrow">AI-POWERED TRAVEL BUDGET INTELLIGENCE</div>
    <div class="hero-title">Your next journey, <span style="color:#63e2eb">planned wiser.</span></div>
    <div class="hero-sub">TripWise AI uses a multi-output Artificial Neural Network to estimate travel expense components and help turn trip ideas into structured budgets.</div>
    </div>""", unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    with a: metric_card("Destinations", "12", "Demo destination catalogue")
    with b: metric_card("Expense outputs", "4", "Transport · Stay · Food · Activities")
    with c: metric_card("ANN model", "128 / 64 / 32", "Dense hidden layers")
    with d: metric_card("Interface", "Streamlit", "Interactive travel planner")
    st.write("")
    l,r=st.columns([1.25,1])
    with l:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.subheader("How TripWise works")
        st.markdown("**01 · Describe your trip** — choose destination, dates/season, travellers, duration and travel preferences.")
        st.markdown("**02 · ANN estimates expenses** — the model predicts transport, accommodation, food and activity costs.")
        st.markdown("**03 · Review your budget** — explore the estimated total and expense distribution.")
        st.markdown('</div>',unsafe_allow_html=True)
    with r:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.subheader("Built for")
        st.markdown("- Travellers planning a budget\n- Students learning Deep Learning\n- Travel-tech analytics demonstrations\n- Portfolio and interview walkthroughs")
        st.info("This version uses a synthetic demonstration dataset. Estimates are not live fares, hotel quotes or guaranteed market prices.")
        st.markdown('</div>',unsafe_allow_html=True)
    st.write("")
    st.subheader("Explore the platform")
    cols=st.columns(3)
    for col,head,desc in zip(cols,["Trip planner","Cost analytics","Model lab"],["Generate a trip estimate","Understand the expense mix","Inspect ANN training and evaluation"]):
        with col:
            st.markdown(f'<div class="panel"><b>{head}</b><p style="color:#9eacc5">{desc}</p></div>',unsafe_allow_html=True)

elif page == "Plan Your Trip":
    st.markdown('<div class="kicker">PERSONALIZED TRIP ESTIMATOR</div>',unsafe_allow_html=True)
    st.title("Plan your next journey")
    st.caption("Enter trip preferences to receive an ANN-based illustrative cost estimate.")
    with st.form("trip_form"):
        c1,c2,c3=st.columns(3)
        with c1:
            origin=st.selectbox("Departure city", sorted(dataset.origin_city.unique()), index=sorted(dataset.origin_city.unique()).index("Hyderabad"))
            destination=st.selectbox("Destination", sorted(dataset.destination.unique()), index=sorted(dataset.destination.unique()).index("Dubai"))
            duration=st.slider("Trip duration (days)",2,14,5)
        with c2:
            travellers=st.number_input("Number of travellers",1,8,2)
            season=st.selectbox("Travel season",["Low","Shoulder","Peak"],index=2)
            transport=st.selectbox("Transport mode",["Flight","Train","Bus","Car"])
        with c3:
            hotel=st.selectbox("Accommodation",["Budget","Standard","Premium","Luxury"],index=1)
            meal=st.selectbox("Meal preference",["Basic","Standard","Premium"],index=1)
            activity=st.selectbox("Activity style",["Relaxed","Balanced","Adventure"],index=1)
        advance=st.slider("Booking lead time (days in advance)",1,180,30)
        submitted=st.form_submit_button("✦ Estimate my trip budget",use_container_width=True)
    if submitted:
        dist_map=dataset.groupby("destination").distance_km.median().to_dict()
        row=pd.DataFrame([{
            "origin_city":origin,"destination":destination,"distance_km":float(dist_map[destination]),
            "duration_days":int(duration),"travellers":int(travellers),"season":season,
            "transport_mode":transport,"hotel_category":hotel,"meal_plan":meal,
            "activity_level":activity,"advance_booking_days":int(advance)
        }])
        result=predict_costs(model,preprocessor,row).iloc[0]
        total=float(result.total_cost_inr)
        st.markdown("---")
        st.markdown('<div class="kicker">YOUR ESTIMATED TRIP BUDGET</div>',unsafe_allow_html=True)
        x1,x2,x3=st.columns(3)
        with x1: metric_card("Estimated total",money(total),"Model-generated estimate")
        with x2: metric_card("Per traveller",money(total/travellers),"Approximate share")
        with x3: metric_card("Trip duration",f"{duration} days",f"{travellers} traveller(s)")
        st.write("")
        names=["Transport","Accommodation","Food","Activities"]
        vals=[float(result[t]) for t in TARGETS]
        chart_df=pd.DataFrame({"Expense":names,"Estimated cost (INR)":vals})
        left,right=st.columns([1.1,1])
        with left:
            fig=px.pie(chart_df,values="Estimated cost (INR)",names="Expense",hole=.62,
                       color_discrete_sequence=["#4dd9e8","#8b7cf6","#f4b860","#5b9cff"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#eaf1ff",legend_title_text="",margin=dict(t=15,b=10,l=10,r=10))
            fig.add_annotation(text=f"<b>{money(total)}</b><br><span style='font-size:11px'>TOTAL</span>",showarrow=False,font=dict(size=18,color="#fff"))
            st.plotly_chart(fig,use_container_width=True)
        with right:
            st.subheader("Expense breakdown")
            for n,v in zip(names,vals):
                st.markdown(f"**{n}**")
                st.progress(min(1.0,v/max(total,1)))
                st.caption(money(v))
            st.download_button("⬇ Download trip estimate",pd.DataFrame([{"origin":origin,"destination":destination,"duration_days":duration,"travellers":travellers,"estimated_total_inr":round(total,2),**{n.lower()+"_inr":round(v,2) for n,v in zip(names,vals)}}]).to_csv(index=False).encode(), "tripwise_estimate.csv","text/csv")
        st.warning("Demo estimate only: the model was trained on synthetic illustrative costs, not current airline, hotel or travel-provider prices.")

elif page == "Cost Analytics":
    st.markdown('<div class="kicker">TRAVEL COST EXPLORER</div>',unsafe_allow_html=True)
    st.title("Cost analytics")
    st.caption("Explore the bundled demonstration dataset. These are synthetic values, not live market prices.")
    dest=st.selectbox("Choose a destination to explore",sorted(dataset.destination.unique()))
    subset=dataset[dataset.destination==dest]
    a,b,c=st.columns(3)
    with a: st.metric("Demo records",f"{len(subset):,}")
    with b: st.metric("Median trip cost",money(subset.total_cost_inr.median()))
    with c: st.metric("Median duration",f"{subset.duration_days.median():.0f} days")
    fig=px.box(subset,x="hotel_category",y="total_cost_inr",color="hotel_category",title="Illustrative trip cost by hotel category")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#eaf1ff",showlegend=False)
    st.plotly_chart(fig,use_container_width=True)
    season_df=subset.groupby("season",as_index=False).total_cost_inr.median()
    fig2=px.bar(season_df,x="season",y="total_cost_inr",title="Median demo trip cost by season",color="season",color_discrete_sequence=["#4dd9e8","#8b7cf6","#f4b860"])
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#eaf1ff",showlegend=False)
    st.plotly_chart(fig2,use_container_width=True)

elif page == "Batch Estimator":
    st.markdown('<div class="kicker">BATCH PREDICTION</div>',unsafe_allow_html=True)
    st.title("Batch trip estimator")
    st.write("Upload a CSV with the required trip input columns. You can download a template below.")
    template=dataset[FEATURES].head(15)
    st.download_button("⬇ Download input CSV template",template.to_csv(index=False).encode(),"tripwise_input_template.csv","text/csv")
    uploaded=st.file_uploader("Upload trip input CSV",type=["csv"])
    if uploaded:
        try:
            batch=pd.read_csv(uploaded)
            missing=[c for c in FEATURES if c not in batch.columns]
            if missing:
                st.error("Missing required columns: "+", ".join(missing))
            elif st.button("Predict batch costs",type="primary"):
                pred=predict_costs(model,preprocessor,batch[FEATURES])
                out=pd.concat([batch.reset_index(drop=True),pred.reset_index(drop=True)],axis=1)
                st.success(f"Generated estimates for {len(out)} trips.")
                st.dataframe(out,use_container_width=True,hide_index=True)
                st.download_button("Download predictions",out.to_csv(index=False).encode(),"tripwise_batch_predictions.csv","text/csv")
        except Exception as e:
            st.error(f"Unable to process file: {e}")

elif page == "Model Lab":
    st.markdown('<div class="kicker">DEEP LEARNING TRANSPARENCY</div>',unsafe_allow_html=True)
    st.title("ANN Model Lab")
    st.caption("Training metadata and evaluation for the currently loaded model.")
    if metadata:
        a,b,c=st.columns(3)
        with a: st.metric("Dataset rows",f"{metadata.get('dataset_rows',0):,}")
        with b: st.metric("Training epochs",metadata.get("epochs_completed","—"))
        with c: st.metric("Data source", "Synthetic demo")
        m=metadata.get("metrics",{})
        st.subheader("Total trip cost regression metrics")
        x,y,z=st.columns(3)
        with x: st.metric("MAE",money(m.get("total_cost_mae_inr",0)))
        with y: st.metric("RMSE",money(m.get("total_cost_rmse_inr",0)))
        with z: st.metric("R²",f"{m.get('total_cost_r2',0):.3f}")
        st.json(m.get("component_mae_inr",{}))
    st.subheader("Network architecture")
    st.code("Input: categorical + numerical travel features\n"
            "Preprocessing: OneHotEncoder + StandardScaler\n"
            "Dense(128, activation='relu')\nBatchNormalization()\nDropout(0.20)\n"
            "Dense(64, activation='relu')\nDropout(0.15)\nDense(32, activation='relu')\n"
            "Dense(4, activation='linear')  # transport, hotel, food, activities",language="text")
    st.info("The evaluation metrics only measure fit to the generated demo dataset. They are not evidence of accuracy against real travel prices.")

else:
    st.markdown('<div class="kicker">PROJECT DOCUMENTATION</div>',unsafe_allow_html=True)
    st.title("About TripWise AI")
    st.subheader("Project objective")
    st.write("TripWise AI is a Deep Learning portfolio prototype that estimates travel expense components from trip preferences and provides an interactive budget-planning experience.")
    st.subheader("Input features")
    st.dataframe(pd.DataFrame({"Feature":FEATURES}),use_container_width=True,hide_index=True)
    st.subheader("Output targets")
    st.markdown("- Transport cost\n- Accommodation cost\n- Food cost\n- Activities cost\n- Total cost (sum of the four model outputs)")
    st.subheader("Run locally")
    st.code("python -m venv .venv\n.venv\\Scripts\\activate\npip install -r requirements.txt\npython -m src.train\nstreamlit run app.py",language="bash")
    st.subheader("Limitations")
    st.markdown("""
    - Bundled training data is synthetic and created using transparent illustrative cost formulas.
    - Model predictions are educational estimates, not live fares or hotel quotes.
    - The demo destination distance table is approximate and does not represent a route engine.
    - For real market forecasting, collect licensed and dated trip-price observations, include travel dates and provider/source information, and validate on a time-based holdout set.
    - This application does not book travel or guarantee prices.
    """)
