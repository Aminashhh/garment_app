import math
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="StitchML | Team Productivity Predictor", page_icon="🧵", layout="wide")

# Real rows of X_test (355 and 984). "actual" is the real productivity, shown after Predict.
EXAMPLES = {
    "Example 1: a strong day (real test row)": dict(
        department="sewing", quarter="Quarter3", day="Wednesday", team=6, month=1,
        targeted=0.8, smv=11.61, wip=916.0, over_time=5760, incentive=75,
        idle_time=0.0, idle_men=0, style_change=0, workers=89.0, actual=0.85,
    ),
    "Example 2: a weak day (real test row)": dict(
        department="finishing", quarter="Quarter4", day="Saturday", team=6, month=2,
        targeted=0.75, smv=2.9, wip=0.0, over_time=3360, incentive=0,
        idle_time=0.0, idle_men=0, style_change=0, workers=8.0, actual=0.272,
    ),
}
OWN = "My own values"
DEFAULTS = dict(
    department="sewing", quarter="Quarter1", day="Thursday", team=8, month=1,
    targeted=0.75, smv=15.0, wip=1000.0, over_time=4000, incentive=0,
    idle_time=0.0, idle_men=0, style_change=0, workers=35.0,
)
FIELDS = list(DEFAULTS.keys())
CAST = dict(team=int, month=int, over_time=int, incentive=int, idle_men=int, style_change=int,
            targeted=float, smv=float, wip=float, idle_time=float, workers=float)

TYPICAL_ERROR = 0.09  # about 9 points, from the Week 3 results
GAUGE_MAX = 1.2

# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Caveat:wght@600;700&display=swap');
:root{--denim:#16284a;--denim2:#22407a;--coral:#ff6b4a;--amber:#ffb23f;--teal:#1fb5a3;--cream:#fbf6ee;--ink:#1c2540;--muted:#6b7390;}
html,body,[class*="css"],.stApp{font-family:'Poppins',system-ui,sans-serif;}
.stApp{background-color:var(--cream);background-image:radial-gradient(#e9dfcf 1.2px,transparent 1.2px);background-size:22px 22px;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,.stDeployButton,[data-testid="stToolbar"]{visibility:hidden;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1180px;}

/* hero */
.hero{position:relative;overflow:hidden;border-radius:28px;padding:38px 44px 34px 44px;color:#fff;
 background:repeating-linear-gradient(135deg,rgba(255,255,255,.035) 0 2px,transparent 2px 7px),linear-gradient(120deg,var(--denim) 0%,var(--denim2) 100%);
 box-shadow:0 22px 50px -18px rgba(22,40,74,.65);}
.hero:before{content:"";position:absolute;inset:12px;border:2px dashed rgba(255,255,255,.35);border-radius:20px;pointer-events:none;}
.hero .tag{display:inline-block;background:var(--coral);color:#fff;font-weight:700;font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;padding:6px 14px;border-radius:999px;margin-bottom:14px;}
.hero h1{font-size:2.7rem;line-height:1.1;font-weight:800;margin:0 0 10px 0;color:#fff;padding:0;}
.hero h1 span{color:var(--amber);}
.hero p{font-size:1.06rem;opacity:.92;max-width:720px;margin:0 0 18px 0;line-height:1.55;}
.chips{display:flex;flex-wrap:wrap;gap:10px;}
.chip{background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.28);padding:7px 15px;border-radius:999px;font-size:.88rem;font-weight:500;backdrop-filter:blur(4px);}
.chip b{color:var(--amber);}
.needle{position:absolute;right:46px;top:26px;font-size:5.2rem;animation:float 4s ease-in-out infinite;filter:drop-shadow(0 8px 10px rgba(0,0,0,.35));}
.thread{position:absolute;right:0;bottom:30px;width:520px;height:90px;opacity:.9}
.thread path{stroke:var(--coral);stroke-width:3;fill:none;stroke-dasharray:9 9;stroke-linecap:round;animation:run 2.4s linear infinite;}
@keyframes run{to{stroke-dashoffset:-72;}}
@keyframes float{0%,100%{transform:translateY(0) rotate(-12deg);}50%{transform:translateY(-12px) rotate(-4deg);}}

/* steps */
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0 10px 0;}
.step{background:#fff;border-radius:18px;padding:14px 18px;display:flex;align-items:center;gap:14px;box-shadow:0 8px 22px -14px rgba(28,37,64,.45);border:1px solid #eee3d2;}
.step .n{flex:none;width:38px;height:38px;border-radius:50%;background:var(--denim);color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;font-size:1.05rem;}
.step:nth-child(2) .n{background:var(--teal);} .step:nth-child(3) .n{background:var(--coral);}
.step b{display:block;color:var(--ink);font-size:.98rem;} .step span{color:var(--muted);font-size:.82rem;}

/* section titles */
.sect{display:flex;align-items:center;gap:12px;margin:4px 0 8px 0;}
.sect .ico{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--amber),var(--coral));display:flex;align-items:center;justify-content:center;font-size:1.3rem;box-shadow:0 8px 16px -8px var(--coral);}
.sect h3{margin:0;padding:0;font-size:1.25rem;font-weight:700;color:var(--ink);}
.sect small{display:block;color:var(--muted);font-weight:400;font-size:.82rem;margin-top:-2px;}

/* input cards: stitched border */
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fffdf9;border:2px dashed #c9b99f !important;border-radius:22px !important;box-shadow:0 14px 30px -22px rgba(28,37,64,.5);}
label,.stSelectbox label,.stNumberInput label,.stSlider label{font-weight:600 !important;color:var(--ink) !important;}
div[data-baseweb="select"]>div,div[data-baseweb="input"]{border-radius:12px !important;}

/* picker */
div[role="radiogroup"]{gap:10px;}

/* predict button */
.stButton>button{width:100%;border:none;border-radius:16px;padding:18px 0;font-size:1.25rem;font-weight:700;letter-spacing:.02em;color:#fff;
 background:linear-gradient(100deg,var(--coral),#ff8f3f);box-shadow:0 16px 30px -12px rgba(255,107,74,.85);transition:all .18s ease;}
.stButton>button:hover{transform:translateY(-3px) scale(1.01);box-shadow:0 22px 34px -12px rgba(255,107,74,.95);color:#fff;border:none;}
.stButton>button:active{transform:translateY(0);}
.stButton>button p{font-size:1.25rem;font-weight:700;}

/* result tag */
.tagcard{position:relative;margin-top:26px;background:#fff;border-radius:26px;padding:34px 34px 26px 34px;border:2px dashed #c9b99f;
 box-shadow:0 26px 50px -26px rgba(28,37,64,.6);animation:pop .55s cubic-bezier(.2,.9,.3,1.2);}
.tagcard:before{content:"";position:absolute;left:34px;top:-16px;width:26px;height:26px;border-radius:50%;background:var(--cream);border:4px solid #c9b99f;}
@keyframes pop{from{opacity:0;transform:translateY(18px) scale(.97);}to{opacity:1;transform:none;}}
.line{font-size:1.5rem;font-weight:700;color:var(--ink);margin:0 0 4px 0;}
.line b{color:var(--coral);}
.badge{display:inline-block;padding:8px 18px;border-radius:999px;font-weight:700;font-size:.95rem;margin:6px 0 4px 0;}
.good{background:#dff7ee;color:#0b8b66;} .mid{background:#dcf2f8;color:#0f7390;} .bad{background:#ffe3dd;color:#c23a1d;}
.gwrap{display:flex;justify-content:center;margin-top:6px;}
.gnum{font-size:3.1rem;font-weight:800;fill:var(--ink);}
.gsub{font-size:.8rem;fill:var(--muted);font-weight:500;}
.needle-g{transform-origin:170px 170px;animation:sweep 1.4s cubic-bezier(.2,.9,.25,1) both;}
@keyframes sweep{from{transform:rotate(0deg);}to{transform:rotate(var(--a));}}
.arc{stroke-dasharray:var(--len);stroke-dashoffset:var(--len);animation:draw 1.4s cubic-bezier(.2,.9,.25,1) forwards;}
@keyframes draw{to{stroke-dashoffset:0;}}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:10px;}
.tile{background:var(--cream);border-radius:16px;padding:14px 16px;text-align:center;border:1px solid #eee3d2;}
.tile small{display:block;color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;}
.tile b{font-size:1.4rem;color:var(--ink);}
.advice{margin-top:14px;padding:14px 18px;border-radius:14px;background:#f2f5fc;color:var(--ink);font-size:.97rem;border-left:5px solid var(--denim2);}
.real{margin-top:10px;padding:12px 18px;border-radius:14px;background:#fff6e5;color:#7a4b00;font-size:.95rem;border-left:5px solid var(--amber);}
.handwrite{font-family:'Caveat',cursive;font-size:1.5rem;color:var(--coral);margin-left:4px;}
.foot{text-align:center;color:var(--muted);margin-top:34px;font-size:.9rem;}
.foot b{color:var(--ink);}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,var(--denim),#0f1c38);}
section[data-testid="stSidebar"] *{color:#eef2ff;}
.mcard{background:rgba(255,255,255,.08);border:1px dashed rgba(255,255,255,.35);border-radius:16px;padding:14px 16px;margin:10px 0;}
.mcard b{color:var(--amber);font-size:1.5rem;display:block;} .mcard span{font-size:.82rem;opacity:.85;}
@media (max-width:760px){.hero{padding:28px 22px;}.hero h1{font-size:2rem;}.needle,.thread{display:none;}.steps,.tiles{grid-template-columns:1fr;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Model (loaded once, never retrained)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_files():
    model = joblib.load("model.joblib")
    columns = joblib.load("columns.joblib")
    return model, list(columns)


model, COLUMNS = load_files()


def build_row(v):
    """One row with exactly the columns the model was trained on."""
    row = {c: 0 for c in COLUMNS}
    finishing = v["department"] == "finishing"
    numeric = {
        "targeted_productivity": v["targeted"], "smv": v["smv"],
        "wip": 0.0 if finishing else v["wip"], "over_time": v["over_time"],
        "incentive": v["incentive"], "idle_time": v["idle_time"], "idle_men": v["idle_men"],
        "no_of_style_change": v["style_change"], "no_of_workers": v["workers"],
        "month": v["month"], "has_incentive": int(v["incentive"] > 0),
        "department_finishing": int(finishing),
    }
    for k, val in numeric.items():
        if k in row:
            row[k] = val
    for name in (f"team_{v['team']}", f"quarter_{v['quarter']}", f"day_{v['day']}"):
        if name in row:  # the first category of each feature was dropped in training
            row[name] = 1
    return pd.DataFrame([row]).reindex(columns=COLUMNS, fill_value=0)


# ----------------------------------------------------------------------------
# Result card
# ----------------------------------------------------------------------------
def gauge_svg(pred, target):
    cx, cy, r = 170, 170, 125
    f = max(0.0, min(pred / GAUGE_MAX, 1.0))
    ang = f * 180
    ex, ey = cx - r * math.cos(math.pi * f), cy - r * math.sin(math.pi * f)
    arc_len = math.pi * r * f + 1
    ft = max(0.0, min(target / GAUGE_MAX, 1.0))
    tx1, ty1 = cx - (r - 22) * math.cos(math.pi * ft), cy - (r - 22) * math.sin(math.pi * ft)
    tx2, ty2 = cx - (r + 20) * math.cos(math.pi * ft), cy - (r + 20) * math.sin(math.pi * ft)
    lx, ly = cx - (r + 34) * math.cos(math.pi * ft), cy - (r + 34) * math.sin(math.pi * ft)
    color = "#1fb5a3" if pred >= target - 0.05 else "#ff6b4a"
    ticks = ""
    for i in range(0, 13):
        fi = i / 12
        a1 = cx - (r + 8) * math.cos(math.pi * fi), cy - (r + 8) * math.sin(math.pi * fi)
        a2 = cx - (r + 14) * math.cos(math.pi * fi), cy - (r + 14) * math.sin(math.pi * fi)
        ticks += f'<line x1="{a1[0]:.1f}" y1="{a1[1]:.1f}" x2="{a2[0]:.1f}" y2="{a2[1]:.1f}" stroke="#c9b99f" stroke-width="2"/>'
    return (
        f'<svg viewBox="0 0 340 262" width="100%" style="max-width:430px">'
        f'<path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}" fill="none" stroke="#efe6d6" stroke-width="26" stroke-linecap="round"/>'
        f'{ticks}'
        f'<path class="arc" style="--len:{arc_len:.1f}" d="M {cx-r} {cy} A {r} {r} 0 0 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{color}" stroke-width="26" stroke-linecap="round"/>'
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#16284a" stroke-width="4" stroke-dasharray="5 3"/>'
        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" class="gsub" style="font-weight:700;fill:#16284a">plan {target*100:.0f}%</text>'
        f'<g class="needle-g" style="--a:{ang:.1f}deg"><line x1="{cx-14}" y1="{cy}" x2="{cx-r+34}" y2="{cy}" stroke="#16284a" stroke-width="5" stroke-linecap="round"/></g>'
        f'<circle cx="{cx}" cy="{cy}" r="13" fill="#16284a"/><circle cx="{cx}" cy="{cy}" r="5" fill="#ff6b4a"/>'
        f'<text x="{cx}" y="{cy+68}" text-anchor="middle" class="gnum">{pred*100:.0f}%</text>'
        f'<text x="{cx}" y="{cy+88}" text-anchor="middle" class="gsub">of the daily target</text>'
        f'</svg>'
    )


def result_card(pred, v, actual):
    target = v["targeted"]
    diff = pred - target
    if pred >= target + 0.05:
        cls, badge = "good", "🏆 Expected to beat the plan"
        advice = "This team should finish ahead of plan. Keep the same conditions: stable styles, little idle time and a steady incentive."
    elif pred >= target - 0.05:
        cls, badge = "mid", "🎯 Expected to hit the plan"
        advice = "This team is predicted to be close to its plan. Small gains are possible by cutting idle time or style changes."
    else:
        cls, badge = "bad", "⚠️ At risk of missing the plan"
        advice = "The model expects this team to fall short. Check idle time, idle workers and style changes, and consider adding support."
    low, high = max(0, pred - TYPICAL_ERROR), pred + TYPICAL_ERROR
    html = (
        f'<div class="tagcard">'
        f'<div class="line">Predicted productivity: <b>{pred:.2f}</b> (≈{pred*100:.0f}% of target)</div>'
        f'<span class="badge {cls}">{badge}</span>'
        f'<div class="gwrap">{gauge_svg(pred, target)}</div>'
        f'<div class="tiles">'
        f'<div class="tile"><small>Team plan</small><b>{target*100:.0f}%</b></div>'
        f'<div class="tile"><small>Difference</small><b>{diff*100:+.0f} pts</b></div>'
        f'<div class="tile"><small>Likely range</small><b>{low*100:.0f}–{high*100:.0f}%</b></div>'
        f'</div>'
        f'<div class="advice">💡 {advice}</div>'
    )
    if actual is not None:
        err = abs(pred - actual) * 100
        html += (f'<div class="real">📊 In the real data this team delivered <b>{actual*100:.0f}%</b>. '
                 f'The model was off by <b>{err:.0f} points</b>.</div>')
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Session state and example picker
# ----------------------------------------------------------------------------
for k, val in DEFAULTS.items():
    st.session_state.setdefault(k, CAST.get(k, lambda x: x)(val))


def apply_example():
    choice = st.session_state["picker"]
    src = EXAMPLES.get(choice, DEFAULTS)
    for k in FIELDS:
        st.session_state[k] = CAST.get(k, lambda x: x)(src[k])


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧵 About the model")
    st.markdown(
        '<div class="mcard"><b>KNN</b><span>k = 9, distance weighting, scaler inside the pipeline</span></div>'
        '<div class="mcard"><b>RMSE 0.127</b><span>better than baseline 0.141 and "always guess the mean" 0.163</span></div>'
        '<div class="mcard"><b>R² 0.39</b><span>explains about 39% of the variation</span></div>'
        '<div class="mcard"><b>1,197 team-days</b><span>garment factory in Bangladesh, Jan–Mar 2015</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("**Known limit:** the model tends to over-predict on very bad days.")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    '<div class="needle">🪡</div>'
    '<svg class="thread" viewBox="0 0 520 90" preserveAspectRatio="none"><path d="M0 60 C 80 10, 140 100, 220 50 S 380 10, 520 55"/></svg>'
    '<span class="tag">Team StitchML · Project 70</span>'
    '<h1>Will the sewing team <span>hit its plan</span> today?</h1>'
    '<p>This app predicts what share of the daily plan a garment sewing team will complete, '
    'using a K-Nearest Neighbors model trained on real factory data. Enter the team conditions and press Predict.</p>'
    '<div class="chips"><span class="chip">🧠 KNN, k = <b>9</b></span><span class="chip">📉 RMSE <b>0.127</b></span>'
    '<span class="chip">📈 R² <b>0.39</b></span><span class="chip">🏭 <b>1,197</b> team-days</span></div>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="steps">'
    '<div class="step"><div class="n">1</div><div><b>Pick an example</b><span>or use your own values</span></div></div>'
    '<div class="step"><div class="n">2</div><div><b>Adjust the numbers</b><span>every field has a safe range</span></div></div>'
    '<div class="step"><div class="n">3</div><div><b>Press Predict</b><span>the saved model answers instantly</span></div></div>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sect"><div class="ico">🎬</div><div><h3>Start here</h3><small>Choose a real test-set example or enter your own values</small></div></div>',
    unsafe_allow_html=True,
)
st.radio("Input values", [OWN] + list(EXAMPLES.keys()), key="picker", horizontal=True,
         on_change=apply_example, label_visibility="collapsed")

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="sect"><div class="ico">🧑‍🏭</div><div><h3>Team and day</h3><small>Who is working and when</small></div></div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        department = c1.selectbox("Department", ["sewing", "finishing"], key="department",
                                  format_func=lambda x: "Sewing" if x == "sewing" else "Finishing",
                                  help="Sewing teams build the garment, finishing teams do the final touches. Finishing has no work in progress.")
        team = c2.selectbox("Team", list(range(1, 13)), key="team", help="Team number 1 to 12.")
        c3, c4 = st.columns(2)
        quarter = c3.selectbox("Quarter", ["Quarter1", "Quarter2", "Quarter3", "Quarter4", "Quarter5"], key="quarter",
                               help="Part of the month (a month is split into up to 5 weekly quarters).")
        day = c4.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"], key="day",
                           help="The factory has no Friday in the data.")
        month = st.select_slider("Month", options=[1, 2, 3], key="month", help="January = 1, February = 2, March = 3.")
        targeted = st.slider("Targeted productivity (the plan)", 0.0, 1.0, step=0.05, key="targeted",
                             help="The share of the daily plan the manager asked the team to reach.")

with right:
    with st.container(border=True):
        st.markdown('<div class="sect"><div class="ico">⚙️</div><div><h3>Work conditions</h3><small>What the day looks like on the floor</small></div></div>',
                    unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        smv = d1.number_input("SMV (task difficulty)", 0.0, 100.0, step=0.5, key="smv",
                              help="Standard minute value: minutes needed for the task. Higher means a harder garment.")
        workers = d2.number_input("Number of workers", 1.0, 100.0, step=1.0, key="workers")
        d3, d4 = st.columns(2)
        over_time = d3.number_input("Overtime (minutes)", 0, 30000, step=100, key="over_time")
        incentive = d4.number_input("Incentive (bonus, BDT)", 0, 5000, step=10, key="incentive",
                                    help="Financial bonus in local currency. 0 means no incentive.")
        d5, d6 = st.columns(2)
        idle_time = d5.number_input("Idle time (minutes)", 0.0, 400.0, step=5.0, key="idle_time",
                                    help="Minutes the production stopped.")
        idle_men = d6.number_input("Idle workers", 0, 60, step=1, key="idle_men")
        d7, d8 = st.columns(2)
        style = d7.number_input("Style changes", 0, 5, step=1, key="style_change",
                                help="How many times the product style changed.")
        wip = d8.number_input("Work in progress (wip)", 0.0, 30000.0, step=50.0, key="wip",
                              disabled=(department == "finishing"),
                              help="Unfinished items. For the finishing department it is set to 0, as in training.")

st.write("")
go = st.button("🧵  Predict productivity")

if go:
    values = dict(
        department=department, team=team, quarter=quarter, day=day, month=month,
        targeted=targeted, smv=smv, wip=wip, over_time=over_time,
        incentive=incentive, idle_time=idle_time, idle_men=idle_men,
        style_change=style, workers=workers,
    )
    pred = float(model.predict(build_row(values))[0])
    actual = None
    ex = EXAMPLES.get(st.session_state.get("picker"))
    if ex is not None and all(abs(float(ex[k]) - float(values[k])) < 1e-9 if k not in
                              ("department", "quarter", "day") else ex[k] == values[k] for k in FIELDS):
        actual = ex.get("actual")
    result_card(pred, values, actual)
    st.caption("Limitation: the model tends to over-estimate very weak days, so treat low plans with care.")
    with st.expander("Show the values sent to the model"):
        st.dataframe(build_row(values).T.rename(columns={0: "value"}))

st.markdown('<div class="foot">Built with 🧵 by <b>Team StitchML</b> · Kakabay Alisher, Muratbek Amina, Armanuly Dias · Intro to Machine Learning</div>',
            unsafe_allow_html=True)
