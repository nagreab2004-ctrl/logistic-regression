"""
Student Success & Dropout-Risk Predictor
Flask app serving a Logistic Regression model (logistic.pkl).
Run:  python app.py        ->  http://127.0.0.1:5000
Prod: gunicorn app:app     (e.g. on Render)
"""
import os
import pickle
import warnings

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic.pkl")

app = Flask(__name__)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)
COEF = dict(zip(FEATURES, model.coef_[0]))

# Adjust min/max/step/default here if your dataset uses different scales.
# default = "typical student" reference used for the factor-influence chart.
FIELDS = [
    {"name": "scholarship", "label": "Scholarship", "type": "toggle", "default": 0,
     "group": "Background", "icon": "🎓", "hint": "Is the student on a scholarship?"},
    {"name": "high_school_gpa", "label": "High-school GPA", "type": "range", "min": 0, "max": 4, "step": 0.01, "default": 3.0,
     "group": "Background", "icon": "📘", "hint": "Scale 0 – 4"},
    {"name": "admission_score", "label": "Admission score", "type": "range", "min": 0, "max": 100, "step": 1, "default": 70,
     "group": "Background", "icon": "📝", "hint": "Entrance / admission score (0 – 100)"},
    {"name": "attendance_pct", "label": "Attendance %", "type": "range", "min": 0, "max": 100, "step": 1, "default": 80,
     "group": "Engagement", "icon": "📅", "hint": "Class attendance percentage"},
    {"name": "study_hours_week", "label": "Study hours / week", "type": "range", "min": 0, "max": 60, "step": 1, "default": 15,
     "group": "Engagement", "icon": "⏱️", "hint": "Self-study hours per week"},
    {"name": "part_time_job_hours", "label": "Part-time job hours / week", "type": "range", "min": 0, "max": 40, "step": 1, "default": 5,
     "group": "Engagement", "icon": "💼", "hint": "Weekly work hours outside college"},
    {"name": "lms_logins_week", "label": "LMS logins / week", "type": "range", "min": 0, "max": 40, "step": 1, "default": 10,
     "group": "Engagement", "icon": "💻", "hint": "Learning-platform logins per week"},
    {"name": "stress_index", "label": "Stress index", "type": "range", "min": 0, "max": 10, "step": 0.1, "default": 5,
     "group": "Engagement", "icon": "🧠", "hint": "Self-reported stress (0 – 10)"},
    {"name": "sem1_gpa", "label": "Semester 1 GPA", "type": "range", "min": 0, "max": 4, "step": 0.01, "default": 2.8,
     "group": "Academics", "icon": "1️⃣", "hint": "Scale 0 – 4"},
    {"name": "sem1_credits_passed_pct", "label": "Sem 1 credits passed %", "type": "range", "min": 0, "max": 100, "step": 1, "default": 85,
     "group": "Academics", "icon": "✅", "hint": "Share of credits cleared"},
    {"name": "sem2_gpa", "label": "Semester 2 GPA", "type": "range", "min": 0, "max": 4, "step": 0.01, "default": 2.8,
     "group": "Academics", "icon": "2️⃣", "hint": "Scale 0 – 4"},
    {"name": "final_gpa", "label": "Final / current GPA", "type": "range", "min": 0, "max": 4, "step": 0.01, "default": 2.8,
     "group": "Academics", "icon": "🏆", "hint": "Scale 0 – 4"},
]
FIELD_MAP = {f["name"]: f for f in FIELDS}

TIPS = {
    "final_gpa": "Recent academic performance is the strongest signal – academic coaching and tutoring can move it fastest.",
    "sem2_gpa": "Semester 2 results are slipping – schedule a mentor check-in and review course load.",
    "sem1_gpa": "Early-semester grades were low – a study-skills workshop can help rebuild momentum.",
    "stress_index": "High stress detected – counselling and wellness resources are recommended.",
    "scholarship": "No scholarship support – explore financial-aid or merit-grant options.",
    "study_hours_week": "Very few study hours – help the student build a weekly study routine.",
    "high_school_gpa": "Weaker academic background – bridge courses can close foundational gaps.",
    "part_time_job_hours": "Heavy part-time work hours – flexible timetable or campus jobs may help.",
    "lms_logins_week": "Low learning-platform activity – nudge the student with reminders and content.",
}


def build_frame(values):
    return pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)


def parse_input(payload):
    values = {}
    for f in FIELDS:
        raw = payload.get(f["name"], f["default"])
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid value for {f['label']}")
        if f["type"] == "toggle":
            v = 1.0 if v >= 0.5 else 0.0
        else:
            v = min(max(v, f["min"]), f["max"])
        values[f["name"]] = v
    return values


def run_prediction(values):
    X = build_frame(values)
    prob = float(model.predict_proba(X)[0][1])  # probability of class 1 (= at-risk)
    pct = round(prob * 100, 1)
    if pct < 35:
        level, label = "low", "Low Risk"
        summary = "Strong indicators of success. This student is on a healthy track."
    elif pct < 65:
        level, label = "medium", "Moderate Risk"
        summary = "Mixed signals. Early, light-touch support could shift the outcome."
    else:
        level, label = "high", "High Risk"
        summary = "Multiple risk factors present. Proactive intervention is recommended."

    # Influence of each feature relative to a "typical" student (coef x deviation)
    drivers = []
    for name in FEATURES:
        ref = FIELD_MAP[name]["default"]
        impact = COEF[name] * (values[name] - ref)
        drivers.append({"name": name, "label": FIELD_MAP[name]["label"], "impact": round(impact, 3)})
    drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)

    tips = [TIPS[d["name"]] for d in drivers if d["impact"] > 0.15 and d["name"] in TIPS][:3]
    if not tips:
        tips = ["Keep up the good work – continue regular attendance and study habits."]

    return {"probability": pct, "level": level, "label": label, "summary": summary,
            "drivers": drivers[:8], "tips": tips}


@app.route("/")
def index():
    return render_template_string(PAGE, fields=FIELDS)


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        values = parse_input(request.get_json(force=True, silent=True) or {})
        return jsonify(run_prediction(values))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # pragma: no cover
        return jsonify({"error": "Prediction failed: " + str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "features": len(FEATURES), "model": type(model).__name__})


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Risk Predictor | ML Portfolio Project</title>
<meta name="description" content="Logistic Regression model deployed with Flask that predicts student dropout risk.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#070a1a;--card:rgba(255,255,255,.055);--bd:rgba(255,255,255,.12);--tx:#e8ecff;--mut:#9aa4d0;
--a:#7c5cff;--b:#00d4ff;--ok:#22e0a1;--warn:#ffb84d;--bad:#ff5c7a}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:Inter,system-ui,sans-serif;background:var(--bg);color:var(--tx);overflow-x:hidden;line-height:1.55}
.blob{position:fixed;border-radius:50%;filter:blur(90px);opacity:.45;z-index:0;animation:float 18s ease-in-out infinite}
.b1{width:480px;height:480px;background:var(--a);top:-120px;left:-120px}
.b2{width:420px;height:420px;background:var(--b);bottom:-100px;right:-100px;animation-delay:-6s}
.b3{width:300px;height:300px;background:#ff5ca8;top:45%;left:55%;opacity:.22;animation-delay:-11s}
@keyframes float{50%{transform:translate(60px,-50px) scale(1.12)}}
canvas#net{position:fixed;inset:0;z-index:0;opacity:.5}
nav{position:sticky;top:0;z-index:20;display:flex;justify-content:space-between;align-items:center;padding:14px 5vw;
backdrop-filter:blur(14px);background:rgba(7,10,26,.6);border-bottom:1px solid var(--bd)}
.logo{font-family:'Space Grotesk';font-weight:700;font-size:1.15rem;background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;color:transparent}
nav a{color:var(--mut);text-decoration:none;margin-left:22px;font-size:.92rem;transition:.2s}
nav a:hover{color:#fff}
main{position:relative;z-index:1;max-width:1180px;margin:auto;padding:0 5vw 70px}
.hero{text-align:center;padding:80px 0 50px}
.pill{display:inline-block;padding:6px 16px;border:1px solid var(--bd);border-radius:99px;background:var(--card);color:var(--b);font-size:.82rem;font-weight:600;animation:rise .8s both}
h1{font-family:'Space Grotesk';font-size:clamp(2.2rem,6vw,4.2rem);line-height:1.08;margin:22px 0 18px;animation:rise .8s .1s both}
h1 span{background:linear-gradient(90deg,var(--a),var(--b),#ff5ca8,var(--a));background-size:300%;-webkit-background-clip:text;color:transparent;animation:shine 6s linear infinite}
@keyframes shine{to{background-position:300%}}
.hero p{max-width:680px;margin:auto;color:var(--mut);font-size:1.1rem;animation:rise .8s .2s both}
.cta{margin-top:34px;display:flex;gap:14px;justify-content:center;flex-wrap:wrap;animation:rise .8s .3s both}
.btn{border:0;cursor:pointer;padding:14px 28px;border-radius:14px;font-weight:700;font-size:1rem;color:#fff;text-decoration:none;
background:linear-gradient(135deg,var(--a),var(--b));box-shadow:0 10px 30px -8px var(--a);transition:.25s;font-family:inherit}
.btn:hover{transform:translateY(-3px) scale(1.03)}
.btn.ghost{background:var(--card);border:1px solid var(--bd);box-shadow:none}
@keyframes rise{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:none}}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:18px;margin:10px 0 60px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:22px;padding:24px;backdrop-filter:blur(12px)}
.stat{text-align:center;transition:.3s}.stat:hover{transform:translateY(-6px);border-color:var(--a)}
.stat b{font-family:'Space Grotesk';font-size:2.2rem;display:block;background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;color:transparent}
.stat small{color:var(--mut)}
h2{font-family:'Space Grotesk';font-size:2rem;margin-bottom:8px}
.sub{color:var(--mut);margin-bottom:28px}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:26px;align-items:start}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.presets{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:20px}
.chip{padding:8px 16px;border-radius:99px;border:1px solid var(--bd);background:var(--card);color:var(--tx);cursor:pointer;font-size:.85rem;font-family:inherit;transition:.2s}
.chip:hover{background:var(--a);border-color:var(--a)}
fieldset{border:0;margin-bottom:18px}
legend{font-weight:700;color:var(--b);font-size:.82rem;letter-spacing:.12em;text-transform:uppercase;margin-bottom:12px}
.f{margin-bottom:16px}
.f label{display:flex;justify-content:space-between;font-size:.92rem;font-weight:500}
.f label em{font-style:normal;color:var(--b);font-weight:700;font-variant-numeric:tabular-nums}
.f small{color:var(--mut);font-size:.76rem}
input[type=range]{-webkit-appearance:none;width:100%;height:7px;border-radius:9px;margin:9px 0 3px;outline:0;
background:linear-gradient(90deg,var(--a) var(--p,50%),rgba(255,255,255,.12) var(--p,50%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;border:4px solid var(--a);cursor:pointer;transition:.2s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25)}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:#fff;border:4px solid var(--a)}
.tog{display:flex;gap:10px;margin-top:8px}
.tog button{flex:1;padding:10px;border-radius:12px;border:1px solid var(--bd);background:transparent;color:var(--tx);cursor:pointer;font-family:inherit;transition:.2s}
.tog button.on{background:linear-gradient(135deg,var(--a),var(--b));border-color:transparent;font-weight:700}
.result{position:sticky;top:84px;text-align:center}
.gauge{width:240px;height:240px;margin:6px auto;position:relative}
.gauge svg{transform:rotate(-90deg)}
.gauge circle{fill:none;stroke-width:16;stroke-linecap:round}
.gauge .trk{stroke:rgba(255,255,255,.1)}
.gauge .val{stroke:url(#g);stroke-dasharray:597;stroke-dashoffset:597;transition:stroke-dashoffset 1.4s cubic-bezier(.2,.8,.2,1)}
.gnum{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.gnum b{font-family:'Space Grotesk';font-size:3.1rem}.gnum span{color:var(--mut);font-size:.8rem}
.badge{display:inline-block;padding:7px 20px;border-radius:99px;font-weight:800;margin:6px 0 10px;transition:.4s}
.low{background:rgba(34,224,161,.15);color:var(--ok)}.medium{background:rgba(255,184,77,.15);color:var(--warn)}.high{background:rgba(255,92,122,.15);color:var(--bad)}
.idle{background:var(--card);color:var(--mut)}
.drv{text-align:left;margin-top:18px}
.drv h4{font-size:.85rem;color:var(--mut);margin-bottom:10px}
.row{display:grid;grid-template-columns:120px 1fr;gap:10px;align-items:center;font-size:.78rem;margin-bottom:7px}
.bar{height:9px;border-radius:9px;background:rgba(255,255,255,.07);position:relative;overflow:hidden}
.bar i{position:absolute;top:0;height:100%;width:0;transition:width 1s ease;border-radius:9px}
.bar i.p{left:50%;background:var(--bad)}.bar i.n{right:50%;background:var(--ok)}
.tips{text-align:left;margin-top:16px;font-size:.88rem}
.tips li{margin:0 0 8px 18px;color:var(--mut)}
.legend{font-size:.72rem;color:var(--mut);margin-top:8px;display:flex;justify-content:space-between}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:18px;margin-top:20px}
.step{transition:.3s}.step:hover{transform:translateY(-6px);border-color:var(--b)}
.step .n{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-weight:800;background:linear-gradient(135deg,var(--a),var(--b));margin-bottom:12px}
.tags{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.tags span{padding:7px 15px;border-radius:99px;background:var(--card);border:1px solid var(--bd);font-size:.85rem}
section{margin-top:80px}
.reveal{opacity:0;transform:translateY(34px);transition:1s cubic-bezier(.2,.7,.2,1)}.reveal.in{opacity:1;transform:none}
footer{position:relative;z-index:1;text-align:center;padding:30px;color:var(--mut);border-top:1px solid var(--bd);font-size:.88rem}
.spin{display:none;width:18px;height:18px;border:3px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:sp .7s linear infinite;margin-left:8px;vertical-align:middle}
@keyframes sp{to{transform:rotate(360deg)}}
.loading .spin{display:inline-block}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<canvas id="net"></canvas>

<nav>
  <div class="logo">⚡ RiskPredict.AI</div>
  <div><a href="#predict">Predictor</a><a href="#about">About Model</a><a href="#stack">Tech Stack</a></div>
</nav>

<main>
<header class="hero">
  <span class="pill">🚀 End-to-end ML project · Logistic Regression + Flask</span>
  <h1>Predict <span>Student Dropout Risk</span><br>before it happens</h1>
  <p>An interactive machine-learning web app that turns 12 academic and behavioural signals into a real-time risk score with explainable factors and actionable recommendations.</p>
  <div class="cta">
    <a href="#predict" class="btn">Try the Predictor →</a>
    <a href="#about" class="btn ghost">How it works</a>
  </div>
</header>

<div class="stats">
  <div class="card stat reveal"><b data-count="12">0</b><small>Input features</small></div>
  <div class="card stat reveal"><b data-count="2">0</b><small>Prediction classes</small></div>
  <div class="card stat reveal"><b data-count="100" data-suffix="ms" data-pre="&lt;">0</b><small>Response time</small></div>
  <div class="card stat reveal"><b data-count="100" data-suffix="%">0</b><small>Explainable output</small></div>
</div>

<section id="predict" class="reveal" style="margin-top:20px">
  <h2>Live Risk Predictor</h2>
  <p class="sub">Adjust the sliders or load a sample profile – the model scores it instantly.</p>
  <div class="grid">
    <div class="card">
      <div class="presets">
        <button class="chip" onclick="preset('good')">🌟 Top performer</button>
        <button class="chip" onclick="preset('avg')">🙂 Average student</button>
        <button class="chip" onclick="preset('risk')">⚠️ At-risk student</button>
        <button class="chip" onclick="preset('reset')">↺ Reset</button>
      </div>
      <form id="form" onsubmit="return false">
      {% for g in ['Background','Engagement','Academics'] %}
        <fieldset><legend>{{ g }}</legend>
        {% for f in fields if f.group == g %}
          <div class="f">
          {% if f.type == 'toggle' %}
            <label><span>{{ f.icon }} {{ f.label }}</span></label>
            <div class="tog" data-name="{{ f.name }}">
              <button type="button" data-v="0" class="on">No</button>
              <button type="button" data-v="1">Yes</button>
            </div>
          {% else %}
            <label for="{{ f.name }}"><span>{{ f.icon }} {{ f.label }}</span><em id="v_{{ f.name }}">{{ f.default }}</em></label>
            <input type="range" id="{{ f.name }}" name="{{ f.name }}" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}">
          {% endif %}
            <small>{{ f.hint }}</small>
          </div>
        {% endfor %}
        </fieldset>
      {% endfor %}
        <button class="btn" id="go" style="width:100%" onclick="predict()">Analyze Student <span class="spin"></span></button>
      </form>
    </div>

    <div class="card result" id="result">
      <div class="gauge">
        <svg viewBox="0 0 220 220" width="240" height="240">
          <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22e0a1"/><stop offset=".55" stop-color="#ffb84d"/><stop offset="1" stop-color="#ff5c7a"/></linearGradient></defs>
          <circle class="trk" cx="110" cy="110" r="95"/>
          <circle class="val" id="arc" cx="110" cy="110" r="95"/>
        </svg>
        <div class="gnum"><b id="pct">--</b><span>RISK PROBABILITY</span></div>
      </div>
      <div class="badge idle" id="badge">Awaiting analysis</div>
      <p id="summary" style="color:var(--mut)">Click “Analyze Student” to see the prediction.</p>
      <div class="drv" id="drv" style="display:none">
        <h4>WHAT'S DRIVING THIS SCORE</h4>
        <div id="rows"></div>
        <div class="legend"><span>🟢 lowers risk</span><span>raises risk 🔴</span></div>
        <ul class="tips" id="tips"></ul>
      </div>
    </div>
  </div>
</section>

<section id="about" class="reveal">
  <h2>How it works</h2>
  <p class="sub">A clean ML pipeline from raw student data to a deployed prediction service.</p>
  <div class="how">
    <div class="card step"><div class="n">1</div><h3>Collect signals</h3><p style="color:var(--mut)">Scholarship, GPA history, attendance, study habits, LMS activity, stress and workload.</p></div>
    <div class="card step"><div class="n">2</div><h3>Logistic Regression</h3><p style="color:var(--mut)">A transparent, interpretable classifier outputs the probability a student is at risk.</p></div>
    <div class="card step"><div class="n">3</div><h3>Explain the score</h3><p style="color:var(--mut)">Coefficient-based influence shows which factors push the risk up or down.</p></div>
    <div class="card step"><div class="n">4</div><h3>Recommend action</h3><p style="color:var(--mut)">Targeted interventions are suggested for advisors and student-success teams.</p></div>
  </div>
</section>

<section id="stack" class="reveal">
  <h2>Tech stack</h2>
  <p class="sub">Built to be lightweight, explainable and easy to deploy.</p>
  <div class="card">
    <div class="tags"><span>🐍 Python</span><span>🌶️ Flask</span><span>🤖 scikit-learn</span><span>📈 Logistic Regression</span><span>🐼 Pandas</span><span>🔢 NumPy</span><span>🎨 HTML · CSS · JS</span><span>🚀 Gunicorn / Render</span></div>
    <p style="margin-top:18px;color:var(--mut)">REST endpoint: <code style="color:var(--b)">POST /api/predict</code> accepts JSON and returns probability, risk level, top drivers and recommendations. Health check at <code style="color:var(--b)">/health</code>.</p>
  </div>
</section>
</main>

<footer>Built by <b>Asmita Nagre</b> · Final-year B.E. AI &amp; Data Science · Open to Data Analytics / Data Science roles<br>
<span style="font-size:.78rem">For educational demonstration – predictions support, not replace, human judgement.</span></footer>

<script>
const FIELDS = {{ fields|tojson }};
const DEFAULTS = Object.fromEntries(FIELDS.map(f => [f.name, f.default]));
const PRESETS = {
  good:{scholarship:1,high_school_gpa:3.8,admission_score:92,attendance_pct:96,study_hours_week:28,part_time_job_hours:2,lms_logins_week:24,stress_index:2.5,sem1_gpa:3.7,sem1_credits_passed_pct:100,sem2_gpa:3.8,final_gpa:3.8},
  avg:{scholarship:0,high_school_gpa:3.0,admission_score:70,attendance_pct:80,study_hours_week:15,part_time_job_hours:5,lms_logins_week:10,stress_index:5,sem1_gpa:2.8,sem1_credits_passed_pct:85,sem2_gpa:2.8,final_gpa:2.8},
  risk:{scholarship:0,high_school_gpa:2.2,admission_score:48,attendance_pct:52,study_hours_week:4,part_time_job_hours:25,lms_logins_week:2,stress_index:8.8,sem1_gpa:1.6,sem1_credits_passed_pct:50,sem2_gpa:1.3,final_gpa:1.1},
  reset:DEFAULTS
};

// ----- sliders -----
function paint(el){const p=(el.value-el.min)/(el.max-el.min)*100;el.style.setProperty('--p',p+'%');
  const o=document.getElementById('v_'+el.name);if(o)o.textContent=(+el.value).toFixed(el.step<1?(el.step<0.1?2:1):0);}
document.querySelectorAll('input[type=range]').forEach(el=>{paint(el);el.addEventListener('input',()=>paint(el));});
document.querySelectorAll('.tog').forEach(t=>t.querySelectorAll('button').forEach(b=>b.onclick=()=>setTog(t,b.dataset.v)));
function setTog(t,v){t.dataset.value=v;t.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.v==v));}
function preset(k){const d=PRESETS[k];
  for(const [n,v] of Object.entries(d)){
    const r=document.getElementById(n);
    if(r){r.value=v;paint(r);}
    else{const t=document.querySelector(`.tog[data-name="${n}"]`);if(t)setTog(t,v);}
  }
  predict();}
function collect(){const d={};
  FIELDS.forEach(f=>{
    if(f.type==='toggle'){const t=document.querySelector(`.tog[data-name="${f.name}"]`);d[f.name]=+(t.dataset.value||0);}
    else d[f.name]=+document.getElementById(f.name).value;});
  return d;}

// ----- predict -----
async function predict(){
  const btn=document.getElementById('go');btn.classList.add('loading');
  try{
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(collect())});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'Request failed');
    show(j);
    if(window.innerWidth<900) document.getElementById('result').scrollIntoView({behavior:'smooth',block:'center'});
  }catch(e){document.getElementById('summary').textContent='⚠️ '+e.message;}
  btn.classList.remove('loading');
}
function show(j){
  const arc=document.getElementById('arc');
  arc.style.strokeDashoffset=597-(597*j.probability/100);
  countTo(document.getElementById('pct'),j.probability,1,'%');
  const b=document.getElementById('badge');b.className='badge '+j.level;b.textContent=j.label;
  document.getElementById('summary').textContent=j.summary;
  const max=Math.max(...j.drivers.map(d=>Math.abs(d.impact)),0.01);
  const rows=document.getElementById('rows');rows.innerHTML='';
  j.drivers.forEach(d=>{
    const w=Math.abs(d.impact)/max*50;
    rows.insertAdjacentHTML('beforeend',`<div class="row"><span>${d.label}</span><div class="bar"><i class="${d.impact>0?'p':'n'}" data-w="${w}"></i></div></div>`);});
  requestAnimationFrame(()=>rows.querySelectorAll('i').forEach(i=>i.style.width=i.dataset.w+'%'));
  document.getElementById('tips').innerHTML=j.tips.map(t=>`<li>${t}</li>`).join('');
  document.getElementById('drv').style.display='block';
}
function countTo(el,to,dec,suf){const s=performance.now(),from=parseFloat(el.textContent)||0;
  (function f(t){const p=Math.min((t-s)/1200,1),e=1-Math.pow(1-p,3);el.textContent=(from+(to-from)*e).toFixed(dec)+suf;if(p<1)requestAnimationFrame(f);})(s);}

// ----- scroll reveal + stat counters -----
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');
  const c=e.target.querySelector('[data-count]');
  if(c&&!c.dataset.done){c.dataset.done=1;const pre=c.dataset.pre||'',suf=c.dataset.suffix||'',to=+c.dataset.count,s=performance.now();
    (function f(t){const p=Math.min((t-s)/1400,1);c.innerHTML=pre+Math.round(to*(1-Math.pow(1-p,3)))+suf;if(p<1)requestAnimationFrame(f);})(s);}
  io.unobserve(e.target);}}),{threshold:.15});
document.querySelectorAll('.reveal').forEach(el=>io.observe(el));

// ----- animated neural-network background -----
const cv=document.getElementById('net'),cx=cv.getContext('2d');let W,H,pts=[];
function size(){W=cv.width=innerWidth;H=cv.height=innerHeight;pts=Array.from({length:Math.min(70,Math.floor(W/18))},()=>({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.4,vy:(Math.random()-.5)*.4}));}
size();addEventListener('resize',size);
(function draw(){cx.clearRect(0,0,W,H);
  pts.forEach((p,i)=>{p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>W)p.vx*=-1;if(p.y<0||p.y>H)p.vy*=-1;
    cx.fillStyle='rgba(150,170,255,.7)';cx.beginPath();cx.arc(p.x,p.y,1.8,0,7);cx.fill();
    for(let j=i+1;j<pts.length;j++){const q=pts[j],d=Math.hypot(p.x-q.x,p.y-q.y);
      if(d<120){cx.strokeStyle=`rgba(124,92,255,${.25*(1-d/120)})`;cx.beginPath();cx.moveTo(p.x,p.y);cx.lineTo(q.x,q.y);cx.stroke();}}});
  requestAnimationFrame(draw);})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
