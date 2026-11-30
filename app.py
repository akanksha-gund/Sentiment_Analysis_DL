import os
import pickle

from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model + vectorizer once at startup
# ---------------------------------------------------------------------------
with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

CLASSES = [str(c) for c in model.classes_]


def predict_sentiment(text: str) -> dict:
    features = vectorizer.transform([text])
    label = str(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    scores = {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, probs)}
    return {
        "label": label,
        "confidence": scores[label],
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# HTML (kept inside app.py as requested)
# ---------------------------------------------------------------------------
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentiment Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg1: #0f172a;
    --bg2: #1e1b4b;
    --card: rgba(255, 255, 255, 0.07);
    --border: rgba(255, 255, 255, 0.14);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #818cf8;
    --accent2: #c084fc;
    --pos: #34d399;
    --neg: #fb7185;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    color: var(--text);
    min-height: 100vh;
    background: linear-gradient(135deg, var(--bg1), var(--bg2));
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px 16px;
    position: relative;
    overflow-x: hidden;
  }
  body::before, body::after {
    content: "";
    position: fixed;
    border-radius: 50%;
    filter: blur(90px);
    opacity: .35;
    z-index: 0;
    pointer-events: none;
  }
  body::before { width: 420px; height: 420px; background: #6366f1; top: -120px; left: -120px; }
  body::after  { width: 380px; height: 380px; background: #a855f7; bottom: -120px; right: -100px; }

  .container { position: relative; z-index: 1; width: 100%; max-width: 640px; }

  header { text-align: center; margin-bottom: 28px; }
  .logo {
    width: 60px; height: 60px; margin: 0 auto 16px;
    border-radius: 18px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    display: grid; place-items: center;
    font-size: 30px;
    box-shadow: 0 10px 30px rgba(129, 140, 248, .45);
  }
  h1 { font-size: clamp(1.8rem, 5vw, 2.4rem); font-weight: 800; letter-spacing: -0.02em; }
  h1 span {
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  header p { color: var(--muted); margin-top: 8px; font-size: .98rem; }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 24px;
    padding: 28px;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 25px 60px rgba(0, 0, 0, .35);
  }

  label { font-size: .85rem; font-weight: 600; color: var(--muted); letter-spacing: .04em; text-transform: uppercase; }
  textarea {
    width: 100%; margin-top: 10px;
    min-height: 140px; resize: vertical;
    padding: 16px 18px;
    font: inherit; font-size: 1rem; line-height: 1.55;
    color: var(--text);
    background: rgba(15, 23, 42, .55);
    border: 1px solid var(--border);
    border-radius: 16px;
    outline: none;
    transition: border-color .2s, box-shadow .2s;
  }
  textarea::placeholder { color: #64748b; }
  textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 4px rgba(129, 140, 248, .22); }

  .meta { display: flex; justify-content: space-between; align-items: center; margin-top: 8px; font-size: .8rem; color: var(--muted); }
  .clear { background: none; border: none; color: var(--muted); cursor: pointer; font: inherit; font-size: .8rem; }
  .clear:hover { color: var(--text); }

  .examples { margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .examples small { color: var(--muted); font-size: .8rem; margin-right: 2px; }
  .chip {
    background: rgba(255, 255, 255, .06);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 6px 12px; border-radius: 999px;
    font: inherit; font-size: .8rem; cursor: pointer;
    transition: background .2s, transform .15s;
  }
  .chip:hover { background: rgba(129, 140, 248, .25); transform: translateY(-1px); }

  .btn {
    width: 100%; margin-top: 22px;
    padding: 15px 20px;
    font: inherit; font-weight: 700; font-size: 1.02rem;
    color: #fff; border: none; border-radius: 14px; cursor: pointer;
    background: linear-gradient(90deg, #6366f1, #a855f7);
    box-shadow: 0 10px 25px rgba(99, 102, 241, .4);
    transition: transform .15s, box-shadow .2s, opacity .2s;
    display: flex; align-items: center; justify-content: center; gap: 10px;
  }
  .btn:hover { transform: translateY(-2px); box-shadow: 0 14px 32px rgba(99, 102, 241, .55); }
  .btn:active { transform: translateY(0); }
  .btn:disabled { opacity: .6; cursor: not-allowed; transform: none; }
  .spinner {
    width: 18px; height: 18px; border-radius: 50%;
    border: 3px solid rgba(255, 255, 255, .35); border-top-color: #fff;
    animation: spin .7s linear infinite; display: none;
  }
  .loading .spinner { display: block; }
  @keyframes spin { to { transform: rotate(360deg); } }

  .error { margin-top: 16px; padding: 12px 16px; border-radius: 12px; background: rgba(251, 113, 133, .15); border: 1px solid rgba(251, 113, 133, .4); color: #fecdd3; font-size: .9rem; display: none; }

  .result { display: none; margin-top: 26px; padding-top: 24px; border-top: 1px solid var(--border); animation: rise .5s ease; }
  @keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
  .verdict { display: flex; align-items: center; gap: 16px; }
  .emoji { font-size: 3rem; line-height: 1; animation: pop .5s cubic-bezier(.2, 1.6, .4, 1); }
  @keyframes pop { from { transform: scale(.3); opacity: 0; } to { transform: scale(1); opacity: 1; } }
  .verdict h2 { font-size: 1.7rem; font-weight: 800; text-transform: capitalize; }
  .verdict p { color: var(--muted); font-size: .92rem; margin-top: 2px; }
  .result.positive h2 { color: var(--pos); }
  .result.negative h2 { color: var(--neg); }

  .bars { margin-top: 22px; display: grid; gap: 14px; }
  .bar-row .top { display: flex; justify-content: space-between; font-size: .85rem; font-weight: 600; margin-bottom: 6px; text-transform: capitalize; }
  .track { height: 10px; background: rgba(255, 255, 255, .09); border-radius: 999px; overflow: hidden; }
  .fill { height: 100%; width: 0; border-radius: 999px; transition: width .9s cubic-bezier(.2, .8, .2, 1); }
  .fill.positive { background: linear-gradient(90deg, #10b981, var(--pos)); }
  .fill.negative { background: linear-gradient(90deg, #f43f5e, var(--neg)); }
  .fill.other { background: linear-gradient(90deg, var(--accent), var(--accent2)); }

  footer { text-align: center; margin-top: 22px; color: var(--muted); font-size: .8rem; }

  @media (max-width: 480px) {
    .card { padding: 20px; border-radius: 20px; }
    .emoji { font-size: 2.5rem; }
  }
</style>
</head>
<body>
  <div class="container">
    <header>
      <div class="logo">&#128172;</div>
      <h1>Sentiment <span>Analyzer</span></h1>
      <p>Paste any review or sentence and find out if it sounds positive or negative.</p>
    </header>

    <main class="card" id="card">
      <label for="text">Your text</label>
      <textarea id="text" maxlength="2000" placeholder="e.g. The product quality is amazing and delivery was super fast!"></textarea>
      <div class="meta">
        <span><span id="count">0</span> / 2000</span>
        <button class="clear" id="clear" type="button">Clear</button>
      </div>

      <div class="examples">
        <small>Try:</small>
        <button class="chip" type="button" data-t="I absolutely love this! Best purchase I have made all year.">&#128525; Positive</button>
        <button class="chip" type="button" data-t="Terrible experience. The item broke in two days and support never replied.">&#128545; Negative</button>
        <button class="chip" type="button" data-t="Great value for money, works perfectly and looks beautiful.">&#11088; Review</button>
      </div>

      <button class="btn" id="analyze" type="button">
        <span class="spinner"></span><span id="btn-label">Analyze Sentiment</span>
      </button>

      <div class="error" id="error"></div>

      <section class="result" id="result">
        <div class="verdict">
          <div class="emoji" id="emoji"></div>
          <div>
            <h2 id="label"></h2>
            <p id="conf"></p>
          </div>
        </div>
        <div class="bars" id="bars"></div>
      </section>
    </main>

    <footer>Powered by Naive Bayes &amp; TF-IDF &middot; Built with Flask</footer>
  </div>

<script>
  const $ = (id) => document.getElementById(id);
  const textEl = $("text"), btn = $("analyze"), errEl = $("error"), resEl = $("result");

  textEl.addEventListener("input", () => { $("count").textContent = textEl.value.length; });
  $("clear").addEventListener("click", () => {
    textEl.value = ""; $("count").textContent = 0;
    resEl.style.display = "none"; errEl.style.display = "none"; textEl.focus();
  });
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    textEl.value = c.dataset.t; $("count").textContent = textEl.value.length; analyze();
  }));
  textEl.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze(); });
  btn.addEventListener("click", analyze);

  function showError(msg) { errEl.textContent = msg; errEl.style.display = "block"; resEl.style.display = "none"; }

  async function analyze() {
    const text = textEl.value.trim();
    errEl.style.display = "none";
    if (!text) { showError("Please enter some text first."); return; }

    btn.disabled = true; btn.classList.add("loading"); $("btn-label").textContent = "Analyzing...";
    try {
      const r = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Something went wrong.");
      render(data);
    } catch (e) {
      showError(e.message || "Could not reach the server.");
    } finally {
      btn.disabled = false; btn.classList.remove("loading"); $("btn-label").textContent = "Analyze Sentiment";
    }
  }

  function render(d) {
    const key = d.label.toLowerCase();
    const isPos = key === "positive", isNeg = key === "negative";
    resEl.className = "result " + (isPos ? "positive" : isNeg ? "negative" : "");
    $("emoji").textContent = isPos ? "\\uD83D\\uDE0A" : isNeg ? "\\uD83D\\uDE1E" : "\\uD83D\\uDE10";
    $("label").textContent = d.label;
    $("conf").textContent = d.confidence.toFixed(1) + "% confident";

    const bars = $("bars"); bars.innerHTML = "";
    Object.entries(d.scores).sort((a, b) => b[1] - a[1]).forEach(([name, pct]) => {
      const cls = name === "positive" ? "positive" : name === "negative" ? "negative" : "other";
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = '<div class="top"><span></span><span>' + pct.toFixed(1) + '%</span></div>' +
                      '<div class="track"><div class="fill ' + cls + '"></div></div>';
      row.querySelector("span").textContent = name;
      bars.appendChild(row);
      requestAnimationFrame(() => requestAnimationFrame(() => { row.querySelector(".fill").style.width = pct + "%"; }));
    });
    resEl.style.display = "block";
    resEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return HTML_PAGE


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or request.form.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please enter some text."}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text is too long (max 2000 characters)."}), 400
    return jsonify(predict_sentiment(text))


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
