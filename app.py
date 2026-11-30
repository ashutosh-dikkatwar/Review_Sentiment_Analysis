"""
Review Sentiment Analyzer - Flask app
Frontend (HTML + CSS + JS) is embedded in this file - no templates folder needed.
Model files (put them next to this file, or inside a /models folder):
    vectorizer.pkl                 -> TfidfVectorizer
    Review_sentiment_analysis.pkl  -> MultinomialNB (classes: negative / positive)
"""
import html
import os
import pickle
import re

import numpy as np
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_CHARS = 5000

app = Flask(__name__)


# --------------------------------------------------------------------------- #
# Load models once, at startup
# --------------------------------------------------------------------------- #
def _find(filename):
    for folder in (BASE_DIR, os.path.join(BASE_DIR, "models"), os.path.join(BASE_DIR, "model")):
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"'{filename}' not found. Place it next to app.py or in a 'models/' folder."
    )


def _load(filename):
    path = _find(filename)
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


vectorizer = _load("vectorizer.pkl")
model = _load("Review_sentiment_analysis.pkl")

CLASSES = [str(c).lower() for c in model.classes_]
POS_IDX = CLASSES.index("positive") if "positive" in CLASSES else len(CLASSES) - 1
NEG_IDX = 1 - POS_IDX if len(CLASSES) == 2 else 0

_feature_names = None


def feature_names():
    """Loaded lazily - the vocabulary is large."""
    global _feature_names
    if _feature_names is None:
        _feature_names = vectorizer.get_feature_names_out()
    return _feature_names


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)       # strip html tags
    text = re.sub(r"\s+", " ", text).strip()
    return text


def confidence_label(p):
    """
    MultinomialNB on TF-IDF gives compressed probabilities (often 55-70% even for
    clear reviews), so we describe signal strength instead of claiming certainty.
    """
    if p >= 0.90:
        return "Very strong signal"
    if p >= 0.70:
        return "Clear signal"
    if p >= 0.53:
        return "Mild signal"
    return "No clear signal"


def key_words(X, limit=6):
    """Words in the review that pushed the result most towards positive / negative."""
    try:
        diff = model.feature_log_prob_[POS_IDX] - model.feature_log_prob_[NEG_IDX]
        row = X.tocsr()
        idx = row.indices
        keep = np.abs(diff[idx]) >= 0.35          # ignore words that barely lean either way
        idx, data = idx[keep], row.data[keep]
        score = data * diff[idx]
        names = feature_names()
        pairs = sorted(zip(idx, score), key=lambda t: abs(t[1]), reverse=True)
        pos = [names[i] for i, s in pairs if s > 0][:limit]
        neg = [names[i] for i, s in pairs if s < 0][:limit]
        return pos, neg
    except Exception:
        return [], []


def analyse(text):
    X = vectorizer.transform([text])
    proba = model.predict_proba(X)[0]
    pos_p = float(proba[POS_IDX])
    neg_p = float(proba[NEG_IDX])

    top = max(pos_p, neg_p)
    if top < 0.53:
        verdict, emoji, tone = "Mixed or neutral", "😐", "neutral"
        summary = "This review has both good and bad signals, so it doesn't lean clearly either way."
    elif pos_p > neg_p:
        verdict, emoji, tone = "Positive review", "😊", "positive"
        summary = ("The reviewer sounds happy and satisfied." if top >= 0.70
                   else "The review leans positive, though not strongly.")
    else:
        verdict, emoji, tone = "Negative review", "😞", "negative"
        summary = ("The reviewer sounds unhappy or disappointed." if top >= 0.70
                   else "The review leans negative, though not strongly.")

    pos_words, neg_words = key_words(X)
    if X.nnz == 0:
        summary = "None of the words in this text were recognised, so the result is a guess."

    return {
        "verdict": verdict,
        "emoji": emoji,
        "tone": tone,
        "summary": summary,
        "confidence": round(top * 100, 1),
        "confidence_label": confidence_label(top),
        "positive_pct": round(pos_p * 100, 1),
        "negative_pct": round(neg_p * 100, 1),
        "positive_words": pos_words,
        "negative_words": neg_words,
    }


# --------------------------------------------------------------------------- #
# Frontend (single-page UI, light + dark theme)
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Analyzer</title>
<meta name="description" content="Paste a customer review and instantly see whether it sounds positive, negative or mixed.">
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>💬</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<script>
  // Apply saved theme before paint to avoid a flash
  (function () {
    try {
      var t = localStorage.getItem("theme");
      if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
    } catch (e) {}
  })();
</script>
<style>
  :root {
    --bg: #f3f5f9;
    --surface: #ffffff;
    --surface-2: #eef1f7;
    --ink: #121a2b;
    --ink-soft: #55607a;
    --line: #dde2ee;
    --accent: #3a3fd6;
    --accent-ink: #ffffff;
    --pos: #0f8a5f;
    --pos-bg: #e1f5ec;
    --neg: #d23f4b;
    --neg-bg: #fde7e9;
    --neu: #b7791f;
    --neu-bg: #fbf0d9;
    --shadow: 0 1px 2px rgba(18,26,43,.06), 0 12px 32px -12px rgba(18,26,43,.18);
    color-scheme: light;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0c111d;
      --surface: #151c2c;
      --surface-2: #1d263a;
      --ink: #eaeefb;
      --ink-soft: #9aa6c2;
      --line: #2a3550;
      --accent: #8c91ff;
      --accent-ink: #0c111d;
      --pos: #3ddc97;
      --pos-bg: #12332a;
      --neg: #ff7a85;
      --neg-bg: #3b1a20;
      --neu: #f0b95a;
      --neu-bg: #3a2e14;
      --shadow: 0 1px 2px rgba(0,0,0,.4), 0 16px 40px -16px rgba(0,0,0,.7);
      color-scheme: dark;
    }
  }
  :root[data-theme="dark"] {
    --bg: #0c111d;
    --surface: #151c2c;
    --surface-2: #1d263a;
    --ink: #eaeefb;
    --ink-soft: #9aa6c2;
    --line: #2a3550;
    --accent: #8c91ff;
    --accent-ink: #0c111d;
    --pos: #3ddc97;
    --pos-bg: #12332a;
    --neg: #ff7a85;
    --neg-bg: #3b1a20;
    --neu: #f0b95a;
    --neu-bg: #3a2e14;
    --shadow: 0 1px 2px rgba(0,0,0,.4), 0 16px 40px -16px rgba(0,0,0,.7);
    color-scheme: dark;
  }

  * { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    margin: 0;
    min-height: 100vh;
    font-family: "Manrope", system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
    transition: background .25s, color .25s;
  }
  .wrap { max-width: 760px; margin: 0 auto; padding: 28px 20px 56px; }

  header { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 36px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 1.05rem; letter-spacing: -.01em; }
  .brand-mark {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    background: var(--accent); color: var(--accent-ink); font-size: 1.05rem;
  }
  .theme-btn {
    display: inline-flex; align-items: center; gap: 8px;
    border: 1px solid var(--line); background: var(--surface); color: var(--ink);
    padding: 8px 14px; border-radius: 999px; font: inherit; font-weight: 600; font-size: .875rem; cursor: pointer;
  }
  .theme-btn:hover { background: var(--surface-2); }

  h1 { font-size: clamp(1.9rem, 5vw, 2.6rem); line-height: 1.12; letter-spacing: -.03em; margin: 0 0 10px; font-weight: 800; }
  .lead { color: var(--ink-soft); margin: 0 0 28px; max-width: 54ch; font-size: 1.05rem; }

  .card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
    padding: 22px; box-shadow: var(--shadow);
  }
  label.field-label { display: block; font-weight: 700; margin-bottom: 10px; }
  textarea {
    width: 100%; min-height: 150px; resize: vertical;
    font: inherit; color: var(--ink); background: var(--surface-2);
    border: 1.5px solid transparent; border-radius: 14px; padding: 14px 16px;
    transition: border-color .15s, background .15s;
  }
  textarea::placeholder { color: var(--ink-soft); opacity: .8; }
  textarea:focus { outline: none; border-color: var(--accent); background: var(--surface); }
  :focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }

  .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-top: 12px; }
  .count { font-size: .85rem; color: var(--ink-soft); }
  .count.warn { color: var(--neg); font-weight: 700; }

  .samples { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 14px; }
  .samples span { font-size: .85rem; color: var(--ink-soft); margin-right: 2px; }
  .chip-btn {
    border: 1px solid var(--line); background: transparent; color: var(--ink);
    padding: 6px 12px; border-radius: 999px; font: inherit; font-size: .83rem; font-weight: 600; cursor: pointer;
  }
  .chip-btn:hover { background: var(--surface-2); }

  .actions { display: flex; gap: 10px; margin-top: 18px; }
  .btn {
    font: inherit; font-weight: 700; border-radius: 12px; padding: 12px 22px; cursor: pointer; border: 1.5px solid transparent;
  }
  .btn-primary { background: var(--accent); color: var(--accent-ink); flex: 1; }
  .btn-primary:hover:not(:disabled) { filter: brightness(1.08); }
  .btn-primary:disabled { opacity: .6; cursor: progress; }
  .btn-ghost { background: transparent; color: var(--ink); border-color: var(--line); }
  .btn-ghost:hover { background: var(--surface-2); }

  .error {
    margin-top: 14px; padding: 12px 14px; border-radius: 12px; font-weight: 600; font-size: .93rem;
    background: var(--neg-bg); color: var(--neg);
  }

  /* Result */
  #result { margin-top: 22px; }
  .result-card { border-radius: 20px; padding: 24px; border: 1px solid var(--line); background: var(--surface); box-shadow: var(--shadow); animation: reveal .35s ease-out both; }
  @keyframes reveal { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

  .verdict { display: flex; align-items: center; gap: 16px; }
  .verdict .emoji {
    width: 64px; height: 64px; border-radius: 18px; display: grid; place-items: center; font-size: 2.1rem; flex: none;
  }
  .verdict h2 { margin: 0; font-size: 1.55rem; letter-spacing: -.02em; line-height: 1.2; }
  .verdict p { margin: 2px 0 0; color: var(--ink-soft); }
  .tone-positive .emoji { background: var(--pos-bg); }
  .tone-positive h2 { color: var(--pos); }
  .tone-negative .emoji { background: var(--neg-bg); }
  .tone-negative h2 { color: var(--neg); }
  .tone-neutral .emoji { background: var(--neu-bg); }
  .tone-neutral h2 { color: var(--neu); }

  .meter { margin-top: 26px; }
  .meter-labels { display: flex; justify-content: space-between; font-size: .83rem; font-weight: 700; margin-bottom: 8px; }
  .meter-labels .l-neg { color: var(--neg); }
  .meter-labels .l-pos { color: var(--pos); }
  .track {
    position: relative; height: 12px; border-radius: 999px;
    background: linear-gradient(90deg, var(--neg), var(--neu) 50%, var(--pos));
  }
  .thumb {
    position: absolute; top: 50%; width: 24px; height: 24px; border-radius: 50%;
    background: var(--surface); border: 4px solid var(--ink);
    transform: translate(-50%, -50%); left: 50%;
    transition: left .7s cubic-bezier(.2,.8,.2,1);
  }
  .meter-note { margin-top: 10px; font-size: .9rem; color: var(--ink-soft); }
  .meter-note strong { color: var(--ink); }

  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 22px; }
  .stat { border-radius: 14px; padding: 14px 16px; }
  .stat b { display: block; font-size: 1.6rem; letter-spacing: -.02em; line-height: 1.2; }
  .stat small { font-weight: 600; }
  .stat.pos { background: var(--pos-bg); color: var(--pos); }
  .stat.neg { background: var(--neg-bg); color: var(--neg); }

  .words { margin-top: 24px; }
  .words h3 { margin: 0 0 10px; font-size: .98rem; }
  .words .group { margin-bottom: 14px; }
  .words .group p { margin: 0 0 6px; font-size: .85rem; color: var(--ink-soft); font-weight: 600; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; }
  .tag { padding: 4px 11px; border-radius: 999px; font-size: .85rem; font-weight: 700; }
  .tag.pos { background: var(--pos-bg); color: var(--pos); }
  .tag.neg { background: var(--neg-bg); color: var(--neg); }

  footer { margin-top: 36px; text-align: center; font-size: .82rem; color: var(--ink-soft); }

  @media (max-width: 520px) {
    .card, .result-card { padding: 18px; }
    .split { grid-template-columns: 1fr; }
    .actions { flex-direction: column-reverse; }
    .verdict .emoji { width: 54px; height: 54px; font-size: 1.8rem; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
  }
  .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand"><span class="brand-mark" aria-hidden="true">💬</span> Review Analyzer</div>
    <button class="theme-btn" id="themeBtn" type="button" aria-label="Switch between light and dark theme">
      <span id="themeIcon" aria-hidden="true">🌙</span><span id="themeText">Dark</span>
    </button>
  </header>

  <main>
    <h1>Is this review happy or unhappy?</h1>
    <p class="lead">Paste any customer review below. You'll get a plain-English verdict, how sure we are, and the words that shaped it.</p>

    <section class="card">
      <label class="field-label" for="review">Your review</label>
      <textarea id="review" maxlength="__MAX_CHARS__" placeholder="Example: The delivery was quick and the quality is better than I expected."></textarea>
      <div class="row">
        <span class="count" id="count">0 / __MAX_CHARS__</span>
      </div>

      <div class="samples">
        <span>Try an example:</span>
        <button type="button" class="chip-btn" data-sample="I love this phone. The camera is amazing, the screen is beautiful and it works perfectly. Highly recommend!">Happy customer</button>
        <button type="button" class="chip-btn" data-sample="Worst purchase ever. It stopped working after two days, the quality is poor and customer service was rude. Total waste of money.">Unhappy customer</button>
        <button type="button" class="chip-btn" data-sample="The screen looks nice but the battery life is poor and it stopped working after two weeks.">Good and bad</button>
      </div>

      <div class="actions">
        <button class="btn btn-ghost" id="clearBtn" type="button">Clear</button>
        <button class="btn btn-primary" id="analyzeBtn" type="button">Analyze review</button>
      </div>
      <div class="error" id="error" role="alert" hidden></div>
    </section>

    <section id="result" aria-live="polite"></section>
  </main>

  <footer>Results come from a machine-learning model and may not catch sarcasm or very short texts.</footer>
</div>

<script>
(function () {
  var MAX = __MAX_CHARS__;
  var $ = function (id) { return document.getElementById(id); };
  var review = $("review"), count = $("count"), btn = $("analyzeBtn"), errBox = $("error"), result = $("result");

  /* ---------- Theme ---------- */
  var root = document.documentElement;
  function currentTheme() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function paintToggle() {
    var dark = currentTheme() === "dark";
    $("themeIcon").textContent = dark ? "☀️" : "🌙";
    $("themeText").textContent = dark ? "Light" : "Dark";
  }
  $("themeBtn").addEventListener("click", function () {
    var next = currentTheme() === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch (e) {}
    paintToggle();
  });
  paintToggle();

  /* ---------- Input helpers ---------- */
  function updateCount() {
    var n = review.value.length;
    count.textContent = n + " / " + MAX;
    count.classList.toggle("warn", n >= MAX);
  }
  review.addEventListener("input", updateCount);
  review.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze();
  });

  document.querySelectorAll("[data-sample]").forEach(function (b) {
    b.addEventListener("click", function () {
      review.value = b.getAttribute("data-sample");
      updateCount();
      analyze();
    });
  });
  $("clearBtn").addEventListener("click", function () {
    review.value = ""; updateCount(); result.innerHTML = ""; showError(""); review.focus();
  });

  function showError(msg) {
    errBox.textContent = msg;
    errBox.hidden = !msg;
  }

  function esc(s) {
    var d = document.createElement("div");
    d.textContent = s;
    return d.innerHTML;
  }

  /* ---------- Render result ---------- */
  function tags(list, cls) {
    return list.map(function (w) { return '<span class="tag ' + cls + '">' + esc(w) + '</span>'; }).join("");
  }

  function render(d) {
    var thumbPos = Math.min(97, Math.max(3, d.positive_pct));
    var words = "";
    if (d.positive_words.length || d.negative_words.length) {
      words = '<div class="words"><h3>Words that shaped this result</h3>' +
        (d.positive_words.length ? '<div class="group"><p>Sounded positive</p><div class="tags">' + tags(d.positive_words, "pos") + '</div></div>' : "") +
        (d.negative_words.length ? '<div class="group"><p>Sounded negative</p><div class="tags">' + tags(d.negative_words, "neg") + '</div></div>' : "") +
        '</div>';
    }

    result.innerHTML =
      '<div class="result-card tone-' + d.tone + '">' +
        '<div class="verdict">' +
          '<div class="emoji" aria-hidden="true">' + d.emoji + '</div>' +
          '<div><h2>' + esc(d.verdict) + '</h2><p>' + esc(d.summary) + '</p></div>' +
        '</div>' +
        '<div class="meter">' +
          '<div class="meter-labels"><span class="l-neg">Negative</span><span class="l-pos">Positive</span></div>' +
          '<div class="track" role="img" aria-label="Sentiment meter: ' + d.positive_pct + ' percent positive"><div class="thumb" id="thumb"></div></div>' +
          '<div class="meter-note"><strong>' + esc(d.confidence_label) + '</strong> &middot; the marker shows where this review sits between negative and positive</div>' +
        '</div>' +
        '<div class="split">' +
          '<div class="stat pos"><b>' + d.positive_pct + '%</b><small>positive score</small></div>' +
          '<div class="stat neg"><b>' + d.negative_pct + '%</b><small>negative score</small></div>' +
        '</div>' + words +
      '</div>';

    // animate marker from the centre
    requestAnimationFrame(function () {
      requestAnimationFrame(function () { $("thumb").style.left = thumbPos + "%"; });
    });
    result.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
  }

  /* ---------- Call the API ---------- */
  function analyze() {
    var text = review.value.trim();
    showError("");
    if (!text) { showError("Please write or paste a review first."); review.focus(); return; }

    btn.disabled = true; btn.textContent = "Analyzing…";
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review: text })
    })
    .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, body: j }; }); })
    .then(function (res) {
      if (!res.ok) { result.innerHTML = ""; showError(res.body.error || "Something went wrong. Please try again."); return; }
      render(res.body);
    })
    .catch(function () { showError("Couldn't reach the server. Check your connection and try again."); })
    .finally(function () { btn.disabled = false; btn.textContent = "Analyze review"; });
  }
  btn.addEventListener("click", analyze);
})();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return Response(INDEX_HTML.replace("__MAX_CHARS__", str(MAX_CHARS)), mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = clean_text(str(data.get("review", "")))

    if not text:
        return jsonify(error="Please write or paste a review first."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"That review is too long. Please keep it under {MAX_CHARS} characters."), 400

    try:
        return jsonify(analyse(text))
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Something went wrong while analysing the review. Please try again."), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
