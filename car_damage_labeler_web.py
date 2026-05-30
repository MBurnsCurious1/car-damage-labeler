"""
Car Damage Labeler — Flask web app.
Deploy to Render (render.com) for hosted access from any device.

Local dev:
    set ANTHROPIC_API_KEY=sk-ant-...
    py -3 car_damage_labeler_web.py

Requirements:
    pip install anthropic flask pillow gunicorn
"""

import anthropic
import base64
import json
import os
import re
import socket
import uuid
from datetime import datetime
from io import BytesIO

from flask import (
    Flask, redirect, render_template_string, request,
    send_file, url_for
)
from PIL import Image

# ── config ────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))

# In-memory store: token → {original_name, image_bytes, ext, filename, description}
pending: dict = {}

SYSTEM_PROMPT = (
    "You are an automotive damage assessment assistant. "
    "When shown a photo of a vehicle, respond with a JSON object containing exactly two fields:\n\n"
    "1. \"filename\": A concise 3-8 word slug for the file name. Use only lowercase letters, "
    "digits, spaces, and hyphens. Focus on location and damage type. "
    "Examples: 'front bumper crack and scratches', 'driver door deep dent'.\n\n"
    "2. \"description\": A thorough 2-4 sentence assessment of the visible damage. "
    "Cover: exact location on the vehicle, damage type (dent, scratch, crack, scrape, "
    "shatter, crumple, etc.), approximate severity (minor, moderate, severe), "
    "affected components, and any secondary damage visible. "
    "Write in clear, professional language suitable for an insurance report.\n\n"
    "Respond with ONLY the raw JSON object — no markdown, no code fences, no extra text."
)

# ── helpers ───────────────────────────────────────────────────────────────────

def to_stem(text: str) -> str:
    s = text.upper()
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r" +", " ", s)
    return s.strip()[:80].rstrip() or "CAR DAMAGE"


def prepare_image(image_bytes: bytes, max_bytes: int = 4 * 1024 * 1024) -> tuple:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((1568, 1568), Image.LANCZOS)
    quality = 90
    while quality >= 50:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            break
        quality -= 10
    return base64.standard_b64encode(data).decode("utf-8"), "image/jpeg"


def analyse(image_bytes: bytes) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    image_b64, media_type = prepare_image(image_bytes)
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=256,
        system=[{"type": "text", "text": SYSTEM_PROMPT,
                 "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
             "media_type": media_type, "data": image_b64}},
            {"type": "text", "text": "Assess the car damage in this photo."},
        ]}],
    )
    raw = response.content[0].text.strip()
    try:
        data = json.loads(raw)
        return {
            "filename": str(data.get("filename", "car damage")),
            "description": str(data.get("description", raw)),
        }
    except (json.JSONDecodeError, KeyError):
        return {"filename": raw, "description": raw}


def thumb_b64(image_bytes: bytes) -> str:
    """Return a base64 JPEG thumbnail for inline display."""
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((700, 700), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

# ── HTML ──────────────────────────────────────────────────────────────────────

COMMON_CSS = """
:root {
  --bg:      #1e1e2e;
  --surface: #2a2a3e;
  --surf2:   #313150;
  --accent:  #4ade80;
  --fg:      #e2e8f0;
  --fg2:     #94a3b8;
  --border:  #3d3d5c;
  --red:     #f87171;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
  background: var(--bg); color: var(--fg);
  min-height: 100vh; padding: 0;
}
a { color: var(--accent); text-decoration: none; }
.card {
  background: var(--surface); border-radius: 14px;
  max-width: 700px; margin: 40px auto; overflow: hidden;
  box-shadow: 0 8px 32px rgba(0,0,0,.4);
}
.card-header {
  background: var(--surf2); padding: 22px 28px;
  border-bottom: 1px solid var(--border);
}
.card-header h1 { font-size: 1.25rem; font-weight: 700; }
.card-header p  { font-size: .85rem; color: var(--fg2); margin-top: 4px; }
.card-body { padding: 28px; }
label { display: block; font-size: .8rem; font-weight: 600;
        color: var(--fg2); margin-bottom: 6px; letter-spacing: .05em; }
input[type=text] {
  width: 100%; padding: 11px 14px; background: var(--surf2);
  border: none; border-bottom: 2px solid var(--accent);
  color: var(--fg); font-size: 1rem; font-family: "Consolas", monospace;
  border-radius: 6px 6px 0 0; outline: none;
}
input[type=text]:focus { background: #3a3a56; }
.file-drop {
  border: 2px dashed var(--border); border-radius: 10px;
  padding: 40px 20px; text-align: center; cursor: pointer;
  transition: border-color .2s, background .2s;
}
.file-drop:hover { border-color: var(--accent); background: var(--surf2); }
.file-drop input { display: none; }
.file-drop svg { display: block; margin: 0 auto 12px; opacity: .5; }
.file-drop p { color: var(--fg2); font-size: .95rem; }
.file-drop span { color: var(--accent); font-weight: 600; }
.btn {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 11px 22px; border: none; border-radius: 8px;
  font-size: .95rem; font-weight: 600; cursor: pointer;
  transition: background .15s, transform .1s; text-decoration: none;
}
.btn:active { transform: scale(.97); }
.btn-primary { background: var(--accent); color: #0f172a; }
.btn-primary:hover { background: #86efac; }
.btn-secondary { background: var(--surf2); color: var(--fg); }
.btn-secondary:hover { background: var(--border); }
.btn-row { display: flex; gap: 12px; margin-top: 28px; flex-wrap: wrap; }
.alert { border-radius: 8px; padding: 14px 18px; margin-bottom: 20px;
         font-size: .9rem; }
.alert-success { background: #14532d; color: #86efac; }
.alert-error   { background: #450a0a; color: #fca5a5; }
.thumb { width: 100%; border-radius: 8px; margin-bottom: 22px;
         display: block; }
.description-box {
  background: var(--surf2); border-radius: 8px;
  padding: 14px 16px; margin-bottom: 22px;
  line-height: 1.65; font-size: .95rem; color: var(--fg);
}
.preview-text { font-size: .8rem; color: var(--fg2); margin-top: 6px;
                font-family: "Consolas", monospace; }
.spinner-wrap { text-align: center; padding: 60px 20px; }
.spinner {
  width: 44px; height: 44px; border: 4px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%;
  animation: spin .8s linear infinite; margin: 0 auto 16px;
}
@keyframes spin { to { transform: rotate(360deg); } }
"""

UPLOAD_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Car Damage Labeler</title>
<style>""" + COMMON_CSS + """</style>
</head><body>
<div class="card">
  <div class="card-header">
    <h1>🚗 Car Damage Labeler</h1>
    <p>AI-powered photo labeling for insurance assessments</p>
  </div>
  <div class="card-body">
    {% if message %}<div class="alert alert-success">{{ message }}</div>{% endif %}
    {% if error   %}<div class="alert alert-error">{{ error }}</div>{% endif %}

    <form id="uploadForm" method="post" action="/analyze" enctype="multipart/form-data">
      <label>UPLOAD PHOTO</label>
      <div class="file-drop" onclick="document.getElementById('photo').click()">
        <svg width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.5"
             viewBox="0 0 24 24"><path d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25
             0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/></svg>
        <p><span>Click to choose</span> or drag &amp; drop</p>
        <p style="font-size:.8rem;margin-top:6px">JPEG or PNG</p>
        <input type="file" id="photo" name="photo"
               accept="image/jpeg,image/png" capture="environment" required>
      </div>
      <div class="btn-row">
        <button class="btn btn-primary" type="submit" id="submitBtn">
          Analyse with AI →
        </button>
      </div>
    </form>
  </div>
</div>

<script>
const drop = document.querySelector('.file-drop');
const input = document.getElementById('photo');
const form  = document.getElementById('uploadForm');
const btn   = document.getElementById('submitBtn');

drop.addEventListener('dragover', e => { e.preventDefault(); drop.style.borderColor='var(--accent)'; });
drop.addEventListener('dragleave', () => { drop.style.borderColor=''; });
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.style.borderColor='';
  if (e.dataTransfer.files[0]) { input.files = e.dataTransfer.files; }
});
input.addEventListener('change', () => {
  if (input.files[0]) drop.querySelector('p').innerHTML =
    '<span>' + input.files[0].name + '</span>';
});
form.addEventListener('submit', () => {
  btn.textContent = 'Analysing…'; btn.disabled = true;
});
</script>
</body></html>
"""

REVIEW_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Label — Car Damage Labeler</title>
<style>""" + COMMON_CSS + """</style>
</head><body>
<div class="card">
  <div class="card-header">
    <h1>Review Label</h1>
    <p>Edit the filename if needed, then download the renamed photo.</p>
  </div>
  <div class="card-body">
    <img class="thumb" src="data:image/jpeg;base64,{{ thumb }}" alt="Car damage photo">

    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
      <label style="margin-bottom:0">DAMAGE DESCRIPTION</label>
      <button type="button" id="copyBtn" onclick="copyDesc()"
              style="background:var(--surf2);color:var(--fg2);border:1px solid var(--border);
                     border-radius:6px;padding:4px 12px;font-size:.78rem;cursor:pointer;">
        Copy
      </button>
    </div>
    <div class="description-box" id="descBox">{{ description }}</div>

    <form method="post" action="/confirm/{{ token }}">
      <label>FILENAME</label>
      <input type="text" id="stem" name="stem" value="{{ stem }}"
             oninput="updatePreview()" autocomplete="off">
      <div class="preview-text" id="preview">→ {{ stem }}{{ ext }}</div>

      <div class="btn-row">
        <button class="btn btn-primary" type="submit">↓ Download Renamed File</button>
        <a class="btn btn-secondary" href="/skip/{{ token }}">✕ Skip</a>
      </div>
    </form>
  </div>
</div>

<script>
function copyDesc() {
  var text = document.getElementById('descBox').textContent.trim();
  navigator.clipboard.writeText(text).then(function() {
    var btn = document.getElementById('copyBtn');
    btn.textContent = 'Copied!';
    btn.style.color = 'var(--accent)';
    setTimeout(function() { btn.textContent = 'Copy'; btn.style.color = ''; }, 2000);
  });
}
function updatePreview() {
  var raw = document.getElementById('stem').value;
  var s = raw.toUpperCase().replace(/[^A-Z0-9 ]/g,' ').replace(/ +/g,' ').trim().slice(0,80) || 'CAR DAMAGE';
  document.getElementById('preview').textContent = '→ ' + s + '{{ ext }}';
}
</script>
</body></html>
"""

# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(UPLOAD_HTML,
                                  message=request.args.get("message", ""),
                                  error=request.args.get("error", ""))


@app.route("/analyze", methods=["POST"])
def analyze():
    photo = request.files.get("photo")
    if not photo or photo.filename == "":
        return redirect(url_for("index", error="No file selected."))

    ext = os.path.splitext(photo.filename)[1].lower() or ".jpg"
    image_bytes = photo.read()

    try:
        result = analyse(image_bytes)
    except anthropic.AuthenticationError:
        return redirect(url_for("index",
                                error="Invalid API key. Set ANTHROPIC_API_KEY on your server."))
    except anthropic.BadRequestError as exc:
        return redirect(url_for("index", error=f"Image error: {exc}"))
    except Exception as exc:
        return redirect(url_for("index", error=str(exc)))

    token = uuid.uuid4().hex
    pending[token] = {
        "original_name": photo.filename,
        "image_bytes":   image_bytes,
        "ext":           ext,
        "filename":      result["filename"],
        "description":   result["description"],
    }
    return redirect(url_for("review", token=token))


@app.route("/review/<token>")
def review(token):
    entry = pending.get(token)
    if not entry:
        return redirect(url_for("index", error="Session expired — please upload again."))
    return render_template_string(
        REVIEW_HTML,
        token=token,
        thumb=thumb_b64(entry["image_bytes"]),
        description=entry["description"],
        stem=to_stem(entry["filename"]),
        ext=entry["ext"],
    )


@app.route("/confirm/<token>", methods=["POST"])
def confirm(token):
    entry = pending.get(token)
    if not entry:
        return redirect(url_for("index", error="Session expired — please upload again."))

    stem = to_stem(request.form.get("stem", ""))
    new_name = f"{stem}{entry['ext']}"

    buf = BytesIO(entry["image_bytes"])
    buf.seek(0)
    pending.pop(token, None)

    return send_file(
        buf,
        as_attachment=True,
        download_name=new_name,
        mimetype="image/jpeg",
    )


@app.route("/skip/<token>")
def skip(token):
    pending.pop(token, None)
    return redirect(url_for("index", message="Photo skipped."))


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ip = local_ip()
    print("=" * 52)
    print("  Car Damage Labeler — Web App")
    print(f"  Local:   http://localhost:5000")
    print(f"  Network: http://{ip}:5000")
    print("=" * 52)
    app.run(host="0.0.0.0", port=5000, debug=False)
