"""Web-based online inference service for Mapping Networks.

Start it, open the printed URL, then either **upload** a digit image or **draw**
one on the pad, and the served model returns its prediction. The frontend does
all image decoding/resizing in-browser via HTML canvas and sends the server 784
grayscale floats; the server only normalizes (MNIST mean/std) and runs the
frozen target whose weights were generated once by the Mapping Network. No web
framework or image library is used — Python's stdlib ``http.server`` only, in
keeping with the project's torch-only footprint.

Usage
-----
    python scripts/serve.py                                   # default compact ckpt
    python scripts/serve.py --checkpoint checkpoints/mnist_cnn2_full.pt
    python scripts/serve.py --host 0.0.0.0 --port 8000 --device cpu

Endpoints
---------
    GET  /         -> the demo page (upload + draw pad)
    GET  /health   -> JSON model metadata
    POST /predict  -> {"pixels":[784 floats in 0..1]} -> {prediction, confidence, probabilities}
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapnet.checkpoint import MappingInference
from mapnet.data import _MNIST_MEAN, _MNIST_STD

# Populated in main(); shared read-only by all request threads. Inference itself
# is serialized with _LOCK since there is a single model instance.
INFER: MappingInference = None
_LOCK = threading.Lock()

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mapping Networks — digit recognition</title>
<style>
  :root { --bg:#0f1117; --panel:#1a1d27; --ink:#e6e8ee; --muted:#8b90a0;
          --accent:#5b8cff; --good:#39d98a; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:system-ui,Segoe UI,Roboto,sans-serif;
         background:var(--bg); color:var(--ink); }
  .wrap { max-width:860px; margin:0 auto; padding:24px 16px 60px; }
  h1 { font-size:20px; font-weight:650; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:680px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid #262a37; border-radius:12px;
          padding:16px; }
  .card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.06em;
             color:var(--muted); margin:0 0 12px; }
  #pad { background:#000; border-radius:8px; touch-action:none; cursor:crosshair;
         width:100%; max-width:280px; aspect-ratio:1/1; display:block; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:12px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px;
           padding:9px 14px; font-size:14px; cursor:pointer; }
  button.ghost { background:#2a2f3d; }
  button:active { transform:translateY(1px); }
  label.file { display:inline-block; background:#2a2f3d; border-radius:8px;
               padding:9px 14px; cursor:pointer; font-size:14px; }
  input[type=file]{ display:none; }
  .chk { color:var(--muted); font-size:13px; user-select:none; }
  .result { display:flex; gap:18px; align-items:center; }
  .digit { font-size:72px; font-weight:750; line-height:1; min-width:1.2em;
           text-align:center; color:var(--good); }
  .digit.idle { color:#3a3f4d; }
  .conf { color:var(--muted); font-size:13px; margin-top:6px; }
  .bars { flex:1; display:grid; grid-template-columns:14px 1fr 44px; gap:4px 8px;
          align-items:center; font-size:12px; color:var(--muted); }
  .bar { height:10px; background:#2a2f3d; border-radius:5px; overflow:hidden; }
  .bar > i { display:block; height:100%; width:0; background:var(--accent);
             transition:width .15s ease; }
  .bars .top > i { background:var(--good); }
  .previews { display:flex; gap:14px; align-items:center; margin-top:14px; }
  .previews canvas { image-rendering:pixelated; width:84px; height:84px;
                     background:#000; border:1px solid #262a37; border-radius:6px; }
  .tag { color:var(--muted); font-size:11px; text-align:center; margin-top:4px; }
  .foot { color:var(--muted); font-size:12px; margin-top:22px; }
  code { background:#262a37; padding:1px 5px; border-radius:4px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Mapping Networks — handwritten digit recognition</h1>
  <div class="sub" id="meta">loading model…</div>

  <div class="grid">
    <div class="card">
      <h2>Draw a digit</h2>
      <canvas id="pad" width="280" height="280"></canvas>
      <div class="row">
        <button id="clear" class="ghost">Clear</button>
        <span class="chk">white stroke on black — like MNIST</span>
      </div>
    </div>

    <div class="card">
      <h2>…or upload an image</h2>
      <div class="row">
        <label class="file">Choose image<input type="file" id="file" accept="image/*"></label>
        <label class="chk"><input type="checkbox" id="invert" checked> invert (dark digit on light bg)</label>
      </div>
      <div class="previews">
        <div><canvas id="prev" width="28" height="28"></canvas><div class="tag">model sees</div></div>
        <div class="result" style="flex:1">
          <div>
            <div id="digit" class="digit idle">–</div>
            <div id="conf" class="conf">draw or upload to classify</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <h2>Class probabilities</h2>
    <div class="bars" id="bars"></div>
  </div>

  <div class="foot">
    Preprocessing (resize→grayscale→invert) runs in your browser; the server
    receives 784 pixels, normalizes with MNIST mean/std, and runs the frozen
    target whose weights the Mapping Network generated once. POST JSON to
    <code>/predict</code> to use it programmatically.
  </div>
</div>

<script>
const pad = document.getElementById('pad');
const pctx = pad.getContext('2d');
const prev = document.getElementById('prev');
const prevCtx = prev.getContext('2d');
const bars = document.getElementById('bars');
const digitEl = document.getElementById('digit');
const confEl = document.getElementById('conf');
const invertEl = document.getElementById('invert');

// offscreen 28x28 used to extract the exact pixels the model sees
const small = document.createElement('canvas'); small.width = 28; small.height = 28;
const sctx = small.getContext('2d', { willReadFrequently: true });

function resetPad(){ pctx.fillStyle = '#000'; pctx.fillRect(0,0,pad.width,pad.height); }
resetPad();

// build the 10 probability bars
const barFills = [];
for (let i=0;i<10;i++){
  const lab = document.createElement('div'); lab.textContent = i;
  const barWrap = document.createElement('div'); barWrap.className='bar';
  const fill = document.createElement('i'); barWrap.appendChild(fill);
  const val = document.createElement('div'); val.textContent='0%'; val.id='v'+i;
  bars.appendChild(lab); bars.appendChild(barWrap); bars.appendChild(val);
  barFills.push({row:[lab,barWrap,val], fill, val});
}

// ---- drawing ----
let drawing=false, lastX=0, lastY=0;
function pos(e){
  const r = pad.getBoundingClientRect();
  const t = e.touches ? e.touches[0] : e;
  return { x:(t.clientX-r.left)*pad.width/r.width,
           y:(t.clientY-r.top)*pad.height/r.height };
}
function start(e){ drawing=true; const p=pos(e); lastX=p.x; lastY=p.y; e.preventDefault(); }
function move(e){
  if(!drawing) return;
  const p=pos(e);
  pctx.strokeStyle='#fff'; pctx.lineWidth=22; pctx.lineCap='round'; pctx.lineJoin='round';
  pctx.beginPath(); pctx.moveTo(lastX,lastY); pctx.lineTo(p.x,p.y); pctx.stroke();
  lastX=p.x; lastY=p.y; e.preventDefault();
  scheduleFromPad();
}
function end(){ if(drawing){ drawing=false; scheduleFromPad(); } }
pad.addEventListener('mousedown',start); pad.addEventListener('mousemove',move);
window.addEventListener('mouseup',end);
pad.addEventListener('touchstart',start); pad.addEventListener('touchmove',move);
pad.addEventListener('touchend',end);
document.getElementById('clear').onclick=()=>{ resetPad(); idle(); };

// ---- upload ----
document.getElementById('file').onchange=(ev)=>{
  const f = ev.target.files[0]; if(!f) return;
  const img = new Image();
  img.onload = ()=>{
    // draw onto pad (fit, letterbox on black) so the preview shows the source
    resetPad();
    const s = Math.min(pad.width/img.width, pad.height/img.height);
    const w = img.width*s, h = img.height*s;
    pctx.drawImage(img, (pad.width-w)/2, (pad.height-h)/2, w, h);
    classifyFromPad(invertEl.checked);
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(f);
};
invertEl.onchange=()=>classifyFromPad(invertEl.checked);

// ---- pipeline ----
let timer=null;
function scheduleFromPad(){ clearTimeout(timer);
  timer=setTimeout(()=>classifyFromPad(false), 250); }  // drawing: no invert

function extractPixels(doInvert){
  sctx.fillStyle='#000'; sctx.fillRect(0,0,28,28);
  sctx.drawImage(pad,0,0,28,28);
  const d = sctx.getImageData(0,0,28,28).data;
  const px = new Float32Array(784);
  const show = prevCtx.createImageData(28,28);
  for(let i=0;i<784;i++){
    // luminance -> [0,1]
    let g = (0.299*d[i*4] + 0.587*d[i*4+1] + 0.114*d[i*4+2])/255;
    if(doInvert) g = 1-g;
    px[i]=g;
    const v = Math.round(g*255);
    show.data[i*4]=v; show.data[i*4+1]=v; show.data[i*4+2]=v; show.data[i*4+3]=255;
  }
  prevCtx.putImageData(show,0,0);
  return px;
}

async function classifyFromPad(doInvert){
  const px = extractPixels(doInvert);
  // skip empty canvas
  let s=0; for(let i=0;i<px.length;i++) s+=px[i];
  if(s < 1e-3){ idle(); return; }
  try{
    const r = await fetch('/predict', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({pixels: Array.from(px)})});
    if(!r.ok){ throw new Error('HTTP '+r.status); }
    render(await r.json());
  }catch(err){ confEl.textContent = 'error: '+err.message; }
}

function idle(){
  digitEl.textContent='–'; digitEl.className='digit idle';
  confEl.textContent='draw or upload to classify';
  barFills.forEach(b=>{ b.fill.style.width='0'; b.val.textContent='0%';
                        b.row.forEach(e=>e.classList.remove('top')); });
  prevCtx.clearRect(0,0,28,28);
}

function render(res){
  digitEl.textContent = res.prediction;
  digitEl.className = 'digit';
  confEl.textContent = 'confidence ' + (res.confidence*100).toFixed(1) + '%';
  const probs = res.probabilities;
  let top=0; for(let i=1;i<10;i++) if(probs[i]>probs[top]) top=i;
  barFills.forEach((b,i)=>{
    b.fill.style.width = (probs[i]*100).toFixed(1)+'%';
    b.val.textContent = (probs[i]*100).toFixed(0)+'%';
    b.row.forEach(e=> e.classList.toggle('top', i===top));
  });
}

fetch('/health').then(r=>r.json()).then(m=>{
  document.getElementById('meta').textContent =
    `${m.target.toUpperCase()} · latent ${m.latent_dim} · ${m.device}` +
    (m.test_acc!=null ? ` · stored acc ${(m.test_acc*100).toFixed(1)}%` : '');
}).catch(()=>{ document.getElementById('meta').textContent='model loaded'; });
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/health":
            m = INFER.meta
            self._send(200, json.dumps({
                "status": "ok",
                "target": m.get("target"),
                "latent_dim": m.get("latent_dim"),
                "seed": m.get("seed"),
                "format": m.get("format"),
                "device": INFER.device,
                "test_acc": m.get("test_acc"),
            }))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/predict":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            pixels = payload.get("pixels")
            if not isinstance(pixels, list) or len(pixels) != 784:
                self._send(400, json.dumps(
                    {"error": "expected 'pixels': list of 784 floats in [0,1]"}))
                return
            result = predict(pixels)
            self._send(200, json.dumps(result))
        except (ValueError, json.JSONDecodeError) as e:
            self._send(400, json.dumps({"error": f"bad request: {e}"}))
        except Exception as e:  # pragma: no cover - defensive
            self._send(500, json.dumps({"error": f"inference failed: {e}"}))


def predict(pixels) -> dict:
    """Normalize 784 raw pixels (0..1) and run inference. Returns a JSON dict.

    Mirrors ``MNISTArrays.__getitem__``: ``(x - mean) / std`` with the MNIST
    constants, reshaped to (1,1,28,28). Inference is serialized by ``_LOCK``
    since a single shared model instance backs all request threads.
    """
    x = torch.tensor(pixels, dtype=torch.float32).reshape(1, 1, 28, 28)
    x = (x - _MNIST_MEAN) / _MNIST_STD
    with _LOCK:
        proba = INFER.predict_proba(x)[0]
    pred = int(proba.argmax().item())
    return {
        "prediction": pred,
        "confidence": float(proba[pred].item()),
        "probabilities": [float(p) for p in proba.tolist()],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mnist_cnn2_compact.pt")
    ap.add_argument("--host", default="127.0.0.1")
    # honor $PORT when set (e.g. launched by tooling that assigns a port)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    global INFER
    if not os.path.exists(args.checkpoint):
        sys.exit(f"checkpoint not found: {args.checkpoint}\n"
                 f"train one first, e.g.:\n"
                 f"  python scripts/run_mnist.py --latent-dim 2048 --epochs 3")

    print(f"loading {args.checkpoint} on {args.device} ...")
    INFER = MappingInference.from_checkpoint(args.checkpoint, device=args.device)
    m = INFER.meta
    acc = f", stored acc {m['test_acc']*100:.1f}%" if m.get("test_acc") is not None else ""
    print(f"  {m['target']} · latent {m['latent_dim']} · format {m['format']}{acc}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"serving at {url}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
