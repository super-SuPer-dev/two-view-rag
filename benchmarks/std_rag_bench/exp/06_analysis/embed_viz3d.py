"""ภาพประกอบ (ดูเฉยๆ ไม่ใช่ผลทดลอง): PCA 3 มิติหมุนได้ของ naive / late / N2 — เอกสารและคำถามชุดเดียวกับ embed_viz.py [R59]

ผล: figs/embviz_3d.html (ไฟล์เดียว เปิดแบบ offline ได้)
ใช้ (จาก std_rag_bench/, ต้องรัน embed_viz.py encode มาก่อน): ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/embed_viz3d.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import embed_viz as ev  # noqa: E402

PAGE = r"""<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>chunk ใน 3 มิติ: naive / late / N2</title>
<style>
:root { --bg:#ffffff; --panel:#f6f7f9; --fg:#16181d; --muted:#5b6270; --line:#c9ced8; --c6:#4d4d4d; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#111317; --panel:#1a1d23; --fg:#eceef2; --muted:#a7aebb; --line:#3a404b; --c6:#d0d0d0; } }
:root[data-theme="dark"] { --bg:#111317; --panel:#1a1d23; --fg:#eceef2; --muted:#a7aebb; --line:#3a404b; --c6:#d0d0d0; }
* { box-sizing: border-box; }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:15px/1.6 "Leelawadee UI", Tahoma, sans-serif; }
h1 { font-size:19px; margin:0 0 4px; }
p { margin:0 0 10px; color:var(--muted); }
.bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }
button { font:inherit; padding:4px 12px; border-radius:6px; border:1px solid var(--line); background:var(--panel); color:var(--fg); cursor:pointer; }
button[aria-pressed="true"] { border-color:var(--fg); font-weight:700; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:8px; }
.card b { display:block; }
.card span { color:var(--muted); font-size:13px; }
canvas { width:100%; aspect-ratio:1/1; display:block; touch-action:none; cursor:grab; }
#legend { display:flex; flex-wrap:wrap; gap:14px; margin-top:10px; }
#tip { min-height:3.4em; margin-top:8px; padding:8px 10px; border:1px dashed var(--line); border-radius:8px; }
</style>
</head>
<body>
<h1>chunk ของ 6 เอกสารใน PCA 3 มิติ</h1>
<p>ลากเพื่อหมุน (ทั้งสามช่องหมุนพร้อมกัน) · ล้อเมาส์เพื่อซูม · ชี้ที่จุดเพื่ออ่านข้อความ · สีและรูปจุด = เอกสาร · รูป 3 มิติยังเป็นภาพประมาณ ระยะที่เห็นไม่ใช่ระยะจริง</p>
<div class="bar">
  <span id="sets"></span>
  <button id="q" aria-pressed="false">แสดงคำถามและเฉลย</button>
  <button id="spin" aria-pressed="false">หมุนเอง</button>
  <button id="reset">มุมเริ่มต้น</button>
  <button id="theme">สลับธีมสว่าง / มืด</button>
</div>
<div class="grid" id="grid"></div>
<div id="legend"></div>
<div id="tip">ชี้ที่จุดเพื่ออ่านข้อความของ chunk</div>
<script>
const DATA = __DATA__;
const METHODS = ["naive", "late", "N2"];
const COL = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", null];
const SHAPE = ["circle", "square", "up", "diamond", "down", "plus"];
let cur = Object.keys(DATA)[0], yaw = 0.6, pitch = 0.35, zoom = 1, showQ = false, spin = false, hover = null;
const root = document.documentElement;
try { const t = localStorage.getItem("theme"); if (t) root.dataset.theme = t; } catch (e) {}
const css = n => getComputedStyle(root).getPropertyValue(n).trim();
const colour = d => COL[d] || css("--c6");

function shape(g, kind, x, y, r) {
  g.beginPath();
  if (kind === "circle") g.arc(x, y, r, 0, 7);
  else if (kind === "square") g.rect(x - r * .85, y - r * .85, r * 1.7, r * 1.7);
  else if (kind === "up") { g.moveTo(x, y - r * 1.2); g.lineTo(x + r * 1.1, y + r * .8); g.lineTo(x - r * 1.1, y + r * .8); g.closePath(); }
  else if (kind === "down") { g.moveTo(x, y + r * 1.2); g.lineTo(x + r * 1.1, y - r * .8); g.lineTo(x - r * 1.1, y - r * .8); g.closePath(); }
  else if (kind === "diamond") { g.moveTo(x, y - r * 1.3); g.lineTo(x + r * 1.1, y); g.lineTo(x, y + r * 1.3); g.lineTo(x - r * 1.1, y); g.closePath(); }
  else { const a = r * .45, b = r * 1.2; [[-a,-b],[a,-b],[a,-a],[b,-a],[b,a],[a,a],[a,b],[-a,b],[-a,a],[-b,a],[-b,-a],[-a,-a]].forEach((p, i) => i ? g.lineTo(x + p[0], y + p[1]) : g.moveTo(x + p[0], y + p[1])); g.closePath(); }
}

function project(p, size, half) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x = (p[0] * cy + p[2] * sy) / half, z0 = (-p[0] * sy + p[2] * cy) / half, y0 = p[1] / half;
  const y = y0 * cp - z0 * sp, z = y0 * sp + z0 * cp;
  const f = 3.2 / (3.2 - z), s = size * 0.36 * zoom * f;
  return [size / 2 + x * s, size / 2 - y * s, z, f];
}

const cards = {};
for (const m of METHODS) {
  const el = document.createElement("div"); el.className = "card";
  el.innerHTML = "<b></b><span></span><canvas aria-label='กราฟกระจาย 3 มิติ'></canvas>";
  document.getElementById("grid").appendChild(el);
  cards[m] = { title: el.querySelector("b"), sub: el.querySelector("span"), cv: el.querySelector("canvas"), pts: [] };
}

function draw() {
  const D = DATA[cur], ink = css("--fg"), line = css("--line"), muted = css("--muted");
  for (const m of METHODS) {
    const c = cards[m], cv = c.cv, size = cv.clientWidth, dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(size * dpr)) { cv.width = cv.height = Math.round(size * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, size, size);
    c.title.textContent = m;
    c.sub.textContent = "3 แกนเก็บความแปรผัน " + D.var[m] + "%" + (showQ ? " · อันดับจริงของเฉลย " + D.rank[m] + " จาก " + D.total.toLocaleString() : "");
    ["PC1", "PC2", "PC3"].forEach((n, i) => {
      const a = [0, 0, 0], b = [0, 0, 0]; a[i] = -D.half; b[i] = D.half;
      const A = project(a, size, D.half), B = project(b, size, D.half);
      g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
      g.fillStyle = muted; g.font = "12px sans-serif"; g.fillText(n, B[0] + 3, B[1]);
    });
    c.pts = D.points[m].map((p, i) => ({ i, s: project(p, size, D.half) })).sort((a, b) => a.s[2] - b.s[2]);
    for (const { i, s } of c.pts) {
      const d = D.doc[i], r = 3.6 * s[3] * Math.sqrt(zoom);
      g.globalAlpha = Math.max(.45, Math.min(1, .75 + s[2] * .3));
      g.fillStyle = colour(d); shape(g, SHAPE[d], s[0], s[1], r); g.fill();
      if (hover === i) { g.globalAlpha = 1; g.strokeStyle = ink; g.lineWidth = 2; g.beginPath(); g.arc(s[0], s[1], r + 5, 0, 7); g.stroke(); }
    }
    g.globalAlpha = 1;
    if (showQ) {
      D.gold.forEach(i => { const s = project(D.points[m][i], size, D.half); g.strokeStyle = ink; g.lineWidth = 2.5; g.beginPath(); g.arc(s[0], s[1], 11, 0, 7); g.stroke(); });
      const s = project(D.q[m], size, D.half); g.beginPath();
      for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + k * Math.PI / 5, r = k % 2 ? 5 : 12; g.lineTo(s[0] + r * Math.cos(a), s[1] + r * Math.sin(a)); }
      g.closePath(); g.fillStyle = "#F0E442"; g.fill(); g.strokeStyle = "#000"; g.lineWidth = 1.2; g.stroke();
    }
  }
}

function legend() {
  const L = document.getElementById("legend"); L.textContent = "";
  for (let d = 0; d < 6; d++) {
    const item = document.createElement("span"), cv = document.createElement("canvas");
    cv.width = cv.height = 16; cv.style.cssText = "width:16px;height:16px;display:inline-block;vertical-align:-3px;margin-right:4px;cursor:default";
    const g = cv.getContext("2d"); g.fillStyle = colour(d); shape(g, SHAPE[d], 8, 8, 5.5); g.fill();
    item.append(cv, "เอกสาร " + (d + 1)); L.appendChild(item);
  }
  const note = document.createElement("span"); note.textContent = "★ คำถาม · วงกลมเส้นหนา = chunk เฉลย (เมื่อเปิดแสดง)"; L.appendChild(note);
}

const sets = document.getElementById("sets");
Object.keys(DATA).forEach(name => {
  const b = document.createElement("button"); b.textContent = name; b.setAttribute("aria-pressed", name === cur);
  b.onclick = () => { cur = name; hover = null; [...sets.children].forEach(x => x.setAttribute("aria-pressed", x === b)); setTip(); draw(); };
  sets.appendChild(b); sets.append(" ");
});
function setTip() {
  const D = DATA[cur], t = document.getElementById("tip");
  t.textContent = hover === null ? (showQ ? "คำถาม: " + D.question : "ชี้ที่จุดเพื่ออ่านข้อความของ chunk") : "เอกสาร " + (D.doc[hover] + 1) + (D.gold.includes(hover) && showQ ? " (เฉลย)" : "") + ": " + (D.text[hover] || "(ข้อความว่าง)");
}
const toggle = (id, f) => { const b = document.getElementById(id); b.onclick = () => { b.setAttribute("aria-pressed", f()); setTip(); draw(); }; };
toggle("q", () => showQ = !showQ);
document.getElementById("spin").onclick = e => { spin = !spin; e.target.setAttribute("aria-pressed", spin); if (spin) tick(); };
function tick() { if (!spin) return; yaw += 0.006; draw(); requestAnimationFrame(tick); }
document.getElementById("reset").onclick = () => { yaw = 0.6; pitch = 0.35; zoom = 1; draw(); };
document.getElementById("theme").onclick = () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  legend(); draw();
};
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { legend(); draw(); });
for (const m of METHODS) {
  const cv = cards[m].cv; let last = null;
  cv.addEventListener("pointerdown", e => { last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointerup", () => last = null);
  cv.addEventListener("pointercancel", () => last = null);
  cv.addEventListener("pointermove", e => {
    if (last) { yaw += (e.clientX - last[0]) * 0.01; pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - last[1]) * 0.01)); last = [e.clientX, e.clientY]; draw(); return; }
    const box = cv.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
    let best = null, dist = 81;
    for (const { i, s } of cards[m].pts) { const d = (s[0] - x) ** 2 + (s[1] - y) ** 2; if (d <= dist) { best = i; dist = d; } }
    if (best !== hover) { hover = best; setTip(); draw(); }
  });
  cv.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(.5, Math.min(4, zoom * (e.deltaY < 0 ? 1.1 : 0.9))); draw(); }, { passive: false });
}
window.addEventListener("resize", draw);
legend(); setTip(); draw();
</script>
</body>
</html>
"""


def main():
    out = {}
    for name, tag in ev.SETS.items():
        texts, csp, labels, gold = ev.data(name)
        d = torch.load(ev.CACHE / f"{tag}.pt")
        late = torch.load(ev.CACHE / f"embviz_late_{tag}.pt")["late"]
        norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1).numpy()  # noqa: E731
        E = {"naive": norm(d["En"]), "late": norm(late), "N2": norm(d["E2"])}
        Q = norm(d["Q"])
        doc_of = np.repeat(np.arange(len(csp)), [len(s) for s in csp])
        docs = ev.pick_docs(csp)
        sub = np.where(np.isin(doc_of, docs))[0]
        lab = np.array(labels)
        qs = [i for i, g in enumerate(gold) if set(g) & set(lab[sub].tolist())]
        q = int(np.random.default_rng(0).choice(qs))  # ข้อเดียวกับรูป 2 มิติ
        if name == "NitiBench":
            qtext = ev.lx.NITI["questions"][q]["q"]
        else:
            import conteb_eval as ce
            ce.DATA = json.loads((ev.dq.DATA / "conteb.json").read_text(encoding="utf-8"))
            qtext = ce.build(name)[1][q]["query"]
        chunks = [texts[i][a:b] for i in docs for a, b in csp[i]]
        S = {"doc": [docs.index(int(x)) for x in doc_of[sub]], "total": int(len(lab)), "question": qtext,
             "text": [c.strip().replace("\n", " ")[:220] for c in chunks],
             "gold": [k for k, i in enumerate(sub) if lab[i] in set(gold[q])], "points": {}, "q": {}, "var": {}, "rank": {}}
        half = 0.0
        for m, Em in E.items():
            X = Em[sub]; mu = X.mean(0)
            _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
            P, pq = (X - mu) @ Vt[:3].T, (Q[q] - mu) @ Vt[:3].T
            S["points"][m], S["q"][m] = np.round(P, 4).tolist(), np.round(pq, 4).tolist()
            S["var"][m] = round(float(100 * (s[:3] ** 2).sum() / (s ** 2).sum()), 1)
            order = np.argsort(-(Em @ Q[q]), kind="stable")
            S["rank"][m] = int(1 + next(k for k, c in enumerate(order) if lab[c] in set(gold[q])))
            half = max(half, float(np.abs(P).max()))
        S["half"] = round(half, 4)
        out[name] = S
        print(name, "chunk", len(sub), "ความแปรผัน 3 แกน", S["var"], "อันดับ", S["rank"], flush=True)
    ev.FIG.mkdir(exist_ok=True)
    blob = json.dumps(out, ensure_ascii=False).replace("</", "<\\/")
    (ev.FIG / "embviz_3d.html").write_text(PAGE.replace("__DATA__", blob), encoding="utf-8")
    print("เขียน", ev.FIG / "embviz_3d.html")


if __name__ == "__main__":
    main()
