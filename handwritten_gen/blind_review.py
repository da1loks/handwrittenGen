"""Build a self-contained, two-model handwriting review from line trajectories."""

import argparse
import base64
import hashlib
import json
import math
import random
from pathlib import Path


def _drawing(paths):
    """Translate to the ink bounds without changing pen size or aspect ratio."""
    if not isinstance(paths, list) or not paths:
        raise ValueError("Expected a non-empty list of strokes")
    strokes = []
    for path in paths:
        if not isinstance(path, list) or not path:
            raise ValueError("Empty stroke")
        stroke = []
        for p in path:
            if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(
                type(v) in (float, int) and math.isfinite(v) for v in p
            ):
                raise ValueError("Expected finite [x, y] coordinates")
            stroke.append((round(1000 * p[0]), round(1000 * p[1])))
        strokes.append(stroke)
    xs, ys = zip(*(point for stroke in strokes for point in stroke))
    x0, y0 = min(xs), min(ys)
    commands = []
    for stroke in strokes:
        commands.append("M" + " ".join(f"{x-x0} {y-y0}" for x, y in stroke))
        if len(stroke) == 1:
            commands.append("h1")  # a tap with a round cap
    return max(xs) - x0, max(ys) - y0, "".join(commands)


def _prepare(data, seed):
    models, rows = data.get("models"), data.get("rows")
    if (not isinstance(models, list) or len(models) != 2
            or not all(isinstance(s, str) and s.strip() for s in models)
            or models[0].strip() == models[1].strip()):
        raise ValueError("Two distinct model names are required")
    if not isinstance(rows, list) or not rows:
        raise ValueError("No rows to review")
    rng = random.Random(seed)
    order = [0, 1] * (len(rows) // 2)
    if len(rows) % 2:
        order.append(rng.randrange(2))
    rng.shuffle(order)
    samples = []
    for i, (row, first) in enumerate(zip(rows, order, strict=True), 1):
        text, variants = row.get("text"), row.get("variants")
        if (not isinstance(text, str) or not text.strip()
                or not isinstance(variants, list) or len(variants) != 2):
            raise ValueError(f"Expected text and two variants in row {i}")
        pair = [_drawing(variants[first]), _drawing(variants[1 - first])]
        # One scale per pair. Center the two ink boxes independently.
        width = max(1000, pair[0][0], pair[1][0]) + 240
        height = max(1000, pair[0][1], pair[1][1]) + 240
        samples.append(dict(text=text, width=width, height=height, drawings=[
            dict(box=f"{(w-width)//2} {(h-height)//2} {width} {height}", path=d)
            for w, h, d in pair
        ]))
    # Keep names out of find-in-page and raw text previews. This is blinding
    # for the reviewer, not encryption. A local file necessarily has the key.
    key = json.dumps(dict(models=models, order=order), ensure_ascii=True)
    return dict(rows=samples, key=base64.b64encode(key.encode("ascii")).decode("ascii"))


def render(data, seed=20261219):
    payload = json.dumps(_prepare(data, seed), ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    storage_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return PAGE.replace("@@ID@@", storage_id).replace("@@DATA@@", payload)


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Слепое сравнение почерка</title>
<style>
* {box-sizing:border-box}
:root {color-scheme:light dark; --bg:#f4f4ef; --paper:#fffefa; --text:#192f34; --hint:#52656a;
       --line:#ccd6d2; --accent:#006956; --pale:#daeee6; --ink:#172e57; --dot:#d5dfe6}
@media(prefers-color-scheme:dark) {
  :root {--bg:#16191b; --paper:#202528; --text:#f2f4ef; --hint:#b3bfc1; --line:#424d51;
         --accent:#7fdcc1; --pale:#193d35; --ink:#edf5ff; --dot:#3a484d}
}
body {margin:0; color:var(--text); background:var(--bg); font:16px/1.45 system-ui,sans-serif}
main {max-width:980px; margin:auto; padding:clamp(12px,3vw,32px)}
h1,h2,p {margin:0}
h1 {font-size:clamp(23px,3.8vw,32px); letter-spacing:-.04em}
h2 {font-size:clamp(17px,2.4vw,21px); font-weight:550; overflow-wrap:anywhere; white-space:pre-wrap}
small,.hint {font-size:13px; color:var(--hint)}
.bar {display:flex; align-items:center; gap:8px; justify-content:space-between; flex-wrap:wrap}
progress {width:100%; display:block; height:7px; margin:14px 0 18px; border:0; border-radius:5px;
          accent-color:var(--accent); background:var(--line); overflow:hidden}
progress::-webkit-progress-bar {background:var(--line)}
progress::-webkit-progress-value {background:var(--accent)}
button,select {min-height:44px; cursor:pointer; padding:8px 14px; font:inherit; font-size:15px;
               color:inherit; border-radius:10px; border:1px solid var(--line); background:var(--paper)}
button {font-weight:550; touch-action:manipulation}
button:disabled {cursor:default; opacity:.5}
button[aria-pressed=true],#reveal {color:var(--bg); background:var(--accent); border-color:var(--accent); opacity:1}
button:enabled:hover,select:hover {border-color:var(--accent)}
:focus-visible {outline:3px solid var(--accent); outline-offset:3px}
.tools {display:flex; gap:5px; align-items:center}
.tools button {min-width:42px; min-height:40px; padding:5px 10px}
#zoom {min-width:62px; font-size:14px; font-variant-numeric:tabular-nums}
#prompt {padding:12px 0}
#sheet {overflow-x:auto; border:1px solid var(--line); border-radius:14px; background:var(--paper);
        overscroll-behavior-x:contain; scrollbar-color:var(--hint) var(--paper)}
#lines {width:100%}
.sample {padding:10px 0; background-image:radial-gradient(var(--dot) .85px,transparent 1px);
         background-size:18px 18px}
.sample+.sample {border-top:1px solid var(--line)}
.sample b {position:sticky; left:10px; display:inline-block; padding:2px 9px;
           background:var(--pale); color:var(--accent); border-radius:6px; font-size:13px; overflow-wrap:anywhere}
svg {display:block; width:100%; min-height:70px; color:var(--ink); margin:auto;
     fill:none; stroke:currentColor; stroke-width:34; stroke-linecap:round; stroke-linejoin:round}
#choices,#totals {display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin:14px 0}
#choices button {padding:9px 5px}
#totals div {background:var(--paper); padding:12px; border-radius:10px; font-size:14px; overflow-wrap:anywhere}
#totals strong {display:block; font-size:26px; font-variant-numeric:tabular-nums}
#ballot {margin-bottom:14px; font-size:13px; overflow-wrap:anywhere}
#votes {font:600 16px/1.5 monospace; letter-spacing:.08em; user-select:all; color:var(--accent)}
#actions {margin-top:16px}
footer {margin-top:16px; padding-top:14px; border-top:1px solid var(--line)}
#reset {border:0; background:none; color:var(--hint); font-size:13px; padding:6px}
@media(max-width:640px) {
  #choices,#totals {grid-template-columns:1fr 1fr}
  #actions button {flex:1}
  #reveal {flex-basis:100% !important}
  .sample {padding:7px 0}
  svg {min-height:60px}
  select {padding:6px; font-size:14px}
}
</style>
</head>
<body>
<main>
  <header class="bar"><h1>Сравнение почерка</h1><small id="count" aria-live="polite"></small></header>
  <progress id="progress" aria-label="Оценено строк"></progress>
  <section id="summary" hidden>
    <h2>Итог голосования</h2><div id="totals"></div>
    <p id="ballot">Выбор по строкам <span id="votes"></span><br>
      <small>А и Б - выбранная строка, = - равны, × - обе с ошибкой. Сохрани итог вместе с этой строкой.</small>
    </p>
  </section>
  <div class="bar">
    <select id="jump" aria-label="Перейти к строке"></select>
    <div class="tools" aria-label="Масштаб обеих строк">
      <button id="minus" aria-label="Уменьшить">−</button>
      <button id="zoom" title="По ширине" aria-label="Сбросить масштаб">100%</button>
      <button id="plus" aria-label="Увеличить">+</button>
    </div>
  </div>
  <h2 id="prompt" aria-live="polite"></h2>
  <div id="sheet" tabindex="0" role="group" aria-label="Образцы почерка с общей прокруткой">
    <div id="lines">
      <div class="sample"><b></b><svg role="img" aria-label="Почерк А"><path/></svg></div>
      <div class="sample"><b></b><svg role="img" aria-label="Почерк Б"><path/></svg></div>
    </div>
  </div>
  <div id="choices" role="group" aria-label="Что ближе к вашему почерку">
    <button>Ближе А</button><button>Ближе Б</button><button>Равны</button><button>Оба с ошибкой</button>
  </div>
  <p class="hint" id="guide">Выбирайте более похожий почерк с верным текстом. Порядок вариантов меняется. Оценку можно изменить до раскрытия имён.</p>
  <div id="actions" class="bar">
    <button id="prev">← Назад</button>
    <button id="reveal" hidden>Открыть итог и имена</button>
    <button id="next">Далее →</button>
  </div>
  <footer class="bar">
    <small id="storage">Оценки сохраняются только в этом браузере.</small>
    <button id="reset">Начать заново</button>
  </footer>
  <noscript>Для сравнения включите JavaScript в браузере.</noscript>
</main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {rows, key} = JSON.parse($("data").textContent);
const n = rows.length, store = "handwrittenGen-review-@@ID@@";
const buttons = [...document.querySelectorAll("#choices button")];
const samples = [...document.querySelectorAll(".sample")];
let votes = Array(n).fill(null), index = 0, answer = null, scale = 1;
function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(store));
    if (Array.isArray(saved?.votes) && saved.votes.length === n &&
        saved.votes.every(v => [null,0,1,2,3].includes(v))) {
      votes = saved.votes;
      if (Number.isInteger(saved.index) && saved.index >= 0 && saved.index < n) index = saved.index;
      if (saved.opened && !votes.includes(null)) answer = JSON.parse(atob(key));
    }
  } catch { $("storage").textContent = "Оценки доступны до закрытия страницы."; }
}
function save() {
  try {
    localStorage.setItem(store, JSON.stringify({votes,index,opened:!!answer}));
  } catch { $("storage").textContent = "Оценки доступны до закрытия страницы."; }
}
function zoom(value) {
  scale = Math.max(1, Math.min(5,value));
  $("lines").style.width = (100 * scale) + "%";
  $("zoom").textContent = (100 * scale) + "%";
  $("minus").disabled = scale === 1;
  $("plus").disabled = scale === 5;
  const {width,height} = rows[index];
  for (const svg of document.querySelectorAll(".sample svg")) {
    svg.style.maxWidth = (width / height * Math.min(200, 86 * scale)) + "px";
  }
}
function totals() {
  const counts = [0,0,0,0];
  votes.forEach((v,i) => counts[v < 2 ? answer.order[i] ^ v : v]++);
  // Keep the on-screen A/B choices in review order, even without local storage.
  $("votes").textContent = votes.map(v => "АБ=×"[v]).join("").match(/.{1,5}/g).join(" ");
  $("totals").replaceChildren();
  [...answer.models, "Равны", "Оба с ошибкой"].forEach((label,i) => {
    const tile = document.createElement("div"), total = document.createElement("strong");
    total.textContent = counts[i];
    tile.append(label,total);
    $("totals").append(tile);
  });
}
function update() {
  const count = votes.filter(v => v !== null).length;
  $("count").textContent = "Оценено " + count + " из " + n;
  $("progress").max = n;
  $("progress").value = count;
  votes.forEach((v,i) => {
    $("jump").options[i].textContent = "Строка " + (i+1) + " из " + n + (v === null ? "" : " ✓");
  });
  buttons.forEach((b,i) => {
    b.setAttribute("aria-pressed", votes[index] === i);
    b.disabled = !!answer;
  });
  $("summary").hidden = !answer;
  $("guide").hidden = !!answer;
  $("reveal").hidden = !!answer || count !== n;
  $("prev").disabled = index === 0;
  const missing = votes.indexOf(null);
  $("next").disabled = index === n-1 && (missing === -1 || missing === index);
  $("next").textContent = index === n-1 && missing >= 0 && missing !== index ? "К пропуску" : "Далее →";
}
function show(i) {
  index = i;
  const row = rows[i];
  $("jump").selectedIndex = i;
  $("prompt").textContent = row.text;
  samples.forEach((sample,j) => {
    const letter = j ? "Б" : "А";
    sample.querySelector("b").textContent = answer ? letter + " · " + answer.models[answer.order[i] ^ j] : letter;
    sample.querySelector("svg").setAttribute("viewBox",row.drawings[j].box);
    sample.querySelector("path").setAttribute("d",row.drawings[j].path);
  });
  if (answer) totals();
  $("sheet").scrollLeft = 0;
  zoom(scale);
  update();
}
function go(i) {
  if (i >= 0 && i < n) { show(i); save(); }
}
buttons.forEach((btn,v) => btn.onclick = () => {
  if (answer) return;
  votes[index] = v;
  update();
  save();
});
$("prev").onclick = () => go(index - 1);
$("next").onclick = () => go(index < n-1 ? index + 1 : votes.indexOf(null));
$("jump").onchange = e => go(e.target.selectedIndex);
$("minus").onclick = () => zoom(scale - 0.5);
$("plus").onclick = () => zoom(scale + 0.5);
$("zoom").onclick = () => zoom(1);
$("reveal").onclick = () => {
  if (votes.includes(null)) return;
  answer = JSON.parse(atob(key));
  go(index);
  window.scrollTo(0,0);
};
$("reset").onclick = () => {
  if (!confirm("Удалить все оценки и вернуться к первой строке?")) return;
  votes.fill(null);
  answer = null;
  scale = 1;
  go(0);
};
document.addEventListener("keydown", e => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target === $("jump") || e.target === $("sheet")) return;
  if (/^[1-4]$/.test(e.key)) buttons[Number(e.key)-1].click();
  if (e.key === "ArrowRight") $("next").click();
  if (e.key === "ArrowLeft") $("prev").click();
});
for (let i=0; i<n; i++) $("jump").add(new Option());
restore();
show(index);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    html = render(data, args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(html)


if __name__ == "__main__":
    main()
