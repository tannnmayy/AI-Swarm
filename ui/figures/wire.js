// What one trip across the network is made of, drawn to scale.

import { count, html, patch, plural } from "../dom.js";

const MODELS = [["Qwen3.5 0.8B", 1024], ["Qwen3.5 4B", 2560], ["Qwen3.5 9B", 4096]], SLICE = 4600, HEAD = 32;

export function mountWire(root) {
  let m = 1, width = 4;
  root.innerHTML = `<div class="wire-pick"></div><div class="slices"></div><p class="wire-sum"></p>`;
  const [pick, slices, sum] = root.children;
  const draw = () => {
    const n = MODELS[m][1], bytes = n * width, per = SLICE - HEAD, list = [];
    for (let left = bytes; left > 0; left -= per) list.push(Math.min(per, left));
    patch(pick, html`<div class="seg" role="radiogroup" aria-label="Model">${MODELS.map(([t], i) => html`<button type="button" role="radio" aria-checked="${String(i === m)}" data-m="${i}">${t}</button>`)}</div>
      <div class="seg" role="radiogroup" aria-label="Size of each number">${[[4, "4-byte numbers"], [2, "2-byte numbers"]].map(([w, t]) => html`<button type="button" role="radio" aria-checked="${String(w === width)}" data-w="${w}">${t}</button>`)}</div>`);
    patch(slices, html`${list.map((b, i) => html`<div class="slice" data-key="s${i}" style="flex-basis:${((100 * (b + HEAD)) / (SLICE * 4)).toFixed(2)}%"><i></i><span>${count(b / width)} numbers</span></div>`)}`);
    patch(sum, html`<b>${count(n)} numbers, ${(bytes / 1024).toFixed(0)} KB, in ${plural(list.length, "slice")}.</b> ${width === 4 ? "Nothing is rounded, so a split model answers exactly as an unsplit one does on the same kind of chip." : "Half the size, for slow links. Each number is rounded a little on its way."}`);
  };
  root.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.m) m = +b.dataset.m; if (b.dataset.w) width = +b.dataset.w; draw(); });
  draw();
}
