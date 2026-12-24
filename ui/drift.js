// The ground behind the hero: a dotted sheet that gives way under the pointer, and a
// loose mesh of points drifting over it with a light hopping between them now and
// then. From the original landing page (see the note in index.html), now drawn in
// whichever theme is on, kept clear of the words and the ring, and stopped the moment
// it is off screen: it is decoration, and a phone should not pay for it.

import { calm } from "./dom.js";

export function drift(canvas, area) {
  const ctx = canvas.getContext("2d"), root = document.documentElement;
  let W = 0, H = 0, pts = [], pulses = [], keep = [], ink = "#16171c", accent = "#2b4eff", mouse = { x: -1e4, y: -1e4 }, on = true, raf = 0;
  const link = () => (W < 860 ? 110 : 150);
  const inside = (x, y) => keep.some((r) => x > r.x && x < r.x + r.w && y > r.y && y < r.y + r.h);

  function size() {
    const dpr = Math.min(devicePixelRatio || 1, W < 860 ? 1.5 : 2), a = area.getBoundingClientRect();
    W = a.width; H = a.height;
    canvas.width = W * dpr; canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(root);
    ink = css.getPropertyValue("--ink").trim(); accent = css.getPropertyValue("--accent").trim();
    keep = [...area.querySelectorAll(".hero-copy, .hero-ring")].map((e) => { const r = e.getBoundingClientRect(); return { x: r.left - a.left - 24, y: r.top - a.top - 16, w: r.width + 48, h: r.height + 32 }; });
    const want = Math.round((W * H) / 26000);
    while (pts.length < want) pts.push({ x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .13, vy: (Math.random() - .5) * .13, r: 1.2 + Math.random() * 1.4 });
    pts.length = want;
    draw();
  }

  function step() {
    for (const p of pts) { p.x += p.vx; p.y += p.vy; if (p.x < -20) p.x = W + 20; if (p.x > W + 20) p.x = -20; if (p.y < -20) p.y = H + 20; if (p.y > H + 20) p.y = -20; }
    if (Math.random() < .02 && pulses.length < 4) {
      const a = pts[(Math.random() * pts.length) | 0], b = pts.filter((q) => q !== a && Math.hypot(q.x - a.x, q.y - a.y) < link())[0];
      if (a && b && !inside(a.x, a.y)) pulses.push({ a, b, t: 0 });
    }
    pulses = pulses.filter((p) => (p.t += .016) < 1);
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    const S = W < 860 ? 27 : 22;
    ctx.fillStyle = ink;
    for (let gx = S / 2; gx < W; gx += S) for (let gy = S / 2; gy < H; gy += S) {
      const dx = gx - mouse.x, dy = gy - mouse.y, d = Math.hypot(dx, dy);
      let x = gx, y = gy, a = .13, r = .9;
      if (d < 170 && d > .1) { const f = 1 - d / 170; x += (dx / d) * f * f * 16; y += (dy / d) * f * f * 16; a += f * .2; r += f * .5; }
      ctx.globalAlpha = a; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
    }
    ctx.strokeStyle = ink; ctx.lineWidth = 1;
    const far = link();
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], hidden = inside(a.x, a.y);
      for (let j = i + 1; j < pts.length; j++) {
        const b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d > far || hidden || inside(b.x, b.y)) continue;
        ctx.globalAlpha = (1 - d / far) * .16; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
      if (!hidden) { ctx.globalAlpha = .3; ctx.beginPath(); ctx.arc(a.x, a.y, a.r, 0, 7); ctx.fill(); }
    }
    ctx.fillStyle = ctx.strokeStyle = accent;
    for (const p of pulses) {
      const x = p.a.x + (p.b.x - p.a.x) * p.t, y = p.a.y + (p.b.y - p.a.y) * p.t;
      if (inside(x, y)) continue;
      ctx.globalAlpha = .4; ctx.beginPath(); ctx.moveTo(p.a.x, p.a.y); ctx.lineTo(x, y); ctx.stroke();
      ctx.globalAlpha = 1; ctx.beginPath(); ctx.arc(x, y, 2.8, 0, 7); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  const loop = () => { if (on && !document.hidden) { step(); draw(); } raf = requestAnimationFrame(loop); };
  new ResizeObserver(size).observe(area);
  new MutationObserver(size).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
  new IntersectionObserver((e) => { on = e[0].isIntersecting; }).observe(area);
  area.addEventListener("pointermove", (e) => { const a = area.getBoundingClientRect(); mouse = { x: e.clientX - a.left, y: e.clientY - a.top }; }, { passive: true });
  area.addEventListener("pointerleave", () => { mouse = { x: -1e4, y: -1e4 }; });
  if (!calm()) raf = requestAnimationFrame(loop);
  return () => cancelAnimationFrame(raf);
}
