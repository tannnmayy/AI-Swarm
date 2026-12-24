// The LaTeX a chat model actually writes, turned into MathML.
//
// Every current browser typesets MathML itself, so school and engineering formulas
// come out properly set without shipping a 300 KB library to every phone in the
// room. This covers fractions, roots, powers, indices, sums, Greek, matrices and the
// usual relations. An unknown command is shown by its name, never dropped: a formula
// that is quietly missing a term is worse than an ugly one.

import { esc } from "./dom.js";

const SYMBOL = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ϵ", varepsilon: "ε", zeta: "ζ", eta: "η", theta: "θ", iota: "ι", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ", upsilon: "υ", phi: "ϕ", varphi: "φ", chi: "χ", psi: "ψ", omega: "ω",
  Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω", infty: "∞", partial: "∂", nabla: "∇", ell: "ℓ", hbar: "ℏ", Re: "ℜ", Im: "ℑ", emptyset: "∅", varnothing: "∅", angle: "∠", degree: "°", prime: "′",
};
const OPERATOR = {
  times: "×", cdot: "⋅", div: "÷", pm: "±", mp: "∓", ast: "∗", star: "⋆", circ: "∘", bullet: "∙", leq: "≤", le: "≤", geq: "≥", ge: "≥", neq: "≠", ne: "≠", approx: "≈", equiv: "≡", sim: "∼", simeq: "≃", cong: "≅", propto: "∝", ll: "≪", gg: "≫",
  to: "→", rightarrow: "→", leftarrow: "←", leftrightarrow: "↔", Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔", implies: "⟹", iff: "⟺", mapsto: "↦", longrightarrow: "⟶", uparrow: "↑", downarrow: "↓",
  in: "∈", notin: "∉", ni: "∋", subset: "⊂", subseteq: "⊆", supset: "⊃", supseteq: "⊇", cup: "∪", cap: "∩", setminus: "∖", land: "∧", wedge: "∧", lor: "∨", vee: "∨", neg: "¬", lnot: "¬", forall: "∀", exists: "∃", perp: "⊥", parallel: "∥", mid: "∣", therefore: "∴", because: "∵",
  ldots: "…", dots: "…", cdots: "⋯", vdots: "⋮", ddots: "⋱", langle: "⟨", rangle: "⟩", lceil: "⌈", rceil: "⌉", lfloor: "⌊", rfloor: "⌋", lbrace: "{", rbrace: "}", oplus: "⊕", otimes: "⊗", vert: "|", Vert: "‖", "|": "‖", "{": "{", "}": "}", "%": "%", $: "$", "&": "&", "#": "#", _: "_",
};
const BIG = { sum: "∑", prod: "∏", int: "∫", iint: "∬", oint: "∮", bigcup: "⋃", bigcap: "⋂" };
const NAMED = new Set(["sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "max", "min", "sup", "inf", "det", "dim", "gcd", "arg", "argmax", "argmin", "Pr", "ker"]);
const UNDER = new Set(["lim", "max", "min", "sup", "inf", "argmax", "argmin"]);
const ACCENT = { hat: "^", widehat: "^", bar: "¯", overline: "¯", vec: "→", dot: "˙", ddot: "¨", tilde: "~", widetilde: "~" };
const FACE = { mathbb: "double-struck", mathcal: "script", mathbf: "bold", boldsymbol: "bold", mathfrak: "fraktur" };
const SPACE = { ",": ".17em", ":": ".22em", ";": ".28em", " ": ".28em", quad: "1em", qquad: "2em", "!": "0" };
const DOUBLE = { N: "ℕ", Z: "ℤ", Q: "ℚ", R: "ℝ", C: "ℂ", P: "ℙ", E: "𝔼" };

const lex = (tex) => tex.match(/\\[a-zA-Z]+\*?|\\.|[{}^_&]|\d+(?:[.,]\d+)*|[a-zA-Z]|\s+|[^\s]/gu) || [];

export function mathML(tex, block = false) {
  const t = lex(tex);
  let i = 0;
  const skip = () => { while (/^\s+$/.test(t[i] || "")) i++; };
  const row = (parts) => (parts.length === 1 ? parts[0] : `<mrow>${parts.join("")}</mrow>`);
  const mo = (s, extra = "") => `<mo${extra}>${esc(s)}</mo>`;

  // raw text of a {group}, for \text{...}
  const rawGroup = () => {
    skip();
    if (t[i] !== "{") return t[i++] || "";
    let depth = 0, out = "";
    for (; i < t.length; i++) {
      if (t[i] === "{" && ++depth === 1) continue;
      if (t[i] === "}" && --depth === 0) { i++; break; }
      out += t[i];
    }
    return out;
  };
  const group = () => {
    skip();
    if (t[i] === "{") { i++; const g = list("}"); i++; return row(g); }
    return atom() || "<mrow></mrow>";
  };

  function table(name) {
    const rows = [[[]]];
    while (i < t.length && !(t[i] === "\\end")) {
      if (t[i] === "&") { rows.at(-1).push([]); i++; continue; }
      if (t[i] === "\\\\") { rows.push([[]]); i++; continue; }
      const a = script();
      if (a) rows.at(-1).at(-1).push(a);
    }
    i++; rawGroup();
    const body = rows.filter((r) => r.some((c) => c.length)).map((r) => `<mtr>${r.map((c) => `<mtd${/align|cases/.test(name) ? ' style="text-align:left"' : ""}>${c.join("")}</mtd>`).join("")}</mtr>`).join("");
    const [l, r] = { pmatrix: ["(", ")"], bmatrix: ["[", "]"], vmatrix: ["|", "|"], cases: ["{", ""] }[name] || ["", ""];
    return `<mrow>${l ? mo(l) : ""}<mtable>${body}</mtable>${r ? mo(r) : ""}</mrow>`;
  }

  function atom() {
    skip();
    const k = t[i++];
    if (k === undefined) return "";
    if (k === "{") { const g = list("}"); i++; return row(g); }
    if (/^\d/.test(k)) return `<mn>${esc(k)}</mn>`;
    if (/^[a-zA-Z]$/.test(k)) return `<mi>${k}</mi>`;
    if (k[0] !== "\\") return k === "'" ? mo("′") : k === "-" ? mo("−") : k === "*" ? mo("∗") : mo(k);
    const c = k.slice(1).replace(/\*$/, "");
    if (SYMBOL[c]) return `<mi>${SYMBOL[c]}</mi>`;
    if (OPERATOR[c]) return mo(OPERATOR[c]);
    if (BIG[c]) return mo(BIG[c], ' largeop="true"');
    if (NAMED.has(c)) return `<mi mathvariant="normal">${c}</mi>`;
    if (c in SPACE) return `<mspace width="${SPACE[c]}"></mspace>`;
    if (/^[dt]?frac$/.test(c)) return `<mfrac>${group()}${group()}</mfrac>`;
    if (c === "binom") return `<mrow>${mo("(")}<mfrac linethickness="0">${group()}${group()}</mfrac>${mo(")")}</mrow>`;
    if (c === "sqrt") {
      skip();
      if (t[i] === "[") { i++; const deg = list("]"); i++; return `<mroot>${group()}${row(deg)}</mroot>`; }
      return `<msqrt>${group()}</msqrt>`;
    }
    if (["text", "textrm", "mathrm", "textbf", "operatorname", "mbox", "textit"].includes(c)) return `<mtext>${esc(rawGroup())}</mtext>`;
    if (FACE[c]) { const s = rawGroup(); return c === "mathbb" && DOUBLE[s] ? `<mi>${DOUBLE[s]}</mi>` : `<mi${FACE[c] === "bold" ? ' style="font-weight:700"' : ""}>${esc(s.replace(/\\/g, ""))}</mi>`; }
    if (ACCENT[c]) return `<mover accent="true">${group()}${mo(ACCENT[c])}</mover>`;
    if (c === "underbrace" || c === "overbrace") return group();
    if (c === "boxed") return `<mrow class="boxed">${group()}</mrow>`;
    if (["left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "middle"].includes(c)) { skip(); const d = t[i++]; return !d || d === "." ? "" : mo(d[0] === "\\" ? OPERATOR[d.slice(1)] || d.slice(1) : d); }
    if (c === "begin") return table(rawGroup().replace(/\*$/, ""));
    if (["displaystyle", "textstyle", "limits", "nolimits", "hline", "nonumber"].includes(c)) return "";
    if (c === "\\") return "<mspace linebreak=\"newline\"></mspace>";
    if (c === "tag") { rawGroup(); return ""; }
    return `<mtext>${esc(c)}</mtext>`;
  }

  // an atom with its powers and indices
  function script() {
    skip();
    const k = t[i], base = atom();
    let sub = null, sup = null;
    for (;;) {
      skip();
      if (t[i] === "_" && !sub) { i++; sub = group(); } else if (t[i] === "^" && !sup) { i++; sup = group(); } else break;
    }
    if (!sub && !sup) return base;
    const c = (k || "").slice(1), b = base || "<mrow></mrow>";
    const stacked = block && (BIG[c] && c !== "int" || UNDER.has(c)) || UNDER.has(c);
    if (stacked) return sub && sup ? `<munderover>${b}${sub}${sup}</munderover>` : sub ? `<munder>${b}${sub}</munder>` : `<mover>${b}${sup}</mover>`;
    return sub && sup ? `<msubsup>${b}${sub}${sup}</msubsup>` : sub ? `<msub>${b}${sub}</msub>` : `<msup>${b}${sup}</msup>`;
  }

  function list(end) {
    const out = [];
    for (;;) {
      skip();
      if (i >= t.length || t[i] === end) return out;
      if (t[i] === "}" || t[i] === "&") { i++; continue; }              // unbalanced: carry on
      out.push(script());
    }
  }

  const inner = list(null).join("");
  return `<math${block ? ' display="block"' : ""}><mrow>${inner}</mrow></math>`;
}
