// Light and dark. The first paint is handled by the small script in each page's
// head (a module would run too late and flash the wrong theme); this is the button.

import { remember } from "./dom.js";
import { icon } from "./icons.js";

export function themeButton(button) {
  const root = document.documentElement;
  const draw = () => {
    const dark = root.dataset.theme === "dark";
    button.innerHTML = String(icon(dark ? "sun" : "moon"));
    button.setAttribute("aria-label", dark ? "Switch to the light theme" : "Switch to the dark theme");
    button.title = dark ? "Light theme" : "Dark theme";
  };
  button.addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    remember("swarm-theme", next);
    draw();
  });
  new MutationObserver(draw).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
  draw();
}
