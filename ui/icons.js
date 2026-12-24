// One icon set: 24-unit grid, 1.75 stroke, currentColor. Drawn here rather than
// pulled from a package, because the pages have no build step and a room must work
// on a network with no route to the internet.

import { raw } from "./dom.js";

const PATHS = {
  computer: '<rect x="4" y="5" width="16" height="10.5" rx="1.6"/><path d="M2.5 19h19"/>',
  phone: '<rect x="7" y="3" width="10" height="18" rx="2.2"/><path d="M11 18h2"/>',
  terminal: '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="m7 10 3 2.5L7 15M12.5 15H17"/>',
  copy: '<rect x="8.5" y="8.5" width="11" height="11" rx="2"/><path d="M15.5 8.5v-2a2 2 0 0 0-2-2h-7a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h2"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  share: '<path d="M12 15V4M8 7.5 12 3.5l4 4"/><path d="M6 11.5H5a1.5 1.5 0 0 0-1.5 1.5v6A1.5 1.5 0 0 0 5 20.5h14a1.5 1.5 0 0 0 1.5-1.5v-6a1.5 1.5 0 0 0-1.5-1.5h-1"/>',
  send: '<path d="M12 19V5.5M6 11l6-6 6 6"/>',
  stop: '<rect x="7" y="7" width="10" height="10" rx="1.8" fill="currentColor" stroke="none"/>',
  again: '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3L19.5 9"/><path d="M19.5 4.5V9H15"/>',
  edit: '<path d="M4.5 19.5h3.6L19 8.6a1.9 1.9 0 0 0 0-2.7l-.9-.9a1.9 1.9 0 0 0-2.7 0L4.5 15.9z"/><path d="m13.8 6.6 3.6 3.6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  clip: '<path d="m19 11.2-7.3 7.3a4.6 4.6 0 0 1-6.5-6.5l7.6-7.6a3.1 3.1 0 0 1 4.4 4.4l-7.6 7.5a1.6 1.6 0 0 1-2.2-2.2l6.7-6.7"/>',
  file: '<path d="M13.5 3.5h-7A1.5 1.5 0 0 0 5 5v14a1.5 1.5 0 0 0 1.5 1.5h11A1.5 1.5 0 0 0 19 19V9z"/><path d="M13.5 3.5V9H19M8.5 13h7M8.5 16.5h5"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  down: '<path d="m6 9.5 6 6 6-6"/>',
  right: '<path d="m9.5 6 6 6-6 6"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 3v1.8M12 19.2V21M3 12h1.8M19.2 12H21M5.6 5.6l1.3 1.3M17.1 17.1l1.3 1.3M18.4 5.6l-1.3 1.3M6.9 17.1l-1.3 1.3"/>',
  moon: '<path d="M19.5 14.2A8 8 0 0 1 9.8 4.5a8 8 0 1 0 9.7 9.7z"/>',
  leave: '<path d="M14 4.5h4a1.5 1.5 0 0 1 1.5 1.5v12a1.5 1.5 0 0 1-1.5 1.5h-4"/><path d="M4 12h10M10.5 8 14 12l-3.5 4"/>',
  chat: '<path d="M4.5 6.5a2 2 0 0 1 2-2h11a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H11l-4 4v-4h-.5a2 2 0 0 1-2-2z"/>',
  ring: '<circle cx="12" cy="12" r="7.5" stroke-dasharray="2.6 2.1"/><circle cx="12" cy="4.5" r="1.9" fill="currentColor" stroke="none"/><circle cx="18.5" cy="15.8" r="1.9" fill="currentColor" stroke="none"/><circle cx="5.5" cy="15.8" r="1.9" fill="currentColor" stroke="none"/>',
  sliders: '<path d="M4 8h9M17 8h3M4 16h3M11 16h9"/><circle cx="15" cy="8" r="2"/><circle cx="9" cy="16" r="2"/>',
  book: '<path d="M12 6.5C10.4 5.3 8.2 4.7 5 4.7v13.1c3.2 0 5.4.6 7 1.8 1.6-1.2 3.8-1.8 7-1.8V4.7c-3.2 0-5.4.6-7 1.8zM12 6.5v13"/>',
  plan: '<rect x="4" y="5" width="16" height="3.6" rx="1"/><rect x="4" y="10.3" width="9" height="3.6" rx="1"/><rect x="4" y="15.6" width="12.5" height="3.6" rx="1"/>',
  save: '<path d="M12 4v11M8 11.5l4 4 4-4M5 19.5h14"/>',
  bulb: '<path d="M9.2 16.2c0-1.8-3-3.1-3-6.6a5.8 5.8 0 0 1 11.6 0c0 3.5-3 4.8-3 6.6z"/><path d="M9.7 19.5h4.6"/>',
  warn: '<path d="M12 4.5 21 19.5H3z"/><path d="M12 10v4.5M12 17v.2"/>',
  keyboard: '<rect x="3" y="6.5" width="18" height="11" rx="2"/><path d="M7 10h.1M11 10h.1M15 10h.1M8 14h8"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor" stroke-linejoin="round"/>',
  pause: '<path d="M8.5 6v12M15.5 6v12"/>',
  expand: '<path d="M9 4.5H4.5V9M15 4.5h4.5V9M9 19.5H4.5V15M15 19.5h4.5V15"/>',
  qr: '<rect x="4" y="4" width="6" height="6" rx="1"/><rect x="14" y="4" width="6" height="6" rx="1"/><rect x="4" y="14" width="6" height="6" rx="1"/><path d="M14 14h2.5v2.5M20 14v.1M14 20h2.5M20 17.5V20h-1"/>',
};

export const icon = (name, size = 20) =>
  raw(`<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${PATHS[name] || ""}</svg>`);

// The inner paths alone, for drawing a device inside another SVG.
export const iconPaths = (name) => raw(PATHS[name] || "");
