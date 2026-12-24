// What this device measured last time, so it does not start from a guess next time.
//
// The quick GPU probe is good to about a third; running the model's own layers is exact.
// The room does the second as soon as a device has layers, which is after placement has
// been decided. Remembering the result closes that gap: a returning device joins with the
// speed it really ran this model at, on this graphics chip.
//
// Kept in the browser's own storage, per chip and model, and never sent anywhere except
// as the one number every device tells its room anyway.

const KEY = "aiswarm.speed.v1";
const MOST = 60;                                    // chips x models; the oldest go first
const DAYS = 90;                                    // drivers and browsers change; so do speeds
const PLAUSIBLE = (ms) => Number.isFinite(ms) && ms > 0.001 && ms < 60000;

// Private windows, blocked storage and Node all land here: the module still works, and
// simply forgets when the page closes.
const fallback = new Map();
const store = {
  read() {
    try { return JSON.parse(globalThis.localStorage.getItem(KEY) || "{}") || {}; } catch { return Object.fromEntries(fallback); }
  },
  write(all) {
    try { globalThis.localStorage.setItem(KEY, JSON.stringify(all)); } catch {
      fallback.clear();
      for (const [k, v] of Object.entries(all)) fallback.set(k, v);
    }
  },
};

// The name a graphics chip is remembered by. Browsers give the maker and the family, not
// the model, so two cards of one family in one machine would share an entry; the probe
// still tells them apart, and the next real run corrects the memory.
export function gpuKey(info) {
  if (!info) return "unknown";
  if (typeof info === "string") return info.trim().toLowerCase() || "unknown";
  const bits = [info.vendor, info.architecture || info.arch, info.device, info.description].filter(Boolean);
  return bits.join(" ").trim().toLowerCase() || "unknown";
}

const entry = (gpu, model) => gpuKey(gpu) + "|" + model;

// Milliseconds per average layer this device last measured for the model, or null.
export function recallSpeed(gpu, model) {
  const hit = store.read()[entry(gpu, model)];
  if (!hit || !PLAUSIBLE(hit.ms) || Date.now() - hit.at > DAYS * 86400e3) return null;
  return hit.ms;
}

// Record a measurement. A laptop on battery or a warm phone reads slow once in a while, so
// a new number close to the old one is averaged in; one that is far off replaces it,
// because something about the machine has changed.
export function rememberSpeed(gpu, model, msPerLayer) {
  if (!PLAUSIBLE(msPerLayer)) return;
  const all = store.read(), k = entry(gpu, model), old = all[k];
  const near = old && PLAUSIBLE(old.ms) && msPerLayer < old.ms * 2 && msPerLayer > old.ms / 2;
  all[k] = { ms: +(near ? 0.5 * old.ms + 0.5 * msPerLayer : msPerLayer).toFixed(4), at: Date.now() };
  const names = Object.keys(all);
  if (names.length > MOST) {
    names.sort((a, b) => all[a].at - all[b].at).slice(0, names.length - MOST).forEach((n) => delete all[n]);
  }
  store.write(all);
}

export function forgetSpeeds() { store.write({}); }
