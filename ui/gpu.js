// This device, before it has joined anything: which graphics chip the browser is on,
// whether a better one may be sitting idle, and what the device could lend.
//
// engine/device.mjs names the chip and scheduler/pledge.js knows what is safe to lend;
// both are loaded after the page has painted, so a slow network never holds up the form.
//
// On a laptop with two chips Windows decides which one the browser gets, and Chrome
// ignores a page that asks for the fast one. The page cannot switch, but it can
// notice, and say exactly where the setting is.

export async function detectChip() {
  if (!globalThis.isSecureContext) return { ok: false, gpu: null, why: "This page is not on a secure address, so the browser hides its graphics chip. Open it over https." };
  try {
    const { detectCaps } = await import("../engine/device.mjs");
    const c = await detectCaps();
    if (!c.webgpu) return { ok: false, gpu: null, caps: c, why: c.why || "This browser cannot use its graphics chip for this." };
    return { ok: true, gpu: { label: c.label, vendor: c.vendor, arch: c.architecture, integrated: c.integrated }, caps: c, why: null };
  } catch (e) {
    return { ok: false, gpu: null, why: String(e?.message || e) };
  }
}

// What the room will suggest too, so the slider does not jump after joining.
export async function advise(caps) {
  try {
    const { suggestPledge } = await import("../scheduler/pledge.js");
    return suggestPledge({ caps: caps || {}, deviceMemoryGB: navigator.deviceMemory ?? null, kind: onPhone() ? "phone" : "computer" });
  } catch { return null; }
}

export const onWindows = () => /Windows/i.test(navigator.userAgent);
export const onPhone = () => /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
export function deviceName() {
  const ua = navigator.userAgent;
  if (/iPad/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1)) return "iPad";
  if (/iPhone/i.test(ua)) return "iPhone";
  if (/Android/i.test(ua)) return /Mobile/i.test(ua) ? "Android phone" : "Android tablet";
  if (/Macintosh/i.test(ua)) return "Mac";
  if (/CrOS/i.test(ua)) return "Chromebook";
  if (/Linux/i.test(ua)) return "Linux PC";
  return "Windows PC";
}
export const browserName = () => (/Edg\//.test(navigator.userAgent) ? "Microsoft Edge" : /OPR\//.test(navigator.userAgent) ? "Opera" : /Firefox\//.test(navigator.userAgent) ? "Firefox" : "Google Chrome");

// Worth saying only where the person can act on it: a Windows computer whose browser
// is on the chip inside the processor.
export const betterChipPossible = (gpu) => !!gpu && gpu.integrated === true && onWindows();
