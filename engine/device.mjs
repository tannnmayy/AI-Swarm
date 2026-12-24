// The graphics device: getting one, saying what it is, and noticing when it dies.
//
// Everything that can go wrong before a weight is loaded is a property of this
// browser and this chip, not of the model or the plan, so it is reported as a
// GpuCapabilityError with a `kind` the page can turn into advice.

export class GpuCapabilityError extends Error {
  constructor(kind, message) {
    super(message);
    this.name = "GpuCapabilityError";
    this.kind = kind;
  }
}

// Phones and tablets: their browsers close a page that takes too much memory. An iPad calls
// itself a Mac; no Mac has a touch screen.
export const isPhone = () => {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return /Android|iPhone|iPad|iPod/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
};
// Phones are held to 256 MB buffers: their browsers report more than the tab is allowed to
// use, and asking for it is how a tab gets killed.
const LARGEST = () => (isPhone() ? 256 * 2 ** 20 : Infinity);

// A name a person recognises. Browsers mask the marketing name, so this is built
// from the vendor and architecture they do report.
const VENDORS = { nvidia: "NVIDIA", amd: "AMD", intel: "Intel", apple: "Apple", qualcomm: "Qualcomm", arm: "ARM", img: "Imagination", microsoft: "Microsoft" };
const ARCH = {
  "gcn-5": "Radeon (Vega)", "rdna-1": "Radeon RX 5000 series", "rdna-2": "Radeon (RDNA 2)", "rdna-3": "Radeon (RDNA 3)", "rdna-4": "Radeon (RDNA 4)",
  "gen-9": "graphics (Gen 9)", "gen-11": "graphics (Gen 11)", "gen-12lp": "Iris Xe / UHD", "gen-12hp": "Arc", "xe-lpg": "Arc graphics", "xe-2lpg": "Arc graphics (Xe2)", "xe-2hpg": "Arc (Battlemage)",
  "turing": "RTX 20 / GTX 16 series", "ampere": "RTX 30 series", "lovelace": "RTX 40 series", "blackwell": "RTX 50 series", "pascal": "GTX 10 series", "maxwell": "GTX 900 series",
};
export function gpuLabel(info = {}) {
  const v = String(info.vendor || "").toLowerCase(), a = String(info.architecture || "").toLowerCase();
  if (info.description && !/^(0x)?[0-9a-f]+$/i.test(info.description)) return info.description;
  const vendor = VENDORS[v] || info.vendor || "";
  if (ARCH[a]) return `${vendor} ${ARCH[a]}`.trim();
  if (v === "apple") return "Apple GPU";
  return [vendor || "Graphics chip", a && a !== "?" ? `(${a})` : ""].filter(Boolean).join(" ");
}

// Whether this looks like the chip built into the processor rather than a separate
// graphics card. Only a guess from the names a browser gives; null means no idea.
// It decides one thing: whether to suggest that a stronger chip may be sitting idle.
export function looksIntegrated(info = {}) {
  const v = String(info.vendor || "").toLowerCase(), a = String(info.architecture || "").toLowerCase();
  if (v === "nvidia") return false;
  if (v === "intel") return !/12hp|xe-?2hpg|xe-hpg/.test(a);
  if (v === "amd") return /^gcn/.test(a) ? true : null;
  if (v === "microsoft") return true;
  return null;                                   // Apple, phones: one chip, nothing to suggest
}

export function describeAdapter(adapter) {
  const info = adapter.info || {};
  return {
    webgpu: true,
    shaderF16: adapter.features.has("shader-f16"),
    vendor: info.vendor || "?",
    architecture: info.architecture || "?",
    label: gpuLabel(info),
    integrated: looksIntegrated(info),
    software: !!(adapter.isFallbackAdapter || info.isFallbackAdapter),
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, LARGEST()),
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, LARGEST()),
  };
}

async function getAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    throw new GpuCapabilityError("no-webgpu", "This browser has no WebGPU. Chrome or Edge on a computer is the tested path.");
  }
  let adapter = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  } catch (e) {
    throw new GpuCapabilityError("adapter-error", String(e?.message || e));
  }
  if (!adapter) {
    throw new GpuCapabilityError("no-adapter", "navigator.gpu exists but no adapter was returned. WebGPU may be disabled or the GPU is blocklisted.");
  }
  return adapter;
}

// What this browser can do, without keeping a device open.
export async function detectCaps() {
  try { return describeAdapter(await getAdapter()); }
  catch (e) { return { webgpu: false, shaderF16: false, why: e.message, kind: e.kind || null }; }
}

export async function acquireDevice({ requireShaderF16 = false } = {}) {
  const adapter = await getAdapter();
  const caps = describeAdapter(adapter);
  if (requireShaderF16 && !caps.shaderF16) {
    throw new GpuCapabilityError("no-shader-f16", "This GPU/driver does not support the shader-f16 feature this model requires.");
  }

  // Ask for the adapter's real limits by name. A device requested without them gets
  // the WebGPU defaults, and the default storage binding (128 MiB) is smaller than
  // one real tensor. Binding past the limit does not throw: the dispatch silently
  // becomes a no-op and the model loads "successfully" and computes zeros.
  const L = adapter.limits, cap = LARGEST();
  const requiredLimits = {
    maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, cap),
    maxBufferSize: Math.min(L.maxBufferSize, cap),
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
  };
  let device;
  try {
    device = await adapter.requestDevice({ requiredFeatures: caps.shaderF16 ? ["shader-f16"] : [], requiredLimits });
  } catch (e) {
    throw new GpuCapabilityError("device-error", String(e?.message || e));
  }
  // A validation error here is a bug, and unread it looks like silence. A lost device
  // otherwise surfaces as whatever unrelated call happens to run next. Both are kept
  // on the device so checkDeviceLost() can say what really happened.
  device.addEventListener?.("uncapturederror", (e) => { device.__lastValidationError = String(e.error?.message || e.error || e); });
  device.lost.then((info) => { device.__lost = info; }).catch(() => {});

  return { device, adapterInfo: adapter.info || null, caps: { ...caps, maxStorageBufferBindingSize: requiredLimits.maxStorageBufferBindingSize, maxBufferSize: requiredLimits.maxBufferSize } };
}

export function checkDeviceLost(device) {
  if (device?.__lost) {
    const lost = device.__lost;
    throw new Error(`GPU device lost (${lost.reason || "unknown"}): ${lost.message || "no detail"} — ` +
      "this worker cannot continue; it must be re-planned around.");
  }
}

// A load that failed because the device had already gone, in words someone can act on.
export function explainDeviceLoss(device, originalError) {
  const lost = device?.__lost;
  if (!lost) return originalError;
  const reason = lost.reason === "destroyed" ? "the device was destroyed" : "the GPU driver reported device loss";
  return new Error(`GPU allocation rejected while loading: ${reason} (${lost.message || "no further detail"}). ` +
    "This device pledged more than its GPU could actually hold — lower the capacity budget and try a smaller layer range.");
}
