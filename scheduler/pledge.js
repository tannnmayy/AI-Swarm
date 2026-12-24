// How much memory should this device offer to lend, before its owner has touched the slider?
//
// A web page cannot ask. Browsers hide the size of a graphics card's memory so that sites
// cannot tell visitors apart by it, and asking the card by allocating until it refuses
// does not work either: Windows quietly moves the overflow into ordinary memory, and the
// first sign of trouble is an answer that crawls. What a page does get is the chip's maker
// and generation, the computer's memory rounded to a power of two, and the largest single
// buffer the browser will allow. This turns those into a number a person can accept
// without thinking about it, and a limit that keeps them out of trouble.
//
// Too low costs as much as too high. A room of four laptops lending a quarter of what
// they have cannot hold a model that would have been comfortable, so the default is what
// the device can give while still being usable, not a token contribution.

const GB = 2 ** 30;

// ---------------------------------------------------------------- what kind of chip

// Own memory (a graphics card), or a share of the computer's? true = shares, false = has
// its own, null = the browser's answer fits both. AMD sells the same generation as a
// card and inside laptop processors, and only the older ones can be told apart.
export function isIntegrated(caps = {}) {
  if (typeof caps.integrated === "boolean") return caps.integrated;
  const vendor = (caps.vendor || "").toLowerCase(), arch = (caps.architecture || caps.arch || "").toLowerCase();
  if (vendor.includes("nvidia")) return /tegra/.test(arch);
  if (vendor.includes("apple")) return true;
  if (vendor.includes("intel")) return !/hpg|12hp|alchemist|battlemage/.test(arch);
  if (/qualcomm|arm|img|samsung|broadcom/.test(vendor)) return true;
  if (vendor.includes("amd") || vendor.includes("ati")) {
    if (/gcn-?5|vega/.test(arch)) return true;       // Ryzen processors, by a wide margin
    if (/gcn|rdna-?1/.test(arch)) return false;
    return null;
  }
  return null;
}

// The least memory a card of each NVIDIA generation commonly ships with, in GB. A page
// sees "ampere", not "RTX 3060", so it plans for the small end and says it can go higher.
const NVIDIA_GB = { kepler: 2, maxwell: 2, pascal: 4, volta: 8, turing: 4, ampere: 6, lovelace: 6, blackwell: 8 };

// ---------------------------------------------------------------- the suggestion

// caps            { vendor, architecture, maxBufferSize, integrated?, memoryBytes? };
//                 memoryBytes is the card's real size, known only to the terminal client
// deviceMemoryGB  navigator.deviceMemory: rounded down to a power of two and capped (at 8
//                 in older Chromes, higher in current ones), absent in Safari and Firefox
// kind            "computer" | "phone" | "terminal"
export function suggestPledge({ caps = {}, deviceMemoryGB = null, kind = "computer" } = {}) {
  const ram = deviceMemoryGB > 0 ? deviceMemoryGB : null;
  const vendor = (caps.vendor || "").toLowerCase(), arch = (caps.architecture || caps.arch || "").toLowerCase();
  let def, max, why;

  if (kind === "phone") {
    if (vendor.includes("apple") || (!vendor && !ram)) {
      // Safari closes a tab that passes about 1.5 GB, and the page and its loading spikes
      // come out of the same allowance. Losing the tab loses the layers, so stay clear.
      def = 0.75; max = 1;
      why = "Safari closes a tab that uses more than about 1.5 GB, so a phone like this lends up to 1 GB.";
    } else {
      def = !ram ? 1 : ram >= 8 ? 1.5 : ram >= 4 ? 1 : 0.5;
      max = !ram ? 1.5 : ram >= 8 ? 2.5 : ram >= 4 ? 1.5 : 0.75;
      why = `${def} GB is what a phone${ram ? ` with ${ram} GB of memory` : ""} can lend without its browser closing the tab.`;
    }
  } else if (caps.memoryBytes > 0) {
    // The terminal client asks the driver, so there is nothing to guess: leave the screen
    // and other programs a share, and let the owner give nearly all of it.
    const card = caps.memoryBytes / GB;
    def = Math.max(0.5, card * 0.88 - 0.3); max = card * 0.96;
    why = `This graphics card has ${card.toFixed(card < 10 ? 1 : 0)} GB. ${fmt(def)} leaves some for the screen and other programs.`;
  } else if (isIntegrated(caps) === false) {
    const card = NVIDIA_GB[arch] || 6;
    def = card - Math.max(1, card * 0.12); max = 24;
    why = `Graphics cards of this generation have ${card} GB or more of their own. ${fmt(def)} suits the smallest; raise it if yours is larger.`;
  } else {
    // Shares the computer's memory. Windows lets such a chip use up to half of it, macOS
    // about two thirds, and whatever is lent is gone from every other program.
    const apple = vendor.includes("apple"), known = ram || 8;
    def = known * (apple ? 0.42 : 0.375);
    // An older Chrome says 8 for anything from 8 GB up, so leave room above it.
    max = ram && ram !== 8 ? known * (apple ? 0.66 : 0.5) : Math.max(8, known * 0.5);
    const memory = !ram ? "the computer's memory" : ram === 8 ? "the computer's memory, 8 GB or more" : `the computer's ${ram} GB of memory`;
    if (isIntegrated(caps)) {
      why = `This graphics chip shares ${memory}. ${fmt(def)} ${ram ? "leaves most of it for everything else" : "is safe on one with 8 GB; raise it if yours has more"}.`;
    } else {
      // Could be a card with its own memory. Suggest what is safe if it is not, and let the
      // owner of a big card say so.
      max = Math.max(max, 24);
      why = `${fmt(def)} is safe whether this graphics chip has its own memory or shares ${memory}. Raise it if you know the card has more.`;
    }
  }

  // The browser sorts GPUs into tiers and reports the tier's limits. One whose largest
  // buffer is small is a small GPU whatever else we think we know about it.
  if (caps.maxBufferSize > 0 && !(caps.memoryBytes > 0)) {
    const tier = Math.max(1, 12 * caps.maxBufferSize / GB);
    if (tier < max) max = tier;
    if (max < def) { def = max; why = `The browser limits this graphics chip to small buffers, so ${fmt(def)} is the most it can usefully lend.`; }
  }

  const step = 0.25;
  const round = (x) => Math.max(step, Math.round(x / step) * step);
  const d = round(def), m = Math.max(d, Math.floor(max / step) * step);
  return { defaultBytes: d * GB, maxBytes: m * GB, why };
}

// How much of the computer's own memory a page can keep experts in (scheduler/spill.js).
// Only next to a graphics card with memory of its own: a chip inside the processor already
// uses the computer's memory, and would pay for the same bytes twice.
export function suggestSpare({ caps = {}, deviceMemoryGB = null, kind = "computer" } = {}) {
  if (kind !== "computer" || isIntegrated(caps) !== false || !(deviceMemoryGB >= 8)) return null;
  // A browser reports 8 for anything from 8 GB up when it is an older one, so 8 is taken
  // at its word.
  return { ram: Math.min(12, deviceMemoryGB * 0.4) * GB, disk: false };
}

const fmt = (gb) => `${(Math.round(gb * 4) / 4).toString().replace(/\.0$/, "")} GB`;
