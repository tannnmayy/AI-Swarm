// Keeping a graphics card at full speed while it waits for its turn.
//
// In a room a device computes for a few milliseconds and then waits for everyone else to
// do theirs, dozens of times a second. The driver of a graphics card takes that for idling
// and lowers the clock. On an RTX 3060 Laptop with 24 layers and 90 ms between turns the
// clock fell from 1,900 to about 550 MHz, and a turn took 26 ms instead of 11.
//
// What the driver looks at is whether the chip has something to do, not how much of it is
// busy. So between turns the chip is given a loop that runs on a single one of its cores
// and lasts about a millisecond. That holds the clock up, and a turn never waits longer
// than for the one or two such loops already queued.
//
// It costs power, so it runs only while an answer is being written, and only where it
// proves itself: the first time turns come out slower than this chip is known to be, the
// loop is switched on and the next turns are compared. Chips that do not speed up (one
// inside a processor, in our measurements) are never given it again.

const SLOWER = 1.25;           // a turn this much slower than at full speed: the chip dozes
const WORTH = 0.88;            // and the loop has to bring it down to this share at least
const SETTLE_MS = 1500;        // a clock takes about a second to climb
const LOOKS = 8;               // turns behind each verdict
const QUIET_MS = 1200;         // no turn for this long: the answer is over
const TASK_MS = 1, LANES = 2;

const middle = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];

export class Awake {
  // fullMs: how long a turn takes on this chip at full speed (measured right after loading)
  constructor(device, { fullMs = null, now = () => performance.now(), task = null } = {}) {
    this.device = device; this.fullMs = fullMs; this.now = now;
    this.state = "watching";                  // -> "trying" -> "on" | "useless"
    this.turns = []; this.last = -Infinity; this.lanes = 0; this.closed = false;
    this.task = task;                         // tests hand in their own
  }

  // A turn happened: a single token took `ms` on this device. Without a time (a prompt, a
  // run of guesses) it only says that work is under way.
  turn(ms = null) {
    if (this.closed) return;
    this.last = this.now();
    if (this.state === "on") return void this._run();
    if (this.state === "useless" || ms === null) return;
    if (this.state === "trying") {
      this._run();
      if (this.last - this.since < SETTLE_MS) return;
    }
    this.turns.push(ms);
    if (this.turns.length < LOOKS) return;
    const got = middle(this.turns);
    this.turns = [];
    if (this.state === "watching") {
      if (this.fullMs !== null && got < SLOWER * this.fullMs) return;
      this.before = got; this.state = "trying"; this.since = this.last;
      this._run();
    } else {
      this.after = got;
      this.state = got < WORTH * this.before ? "on" : "useless";
    }
  }

  _wanted() { return !this.closed && (this.state === "on" || this.state === "trying") && this.now() - this.last < QUIET_MS; }
  async _run() {
    if (this.lanes) return;
    this.lanes = LANES;
    try {
      this.task ||= await this._prepare();
      await Promise.all(Array.from({ length: LANES }, async () => { while (this._wanted()) await this.task(); }));
    } catch { this.closed = true; }           // a lost device; the engine reports that
    this.lanes = 0;
  }

  async _prepare() {
    const dev = this.device, U = GPUBufferUsage;
    const cell = dev.createBuffer({ size: 16, usage: U.STORAGE }), size = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    const module = dev.createShaderModule({ code: `
      struct Size { n: u32 }
      @group(0) @binding(0) var<storage, read_write> cell: array<f32>;
      @group(0) @binding(1) var<uniform> size: Size;
      @compute @workgroup_size(1) fn main() {
        var x = cell[0];
        for (var i = 0u; i < size.n; i++) { x = x * 1.0001 + 0.5; }
        cell[0] = x;
      }` });
    const pipe = await dev.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
    const bind = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: cell } }, { binding: 1, resource: { buffer: size } }] });
    const submit = () => {
      const enc = dev.createCommandEncoder(), p = enc.beginComputePass();
      p.setPipeline(pipe); p.setBindGroup(0, bind); p.dispatchWorkgroups(1); p.end();
      dev.queue.submit([enc.finish()]);
      return dev.queue.onSubmittedWorkDone();
    };
    this.buffers = [cell, size];
    let n = 20000, measured = -Infinity;
    const length = (v) => { n = Math.max(1000, Math.min(2e6, Math.round(v))); dev.queue.writeBuffer(size, 0, new Uint32Array([n])); };
    length(n);
    // How long the loop takes depends on the clock it is there to raise, so its length is
    // set again as that changes. Eight at once, timed together: one alone would mostly
    // measure the trip there and back.
    const fit = async () => {
      measured = this.now();
      const t = this.now();
      let done; for (let i = 0; i < 8; i++) done = submit();
      await done;
      length(n * TASK_MS / Math.max(0.02, (this.now() - t) / 8));
    };
    await fit();
    return () => (this.now() - measured > 5000 ? fit() : submit());
  }

  close() { this.closed = true; for (const b of this.buffers || []) b.destroy?.(); }
}
