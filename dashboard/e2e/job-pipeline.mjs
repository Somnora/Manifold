// The Job pipeline, measured in a real browser.
//
//   npm run build && python3 e2e/serve-export.py 3000
//   TOK=<MANIFOLD_API_TOKEN> npx --yes playwright@1.62 node e2e/job-pipeline.mjs
//
// Port 3000 specifically: below that the export talks to localhost:8000,
// on any other port it calls ITSELF for the API and renders no jobs.
// Needs a backend with tasks in it - mock mode is fine.
//
// The graph draws the jobs that run after one another, and only those (Phase
// 641): with all of them in it, 43 jobs were a column that did not fit, and
// 300 were a grid that nobody could read.
import { chromium } from "playwright";
const fail = [];
const ok = (c, m) => { console.log(`${c ? "PASS" : "FAIL"}  ${m}`); if (!c) fail.push(m); };

const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1440, height: 1000 } });
// The static export talks to the real backend on :8000, which enforces a
// token; seed it the way TokenGate does so the panel gets real data.
const tok = process.env.TOK;
await p.addInitScript((t) => localStorage.setItem("manifold-api-token:http://localhost:8000", t), tok);
await p.goto("http://localhost:3000/jobs", { waitUntil: "networkidle" });
await p.getByRole("button", { name: "Show as a graph" }).click();
await p.waitForTimeout(4000);

// What the backend says exists - the check measures the UI against the
// DATA, not against a number hardcoded from the author's machine.
const api = process.env.API || "http://localhost:8000";
const expected = await p.evaluate(async (base) => {
  // Same credential the app's own client sends. A bare fetch got 401 and
  // reported "0 tasks" while the UI happily showed 43 - the check calling
  // the product a liar because the check was the one unauthenticated.
  const token = localStorage.getItem(`manifold-api-token:${base}`) || "";
  const r = await fetch(`${base}/tasks`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  const tasks = (await r.json()).tasks ?? [];
  const later = tasks.filter((t) => (t.depends_on ?? []).length > 0);
  return {
    total: tasks.length,
    arrows: later.reduce((n, t) => n + t.depends_on.length, 0),
    drawn: new Set(later.flatMap((t) => [t.id, ...t.depends_on])).size,
  };
}, api);
console.log("  backend reports:", JSON.stringify(expected));
ok(expected.drawn > 0 && expected.total > expected.drawn,
   "precondition: some jobs run after one another, and some do not");

const canvas = p.locator(".react-flow").first();
await canvas.waitFor({ timeout: 20000 });
await canvas.scrollIntoViewIfNeeded();
await p.waitForTimeout(1200);   // let the re-fit animation settle
const box = await canvas.boundingBox();

const geom = await p.evaluate(() => {
  const nodes = [...document.querySelectorAll(".react-flow__node")];
  const vp = document.querySelector(".react-flow__viewport");
  const pane = document.querySelector(".react-flow__pane");
  const pr = pane.getBoundingClientRect();
  const buttons = document.querySelector(".react-flow__controls").getBoundingClientRect();
  const rects = nodes.map((n) => n.getBoundingClientRect());
  const inside = rects.filter(
    (r) => r.top >= pr.top - 2 && r.bottom <= pr.bottom + 2 &&
           r.left >= pr.left - 2 && r.right <= pr.right + 2);
  const xs = new Set(nodes.map((n) => Math.round(parseFloat(n.style.transform.match(/translate\(([-\d.]+)px/)?.[1] ?? "0"))));
  return {
    count: nodes.length,
    inside: inside.length,
    distinctColumns: xs.size,
    transform: vp.style.transform,
    edges: document.querySelectorAll(".react-flow__edge").length,
    markers: document.querySelectorAll("marker").length,
    minimaps: document.querySelectorAll(".react-flow__minimap").length,
    underButtons: rects.filter((r) => r.left < buttons.right && r.right > buttons.left &&
                                      r.top < buttons.bottom && r.bottom > buttons.top).length,
  };
});
console.log("  geometry:", JSON.stringify(geom));

ok(geom.count === expected.drawn,
   `every job with an arrow is drawn, and no other (${geom.count}/${expected.drawn})`);
ok(geom.inside === geom.count,
   `every node is inside the canvas (${geom.inside}/${geom.count}) - nothing clipped`);
ok(geom.underButtons === 0, `no job lies under the zoom buttons (${geom.underButtons})`);
ok(geom.distinctColumns > 1, `what runs later has a column of its own (${geom.distinctColumns})`);
ok(geom.edges === expected.arrows, `each arrow is drawn (${geom.edges}/${expected.arrows})`);
ok(geom.markers > 0, "and has a head");

// The minimap must not be an opaque slab over the jobs.
const hasMinimap = await p.locator(".react-flow__minimap").count() > 0;
const mm = hasMinimap
  ? await p.locator(".react-flow__minimap").first().boundingBox()
  : null;
if (mm) {
  const frac = (mm.width * mm.height) / (box.width * box.height);
  console.log(`  minimap covers ${(frac * 100).toFixed(1)}% of the canvas`);
  ok(frac < 0.10, "minimap is small enough not to cover the graph");
} else ok(true, "no minimap needed at this size");

try {
  await canvas.screenshot({ path: process.env.SHOT || "pipeline.png" });
} catch (e) {
  console.log("  (screenshot skipped:", e.message.split("\n")[0], ")");
}
await b.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nALL CHECKS PASSED");
process.exit(fail.length ? 1 : 0);
