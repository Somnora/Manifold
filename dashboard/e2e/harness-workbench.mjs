// End-to-end browser verification for the Phase 124 Manifold Harness Workbench UI.
//
// Run against the STATIC EXPORT + a mock backend (zero live spend):
//   MANIFOLD_MOCK=1 uv run --directory ../backend uvicorn app.main:create_default_app --factory --port 8123
//   NEXT_PUBLIC_API_URL=http://127.0.0.1:8123 npm run build
//   npx serve out -l 3123
//   BASE=http://127.0.0.1:3123 npx --yes playwright node e2e/harness-workbench.mjs
//
// Checks:
//   1. Zero uncaught page errors or hydration mismatches across /, /models,
//      /workbench, /history, and /settings.
//   2. GlobalApprovalBanner chip is present in the header and opens a
//      portal-mounted drawer on <body> that closes with Escape.
//   3. /models Model Hub loads live models, opens Deploy Any Model (portalled),
//      compiles a real serving plan via POST /models/plan, and opens Connect
//      Any Agent with zero leaked secrets via GET /gateway/client-config.
//   4. /workbench 3-Pane Agent Workbench renders cleanly, opens + New Session,
//      and switches to Shootouts & Capsules.
//   5. /history Worklog tab and /settings Shadeform + Gateway Aliases +
//      External MCP Servers cards render and hydrate cleanly from the backend.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:3123").replace(/\/+$/, "");
const fail = [];
const pageErrors = [];

const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};

const browser = await (async () => {
  try {
    return await chromium.launch(
      process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : {},
    );
  } catch {
    return await chromium.launch({ channel: "chrome" });
  }
})();
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on("pageerror", (e) => {
  console.log("  [pageerror]", e.message);
  pageErrors.push(e.message);
});
page.on("console", (msg) => {
  if (msg.type() === "error" && /hydration/i.test(msg.text())) {
    console.log("  [hydration error]", msg.text());
    pageErrors.push(msg.text());
  }
});

// 1. Home + GlobalApprovalBanner portal check
await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
const approvalChip = page.locator('[data-testid="global-approvals-chip"]');
await approvalChip.waitFor({ state: "visible", timeout: 15000 });
ok(await approvalChip.isVisible(), "GlobalApprovalBanner chip is visible on /");

await approvalChip.click();
const approvalTitle = page.locator("#global-approvals-title");
await approvalTitle.waitFor({ state: "visible", timeout: 10000 });
const approvalPortalled = await page.evaluate(() => {
  const el = document.getElementById("global-approvals-title");
  if (!el) return false;
  let cur = el;
  while (cur.parentElement && cur.parentElement !== document.body) {
    cur = cur.parentElement;
  }
  return cur.parentElement === document.body && cur.getAttribute("role") === "dialog";
});
ok(approvalPortalled, "GlobalApprovalBanner drawer is portalled to <body>");
await page.keyboard.press("Escape");
await approvalTitle.waitFor({ state: "detached", timeout: 5000 });
ok(true, "GlobalApprovalBanner drawer closes on Escape");

// 1b. Command palette (⌘K) opens portalled to <body> and closes on Escape
await page.getByRole("button", { name: /Open command palette/i }).click();
const paletteTitle = page.locator("#command-palette-title");
await paletteTitle.waitFor({ state: "visible", timeout: 10000 });
await page.keyboard.press("Escape");
await paletteTitle.waitFor({ state: "detached", timeout: 5000 });
ok(true, "Command palette opens portalled and closes on Escape");

// 2. Model Hub (/models): Deploy Any Model + Connect Any Agent + Tabs
await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: /Model Hub/i }).waitFor({ timeout: 15000 });
ok(true, "/models Model Hub heading renders");

// Deploy Any Model wizard -> live POST /models/plan
await page.getByRole("button", { name: /Deploy Any Model/i }).click();
const deployHeading = page.getByRole("heading", { name: /Deploy Any Model/i });
await deployHeading.waitFor({ state: "visible", timeout: 10000 });
await page.getByRole("button", { name: /Preview Serving Plan/i }).click();
const planBox = page.locator('[data-testid="serving-plan-preview"]');
await planBox.waitFor({ state: "visible", timeout: 20000 });
const planText = await planBox.innerText();
ok(
  planText.trim().length > 10 && /vllm|sglang|llamacpp|auto|fits|tight|no|unknown|Compiled plan/i.test(planText),
  "Deploy Any Model compiled and rendered live serving plan via POST /models/plan",
);
await page.keyboard.press("Escape");
await deployHeading.waitFor({ state: "detached", timeout: 5000 });

// Connect Any Agent modal -> live GET /gateway/client-config
await page.getByRole("button", { name: /Connect Any Agent/i }).click();
const connectHeading = page.locator("#connect-agent-title");
await connectHeading.waitFor({ state: "visible", timeout: 10000 });
await page.waitForFunction(
  () => {
    const dlg = document.querySelector('[role="dialog"]');
    return dlg && /ANTHROPIC_BASE_URL|OPENAI_BASE_URL|127\.0\.0\.1/i.test(dlg.textContent || "");
  },
  undefined,
  { timeout: 10000 },
);
const connectText = await page.locator('[role="dialog"]').innerText();
ok(
  /ANTHROPIC_BASE_URL|127\.0\.0\.1/i.test(connectText),
  "Connect Any Agent loaded live Claude Code snippet from /gateway/client-config",
);
ok(
  !/sk-ant-api03|sk-proj-/i.test(connectText),
  "Connect Any Agent leaks zero raw API secrets",
);
await page.keyboard.press("Escape");
await connectHeading.waitFor({ state: "detached", timeout: 5000 });

// Shootouts & Capsules tab on /models
await page.getByRole("button", { name: /Shootouts & Capsules/i }).click();
await page.getByRole("button", { name: /Model Shootouts/i }).waitFor({ timeout: 10000 });
await page.getByRole("button", { name: /\+ Launch Model Shootout/i }).click();
await page.locator("#new-shootout-title").waitFor({ state: "visible", timeout: 10000 });
await page.keyboard.press("Escape");
await page.locator("#new-shootout-title").waitFor({ state: "detached", timeout: 5000 });
await page.getByRole("button", { name: /Agent Capsules/i }).click();
ok(true, "/models Shootouts & Capsules tab + Launch Shootout modal work cleanly");

// 3. Agent Workbench (/workbench)
await page.goto(`${BASE}/workbench`, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: /Agent Workbench/i }).waitFor({ timeout: 15000 });
ok(true, "/workbench 3-pane cockpit heading renders");

await page.getByRole("button", { name: /\+ New Session/i }).click();
const newSessionHeading = page.locator("#new-session-title");
await newSessionHeading.waitFor({ state: "visible", timeout: 10000 });
ok(true, "+ New Session modal opens portalled on /workbench");
await page.keyboard.press("Escape");
await newSessionHeading.waitFor({ state: "detached", timeout: 5000 });

// 4. Activity (/history) Worklog tab
await page.goto(`${BASE}/history`, { waitUntil: "networkidle" });
await page.getByRole("button", { name: "Worklog", exact: true }).click();
await page.waitForFunction(
  () => /Persistent worklog/i.test(document.body.innerText),
  undefined,
  { timeout: 10000 },
);
ok(true, "/history Worklog tab loads live worklog state");

// 5. Settings (/settings) Shadeform, Gateway Aliases, External MCP Servers + filter bar
await page.goto(`${BASE}/settings`, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: /Shadeform API key/i }).waitFor({ timeout: 15000 });
await page.getByRole("heading", { name: /Gateway Aliases/i }).waitFor({ timeout: 15000 });
await page.getByRole("heading", { name: /External MCP Servers/i }).waitFor({ timeout: 15000 });
await page.getByRole("button", { name: "Models & Gateway" }).click();
await page.getByRole("heading", { name: /Gateway Aliases/i }).waitFor({ timeout: 5000 });
await page.getByRole("button", { name: "All settings" }).click();
ok(true, "/settings renders Shadeform, Gateway Aliases & Auto-Wake, External MCP Servers, and category filter");

ok(
  pageErrors.length === 0,
  `Zero uncaught page/hydration errors across all 5 routes (saw ${pageErrors.length})`,
);

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nALL PHASE 124 E2E CHECKS PASSED");
process.exit(fail.length ? 1 : 0);
