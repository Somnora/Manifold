// Every answer that a page asks for comes late, each by a time of its own:
//
//   SLOW=1200 e2e/mock-checks.sh questions follow
//
// A check that reads the page after a fixed time passes on a quick computer and
// fails on a busy one, and a failure there keeps a finished change from main.
// This finds such a check here (Phase 617). A check that waits until the network
// is quiet needs less than SLOW=400: the pages ask something every two seconds.
import { chromium } from "playwright";

const most = Number(process.env.SLOW);
// Only data. The pages' own programs are there at once, as in the app.
const late = (route) =>
  ["fetch", "xhr"].includes(route.request().resourceType())
    ? new Promise((go) => setTimeout(go, Math.random() * most))
    : undefined;
// The page went away, or its routes were taken back, while the answer was late.
const over = (e) => {
  if (!/already handled|has been closed/.test(e.message)) throw e;
};

const slow = async (page) => {
  const route = page.route.bind(page);
  // What the check does not answer itself.
  await route(() => true, async (r) => {
    await late(r);
    await r.fallback().catch(over);
  });
  page.route = (url, handler, options) =>
    route(url, async (r, request) => {
      try {
        await late(r);
        await handler(r, request);
      } catch (e) {
        over(e);
      }
    }, options);
  return page;
};

const launch = chromium.launch.bind(chromium);
chromium.launch = async (options) => {
  const browser = await launch(options);
  const newPage = browser.newPage.bind(browser);
  browser.newPage = async (o) => slow(await newPage(o));
  const newContext = browser.newContext.bind(browser);
  browser.newContext = async (o) => {
    const context = await newContext(o);
    const another = context.newPage.bind(context);
    context.newPage = async () => slow(await another());
    return context;
  };
  return browser;
};
