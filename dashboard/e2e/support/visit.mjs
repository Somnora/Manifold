// Open a page and wait until it runs.
//
// The pages are complete HTML, so a button can be seen before the program behind
// it is there, and a click then is lost: not-loaded.mjs failed four times in ten
// on a busy Mac. A page asks for its data once it runs. `asksFor` is the path of
// something that the part to be clicked, or one beside it, asks for.
export const visit = async (page, url, asksFor) => {
  await page.goto("about:blank");       // what the page before still asks for says nothing
  const asked = page.waitForRequest((r) => new URL(r.url()).pathname === asksFor);
  await page.goto(url, { waitUntil: "domcontentloaded" });
  await asked;
};
