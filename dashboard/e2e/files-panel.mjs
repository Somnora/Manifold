// Do the GPU chart and the file browser say what is on the machine, and only that?
//
//   node e2e/files-panel.mjs        (after npm run build; SHOTS=<folder> keeps screenshots)
//
// One instance is a real SSH server on this machine, and Manifold's program
// really runs there (support/ssh_backend.py). In the middle its Python breaks.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { ok, withSshBackend } from "./support/ssh-backend.mjs";

await withSshBackend("files-panel", async ({ page, folder, base, tell, shot }) => {
  const volume = path.join(folder, "box/lambda/nfs/manifold-data");
  const strange = "it's <b>größe $HOME.txt";
  fs.mkdirSync(path.join(volume, "models"));
  fs.writeFileSync(path.join(volume, "models/big.bin"), Buffer.alloc(3 * 1024 * 1024));
  fs.writeFileSync(path.join(volume, strange), "12345");
  fs.symlinkSync(path.join(volume, "models"), path.join(volume, "latest"));

  await page.goto(base, { waitUntil: "domcontentloaded" });
  const text = async () => (await page.locator("body").innerText()).replace(/\s+/g, " ");
  await page.getByText("GPU 0: NVIDIA A10").waitFor({ timeout: 30000 });
  ok(/87\.0%/.test(await text()) && /8\.0 \/ 24\.0 GiB/.test(await text()), "the chart shows the readings");
  ok(/GPU 1: NVIDIA GH200 unknown .*Compute unknown/i.test(await text()),
     "what the driver does not know is unknown", (await text()).match(/GPU 1:.{0,120}/)?.[0]);

  await page.getByRole("button", { name: "Browse", exact: true }).first().click();
  const row = (name) => page.getByRole("row").filter({ hasText: name });
  await page.getByRole("button", { name: "manifold-data/", exact: true }).click();
  await row(strange).waitFor();
  ok((await row(strange).innerText()).includes("5.0 B"), "a file has its name and its size", await row(strange).innerText());
  await shot("browse");
  // What one can do with a file was there for the mouse only.
  await page.mouse.move(0, 0);
  await page.getByRole("button", { name: "Up", exact: true }).focus();
  const reached = async () => page.evaluate(() => {
    const at = document.activeElement;
    return at.closest("tr") && at.textContent === "Download"
      ? getComputedStyle(at.parentElement).opacity : "";
  });
  for (let i = 0; i < 40 && !(await reached()); i++) await page.keyboard.press("Tab");
  ok(await reached() === "1", "the Tab key gets to a file's buttons, and they show then");
  // The list was 384 px in a pane of less: two scroll bars, and its end below
  // the edge of the window.
  const [pane, list] = await row(strange).evaluate((r) => {
    const list = r.closest("table").parentElement;
    const pane = list.parentElement.parentElement;
    return [pane.scrollHeight - pane.clientHeight,
            pane.getBoundingClientRect().bottom - list.getBoundingClientRect().bottom];
  });
  ok(pane <= 0 && list >= 0 && list < 30, `the list fills the pane (${pane}, ${list})`);
  // A folder comes as one archive. What cannot be had is said in the page: the
  // answer used to take the page's place, and the app has no way back.
  const press = async (name, button) => {
    await row(name).hover();
    await row(name).getByRole("button", { name: button }).click();
  };
  const [archive] = await Promise.all([page.waitForEvent("download"), press("models", ".tar.gz")]);
  await page.getByText("The download has started.").waitFor();
  const saved = path.join(folder, "models.tar.gz");
  await archive.saveAs(saved);
  ok(archive.suggestedFilename() === "models.tar.gz" &&
     execFileSync("tar", ["-xzOf", saved, "models/big.bin"], { maxBuffer: 1 << 23 }).equals(Buffer.alloc(3 * 1024 * 1024)),
     "a folder comes with all that is in it", archive.suggestedFilename());
  fs.chmodSync(path.join(volume, "models/big.bin"), 0);
  await press("models", ".tar.gz");
  await page.getByText("big.bin cannot be read by the login user").waitFor();
  ok(await row(strange).isVisible(), "one that cannot be read is named, and the page stays");
  await shot("refused-download");
  fs.chmodSync(path.join(volume, "models/big.bin"), 0o644);
  fs.renameSync(path.join(volume, strange), path.join(volume, "gone"));
  await press(strange, "Download");
  await page.getByText("not found on the instance").waitFor();
  ok(await row(strange).isVisible(), "so is a file that is gone");
  fs.renameSync(path.join(volume, "gone"), path.join(volume, strange));

  await page.getByRole("button", { name: "Sizes", exact: true }).click();
  await page.getByText("3.0 MB · 1 file").waitFor();
  ok(true, "a folder has the size of all that is in it");

  await row("latest").hover();
  await row("latest").getByRole("button", { name: "Delete" }).click();
  await page.getByText("Delete latest?").getByRole("button", { name: "Delete" }).or(
    page.locator("div.bg-red-50 button", { hasText: "Delete" })).first().click();
  await page.getByText("Deleted latest").waitFor();
  ok(fs.existsSync(path.join(volume, "models/big.bin")) && !fs.existsSync(path.join(volume, "latest")),
     "deleting a link leaves what it points to");

  // "Delete models/?" is about the models/ of the folder it was asked in. The
  // next folder has one too, and it was that one that was deleted.
  fs.mkdirSync(path.join(volume, "old/models"), { recursive: true });
  fs.writeFileSync(path.join(volume, "old/models/only-copy.bin"), "1");
  await page.getByRole("button", { name: "Browse", exact: true }).last().click();
  await page.getByRole("button", { name: "/", exact: true }).click();
  await page.getByRole("button", { name: "manifold-data/", exact: true }).click();
  await row("old").waitFor();
  await press("models", "Delete");
  const question = page.locator("div.bg-red-50", { hasText: "everything inside it" });
  ok(/\/lambda\/nfs\/manifold-data\/models\//.test(await question.innerText()),
     "the question names the whole path", await question.innerText());
  const seen = await question.evaluate((q) => {
    const { left, top, width, height } = q.getBoundingClientRect();
    return q.contains(document.elementFromPoint(left + width / 2, top + height / 2));
  });
  ok(seen, "and stands where it can be seen without scrolling");
  await shot("delete-question");
  await page.getByRole("button", { name: "old/", exact: true }).click();
  await row("models").waitFor();
  await page.waitForFunction(() => !document.body.innerText.includes("Loading…"));
  await question.getByRole("button", { name: "Delete" }).click({ timeout: 1000 }).catch(() => {});
  await page.waitForTimeout(500);
  ok(fs.existsSync(path.join(volume, "old/models/only-copy.bin")),
     "it cannot be answered in another folder, where it would delete another one");
  await page.getByRole("button", { name: "/", exact: true }).click();
  await row("manifold-data").waitFor();

  // The stream of readings ends when the backend is restarted or this computer
  // slept. The chart said "no readings" from then on, until a reload.
  const later = await page.context().browser().newPage();
  await later.clock.install();
  let streams = 0;
  await later.routeWebSocket(/\/metrics\/stream/, (ws) => {
    streams += 1;
    if (streams === 1) ws.close();
    else ws.connectToServer();
  });
  await later.goto(base, { waitUntil: "domcontentloaded" });
  await later.getByText("No GPU readings from this machine.").waitFor();
  await later.clock.fastForward(11000);
  ok(await later.getByText("GPU 0: NVIDIA A10").waitFor({ timeout: 8000 }).then(() => true, () => false),
     "the chart connects again after the stream ended", `${streams} stream(s)`);
  await later.close();

  // A launch's script failed: the card leads to the end of its log, and to that
  // of no other command (Phase 233). The reason stands there, and stays in the
  // history when the machine is gone (Phase 411).
  const failed = await page.context().browser().newPage();
  const runs = ["d00000000001", "d00000000002"].map((handle) => ({
    handle, command: "true", note: "a run", started_at: "2026-12-26T00:00:00Z",
    exited_at: "2026-12-26T00:00:01Z", exit_code: 1 }));
  const script = { state: "exited", exit_code: 1, handle: runs[1].handle,
    reason: "Its log says: E: Unable to locate package nobody" };
  await failed.route(/\/instances$/, async (route) => {
    const answer = await route.fetch();
    const fleet = await answer.json();
    fleet.instances[0].bootstrap = script;
    await route.fulfill({ response: answer, json: fleet });
  });
  await failed.route((url) => url.pathname === "/launches", async (route) => {
    const answer = await route.fetch();
    const { launches } = await answer.json();
    await route.fulfill({ response: answer, json: { launches: [
      { ...launches[0], id: "gone", status: "terminated", bootstrap: script }] } });
  });
  await failed.route(/\/detached$/, (route) => route.fulfill({ json: { detached: runs } }));
  await failed.route(/\/detached\/d0/, (route) => route.fulfill({ json: {
    ...runs[0], handle: route.request().url().slice(-12), state: "exited",
    log_tail: `the log of ${route.request().url().slice(-12)}` } }));
  await failed.goto(base, { waitUntil: "domcontentloaded" });
  ok(await failed.getByText(script.reason).waitFor().then(() => true, () => false),
     "the card says why a launch script failed");
  await failed.getByRole("button", { name: "See its log" }).click();
  await failed.getByText(`the log of ${runs[1].handle}`).waitFor();
  ok(!(await failed.getByText(`the log of ${runs[0].handle}`).count()),
     "a launch script that failed leads to its own log");
  if (process.env.SHOTS) await failed.screenshot({ path: path.join(process.env.SHOTS, "files-panel-script.png") });
  await failed.goto(`${base}/history`, { waitUntil: "domcontentloaded" });
  await failed.getByText("script failed").click();
  ok(await failed.getByText(script.reason).waitFor().then(() => true, () => false),
     "and so does the history, for a machine that is gone");
  await failed.close();

  // The machine stops answering. Rows of one folder must not stand under
  // another one's name, and an unknown folder is not an empty one.
  tell("silent");
  await page.locator("select").filter({ hasText: "ephemeral" }).selectOption("ephemeral");
  await page.getByText("What is in this folder is not known.").waitFor({ timeout: 30000 });
  ok(/gave no usable answer: python3: broken/.test(await text()), "it says what the machine said");
  ok(!(await row("manifold-data").count()) && !(await row("models").count()) && !/Empty directory/.test(await text()),
     "and shows neither old rows nor an empty folder");
  await shot("silent");
  tell("answer");
  await page.getByRole("button", { name: "Try again" }).click();
  await page.getByText("Empty directory.").waitFor();
  ok(true, "asked again, it says that the scratch disk is empty");

  // The answer about the first folder comes after the one about the second.
  let release;
  const held = new Promise((r) => (release = r));
  await page.route("**/files/list?*persistent*", async (route) => {
    await held;
    await route.continue();
  });
  await page.locator("select").filter({ hasText: "ephemeral" }).selectOption("persistent");
  await page.getByText("Loading…").waitFor();
  await page.locator("select").filter({ hasText: "ephemeral" }).selectOption("ephemeral");
  await page.getByText("Empty directory.").waitFor();
  const late = page.waitForResponse((r) => r.url().includes("root_name=persistent"));
  release();
  await late;
  await page.waitForTimeout(300);
  ok(await page.getByText("Empty directory.").isVisible(), "a late answer about another folder changes nothing");
});
