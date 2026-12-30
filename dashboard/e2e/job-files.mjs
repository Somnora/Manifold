// Can a job bring its files along from this computer, and its results back?
//
//   node e2e/job-files.mjs     (after npm run build; SHOTS=<folder> keeps screenshots)
//
// A job's script, recordings or dataset had to be on the filesystem already, and
// only a running machine could put them there. Now they are chosen in the job's
// form (components/BringAlong.tsx), and the backend puts them on the machine, a
// real SSH server here, before the job starts. What it writes can be copied here
// when it is done (components/JobResults.tsx).
import fs from "node:fs";
import path from "node:path";
import { ok, until, withSshBackend } from "./support/ssh-backend.mjs";

await withSshBackend("job-files", async ({ page, folder, base, shot }) => {
  const volume = path.join(folder, "box/lambda/nfs/manifold-data");
  const there = (name) => {
    const file = path.join(volume, name);
    return fs.existsSync(file) ? fs.readFileSync(file, "utf8") : null;
  };
  const mine = path.join(folder, "mine");
  const put = (root, name, text) => {
    fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
    fs.writeFileSync(path.join(root, name), text);
    return path.join(root, name);
  };
  const script = put(mine, "train.py", "print('new')\n");
  put(volume, "scripts/train.py", "print('old')\n");

  // Chrome's own dialog for folders cannot be used from here. Without it the
  // page opens an <input>, which can.
  await page.addInitScript(() => delete window.showDirectoryPicker);
  const sent = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().includes("/job-files")) sent.push(r.url());
  });
  await page.goto(`${base}/jobs`, { waitUntil: "domcontentloaded" });
  const template = page.locator("select").first();
  const named = (name) => page.locator(`[name="${name}"]`);
  const choose = async (name, field) => {
    await template.locator(`option[value="${name}"]`).waitFor({ state: "attached" });
    await template.selectOption(name);
    await named(field).waitFor();
  };
  // The field's own part of the form.
  const of = (field) => page.locator("div", { has: named(field) }).last();
  const queue = () => page.getByRole("button", { name: "Queue job" }).click();
  const queued = (text) => page.getByText(text).waitFor().then(() => true, () => false);

  await choose("script-run", "script");
  await of("script").locator('input[type="file"]').setInputFiles(script);
  ok(await named("script").inputValue() === "train.py", "a chosen file fills in the field");
  ok(await of("script").getByText("train.py, 13.0 B, comes from this computer with the job.").isVisible(),
     "and the form says that it comes along", await of("script").innerText());
  ok(sent.length === 0, "nothing is sent before the job is queued");
  await shot("chosen");

  // The job is refused for another reason. The file is not sent again.
  await named("args").fill("it's").catch(() => {});
  await page.route("**/tasks", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({ status: 422, json: { detail: "Not like that." } })
      : route.fallback());
  await queue();
  await page.getByText("Not like that.").waitFor();
  await page.unroute("**/tasks");
  await named("args").fill("");
  await queue();
  ok(await queued(/scripts\/train\.py will be put on its filesystem before it starts/),
     "a queued job says where its file goes");
  ok(sent.length === 1, "a file is sent once, also when the job was refused at first", String(sent.length));
  await until("the script on the machine", () => there("scripts/train.py") === "print('new')\n");
  const beside = fs.readdirSync(path.join(volume, "scripts")).filter((n) => n.startsWith("train-before-"));
  ok(beside.length === 1 && there(`scripts/${beside[0]}`) === "print('old')\n",
     "the file that had the name before is kept under another", beside.join(" "));
  ok(await queued(/Came with it: scripts\/train\.py/), "the job's card names it");
  await shot("queued");

  // A file that no field names, such as the data that a config names. It has
  // its own place, which can be changed.
  await choose("script-run", "script");
  const others = page.locator("[data-more-files]");
  await others.locator('input[type="file"]').setInputFiles(put(mine, "rows.jsonl", "{}\n"));
  const place = others.locator("input:not([type=file])");
  ok(await place.inputValue() === "datasets/rows.jsonl", "a file that no field names has a place of its own", await place.inputValue());
  await place.fill("../rows.jsonl");
  await named("script").fill("train.py");
  await queue();
  ok(await page.getByText(/\.\.\/rows\.jsonl/).first().waitFor().then(() => true, () => false) && there("../rows.jsonl") === null,
     "a place outside of the filesystem is refused");
  await place.fill("datasets/mine/rows.jsonl");
  await queue();
  await until("the rows on the machine", () => there("datasets/mine/rows.jsonl") === "{}\n");

  // Several files into a folder, whose name stays as it was typed.
  await choose("whisper-batch", "input_dir");
  const input = of("input_dir").locator('input[type="file"]');
  await input.first().setInputFiles([put(mine, "a.mp3", "a"), put(mine, "b.mp3", "b")]);
  ok(await named("input_dir").inputValue() === "inbox" &&
     await of("input_dir").getByText("2 files, 2.0 B, comes").isVisible(),
     "several files go into the folder of the field", await of("input_dir").innerText());
  await of("input_dir").getByRole("button", { name: "Leave it out" }).click();
  ok(await of("input_dir").getByRole("button", { name: "Choose files" }).isVisible(),
     "and can be left out again");
  await input.first().setInputFiles([path.join(mine, "a.mp3"), path.join(mine, "b.mp3")]);
  await queue();
  ok(await queued(/2 files will be put on its filesystem/), "the job is queued with both");
  await until("both on the machine", () => there("inbox/a.mp3") === "a" && there("inbox/b.mp3") === "b");

  // A whole folder, in place of one of that name.
  put(volume, "talks/old.mp3", "old");
  put(mine, "talks/day 1/x.mp3", "x");
  put(mine, "talks/y.mp3", "y");
  put(mine, "talks/.env", "KEY=1");
  await of("input_dir").getByRole("button", { name: "Leave it out" }).click();
  await input.nth(1).setInputFiles(path.join(mine, "talks"));
  await until("the folder in the form", async () => await named("input_dir").inputValue() === "talks");
  const said = await of("input_dir").innerText();
  ok(said.includes("talks/ (2 files), 2.0 B, comes") && said.includes("Not sent: .env"),
     "a folder fills in the field, and says what is not sent", said);
  await shot("folder");
  await queue();
  await until("the folder on the machine", () => there("talks/day 1/x.mp3") === "x" && there("talks/y.mp3") === "y");
  const talks = fs.readdirSync(volume).filter((n) => n.startsWith("talks"));
  ok(there("talks/old.mp3") === null && talks.length === 2 && there(`${talks[1]}/old.mp3`) === "old",
     "it is not mixed with the folder of that name, which is kept", talks.join(" "));

  // And back: what the job writes comes to this computer.
  const back = page.locator('[name="copy_results"]');
  const results = path.join(folder, "results");
  ok(!fs.existsSync(results), "nothing was copied for the jobs that did not ask for it");
  await choose("vllm-serve", "model_id");
  ok(await back.count() === 0, "a server, which has no end, does not offer it");
  await choose("script-run", "script");
  ok(!(await back.isChecked()), "a job on a machine that goes on copies nothing by itself");
  const running = page.getByRole("radio", { name: /On a machine that is running/ });
  const own = page.getByRole("radio", { name: /only for this job/ });
  ok(await running.isChecked() && !(await own.isChecked()), "no GPU is rented for a job unasked");
  await own.check();
  ok(await back.isChecked() && await page.getByText("Its machine is ended after that").isVisible(),
     "one with a machine of its own does, and says what that costs");
  await back.scrollIntoViewIfNeeded();
  await shot("own-machine");
  await running.check();
  ok(await page.getByLabel("Region").count() === 0, "back on a running machine nothing is asked about a new one");
  await back.check();
  await named("script").fill("train.py");
  await queue();
  const line = page.getByText(/files? \(.*\) on this computer:/);
  await line.waitFor();
  await line.scrollIntoViewIfNeeded();
  const [copied] = fs.readdirSync(results);
  ok((await line.innerText()).includes(path.join(results, copied)), "the job's card says where they are", await line.innerText());
  const [run] = fs.readdirSync(path.join(results, copied, "outputs"));
  ok(fs.readFileSync(path.join(results, copied, "outputs", run, "model.bin"), "utf8") === "weights",
     "and there they are");
  // Finder itself is not opened by a check.
  const shown = [];
  await page.route("**/this-computer", (route) => route.fulfill({ json: { shows_folders_in: "Finder" } }));
  await page.route("**/this-computer/show", (route) => {
    shown.push(route.request().postDataJSON().path);
    return shown.length === 1
      ? route.fulfill({ json: { shown: shown[0] } })
      : route.fulfill({ status: 409, json: { detail: "It is not there any more." } });
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  const show = page.getByRole("button", { name: "Show in Finder" });
  await show.click();
  ok(await until("the folder", () => shown[0] === path.join(results, copied)), "and one click shows them in Finder");
  await show.click();
  await page.getByText("It is not there any more.").waitFor();
  ok(shown.length === 2, "or says why not");
  await shot("results");
  // The first job, which is the last in the list, brought train.py.
  await page.getByRole("button", { name: "Record", exact: true }).last().click();
  const record = page.getByRole("dialog");
  await record.getByText("Came with it", { exact: true }).waitFor();
  ok(await record.getByText("scripts/train.py", { exact: true }).count() === 1
       && await record.getByRole("button", { name: "Run it again" }).isEnabled(),
     "its record names what came with it, and offers to run it again");
  ok(await record.getByText(/^gpu_1x_a10 .* with the filesystem manifold-data$/).count() === 1
       && await record.getByText("Script file: train.py", { exact: true }).count() === 1
       && !/[{}]/.test(await record.innerText()),
     "and says in words where it ran and with which settings");
  await shot("record");
});
