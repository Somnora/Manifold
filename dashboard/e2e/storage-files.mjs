// Files go to a filesystem and come from it on the Storage page, while no
// machine runs: chosen, sent, seen in the list, replaced only after a yes,
// and downloaded byte for byte.
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/storage-files.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg, seen = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || !seen ? "" : `: ${seen}`}`);
  if (!cond) fail.push(msg);
};

const mine = fs.mkdtempSync(path.join(os.tmpdir(), "storage-files-"));
const put = (name, content) => {
  const file = path.join(mine, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
  return file;
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1320, height: 880 } });
page.setDefaultTimeout(20000);
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));

const box = page.locator("[data-storage-upload]");
const [files, folder] = [0, 1].map((i) => box.locator('input[type="file"]').nth(i));
const into = box.getByLabel("Upload from this computer into");
const where = page.getByRole("navigation", { name: "Folder" });
const row = (key) => page.locator("tr", { has: page.getByRole("cell", { name: key, exact: true }) });
const open = (name) => page.getByRole("button", { name, exact: true }).click();
const said = (text) => box.getByText(text).waitFor();
const comes = async (key) => {
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    row(key).getByRole("button", { name: "Download" }).click(),
  ]);
  return { name: download.suggestedFilename(), text: fs.readFileSync(await download.path(), "utf8") };
};
const withoutKeys = async () => {
  const status = await (await fetch(`${BASE}/settings/status`)).json();
  const is = { ...status, mock: false, lambda_configured: true, s3_configured: false };
  const machine = { id: "i-1", name: "box", status: "active", connection_state: "connected",
    region: "us-east-1", instance_type: "gpu_1x_a10", gpu_description: "A10 (24 GB PCIe)",
    hourly_rate_usd: 1.29, provider: "lambda", filesystems: ["manifold-data"] };
  const asked = [], keys = [];
  await page.route(`${BASE}/settings/status`, (route) => route.fulfill({ json: is }));
  await page.route(`${BASE}/instances`, (route) => route.fulfill({ json: {
    instances: [machine], clouds_not_answering: [], turned_off: [] } }));
  await page.route(`${BASE}/settings/s3-keys`, (route) => {
    keys.push(route.request().postDataJSON());
    is.s3_configured = true;
    return route.fulfill({ json: { saved: true, validated: true, note: "they open it" } });
  });
  page.on("request", (r) => {
    if (r.url().includes("/storage/f") && !is.s3_configured) asked.push(r.url());
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  return { box: page.locator("[data-without-keys]"), asked, keys };
};
const shot = (name) =>
  process.env.SHOTS && page.screenshot({ path: path.join(process.env.SHOTS, `storage-${name}.png`) });

try {
  await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  await into.waitFor();
  ok(await into.inputValue() === "datasets/", "the folder that jobs read from is proposed");

  // One file, there and back.
  const name = "rows #1 of 100% ü.jsonl"; // (a browser saves a "?" as "_")
  await files.setInputFiles(put(name, "one\n"));
  await said(`Uploaded ${name} to datasets/${name}.`);
  await row(name).waitFor();
  ok(/^manifold-data\s*\/\s*datasets$/.test((await where.innerText()).trim()),
     "a file is sent, and the page shows the folder it is in", await where.innerText());
  const came = await comes(name);
  ok(came.name === name && came.text === "one\n", "it comes back as it was", JSON.stringify(came));
  await shot("sent");

  // The same name again.
  put(name, "two\n");
  await files.setInputFiles(path.join(mine, name));
  const question = page.getByRole("dialog");
  await question.getByText(`manifold-data has datasets/${name} already (4.0 B,`).waitFor();
  await shot("question");
  await question.getByRole("button", { name: "Send nothing" }).click();
  await said("Nothing was sent.");
  ok((await comes(name)).text === "one\n", "after a no the file there stays");
  await files.setInputFiles(path.join(mine, name));
  await question.getByRole("button", { name: "Replace", exact: true }).click();
  await said(`Uploaded ${name} to`);
  ok((await comes(name)).text === "two\n", "after a yes the new one is there");

  // A folder, with what must stay here.
  put("talks/day 1/x.txt", "x");
  put("talks/y.txt", "y");
  put("talks/.env", "KEY=1");
  await into.fill(" models ");
  ok((await box.innerText()).includes("/lambda/nfs/manifold-data/models/"),
     "it says where that is on a machine");
  await folder.setInputFiles(path.join(mine, "talks"));
  await said("Uploaded talks/ to models/talks/.");
  ok(/2\.0 B in 2 files/.test(await row("talks/").innerText()), "a folder says how much is in it");
  const packed = await comes("talks/");
  ok(packed.name === "talks.tar" && packed.text.includes("talks/day 1/x.txt") && packed.text.length % 512 === 0,
     "and comes as one file", packed.name);
  await open("talks/");
  await row("y.txt").waitFor();
  ok(await row("day 1/").count() === 1 && await row(".env").count() === 0
     && await into.inputValue() === "models/talks/" && (await box.innerText()).includes("Not sent: .env"),
     "a folder arrives with its folders, and without its .env");

  // Found from above by a part of its name, and the folder deleted as a whole (Phase 647).
  await open("manifold-data");
  await row("models/").waitFor();
  const find = page.getByLabel("Find a file");
  await find.fill("X.TX");
  await row("models/talks/day 1/x.txt").waitFor();
  ok(await page.getByRole("button", { name: "Download", exact: true }).count() === 1, "a file is found in whatever folder it is");
  await find.fill("");
  await open("models/");
  const gone = async (answer) => {
    await row("talks/").getByRole("button", { name: "Delete" }).click();
    await question.getByText("Delete models/talks/ and all that is in it?").waitFor();
    const text = await question.innerText();
    await question.getByRole("button", { name: answer }).click();
    return text;
  };
  const warned = await gone("Keep it");
  ok(warned.includes("2 files, 2.0 B. They cannot be brought back.") && await row("talks/").count() === 1,
     "before a folder is deleted one reads what is in it", warned);
  await shot("folders");
  await gone("Delete the folder");
  await page.getByText("Deleted models/talks/: 2 files, 2.0 B.").waitFor();
  await row("talks/").waitFor({ state: "detached" });
  ok(await row("llama-3-8b/").count() === 1, "then that one is gone, and the others are there");

  // What a link asks for (Phase 649), and a link to what is not here.
  await page.goto(`${BASE}/storage?filesystem=manifold-data&folder=models%2Fllama-3-8b%2F`, { waitUntil: "domcontentloaded" });
  await row("model.safetensors").waitFor();
  ok(/models\s*\/\s*llama-3-8b$/.test((await where.innerText()).trim()), "a link opens a folder", await where.innerText());
  await page.goto(`${BASE}/storage?filesystem=seeds&folder=outputs%2F`, { waitUntil: "domcontentloaded" });
  await page.getByText("Lambda has no filesystem named seeds.").waitFor();
  await row("models/").waitFor();
  ok((await where.innerText()).trim() === "manifold-data", "and says when its filesystem is not here", await where.innerText());

  // A text file is read and changed in the page (Phase 663).
  await into.fill("configs/");
  await files.setInputFiles(put("train.yaml", "micro_batch_size: 4\r\nlr: 1\r\n"));
  await said("Uploaded train.yaml to configs/train.yaml.");
  await open("train.yaml");
  const dialog = page.getByRole("dialog", { name: "configs/train.yaml" });
  const inside = dialog.getByLabel("What is in the file");
  const save = dialog.getByRole("button", { name: "Save", exact: true });
  await inside.waitFor();
  ok(await inside.inputValue() === "micro_batch_size: 4\nlr: 1\n" && await save.isDisabled(), "a text file opens in the page");
  await shot("text");
  await inside.fill("micro_batch_size: 2\nlr: 1\n");
  await page.keyboard.press("Escape");
  const closing = page.getByRole("dialog", { name: "Close it without saving?" });
  await closing.waitFor();
  await page.keyboard.press("Escape");
  await closing.waitFor({ state: "detached" });
  await page.waitForTimeout(300);
  ok(await closing.count() === 0 && await inside.inputValue() === "micro_batch_size: 2\nlr: 1\n",
     "what was changed is not lost by a key, and the question is asked once");
  await save.click();
  await dialog.getByText("Saved as configs/train.yaml on manifold-data.").waitFor();
  await inside.fill("micro_batch_size: [2\n");
  await dialog.getByLabel(/^Name\./).fill("configs/smaller.yaml");
  await save.click();
  const smaller = page.getByRole("dialog", { name: "configs/smaller.yaml" });
  await smaller.getByText("A program that reads it will not understand it: it is not valid YAML: line 2").waitFor();
  ok(true, "under another name it is a new file, and one that no program can read is said");
  await shot("text-wrong");
  await smaller.getByRole("button", { name: "Close" }).click();
  await row("smaller.yaml").waitFor();
  ok((await comes("train.yaml")).text === "micro_batch_size: 2\r\nlr: 1\r\n" && await page.getByRole("dialog").count() === 0,
     "the first one has what was saved, its lines end as before, and nothing else is asked");
  // Changed by somebody else meanwhile.
  await open("train.yaml");
  await inside.fill("mine");
  const theirs = await (await fetch(`${BASE}/storage/text?filesystem=manifold-data&path=configs%2Ftrain.yaml`)).json();
  await fetch(`${BASE}/storage/text`, { method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filesystem: "manifold-data", path: theirs.key, text: "theirs", mark: theirs.mark }) });
  await save.click();
  await dialog.getByText("Nothing was saved: configs/train.yaml has changed since you opened it.").waitFor();
  ok(await inside.inputValue() === "mine", "a change by somebody else is not written over, and mine is still there");
  await dialog.getByRole("button", { name: "Close" }).click();
  await closing.getByRole("button", { name: "Close it" }).click();
  await dialog.waitFor({ state: "detached" });
  // And one that is not there yet is written there (Phase 664).
  await page.getByRole("button", { name: "Write a text file" }).click();
  const fresh = page.getByRole("dialog", { name: "A new file" });
  await fresh.getByLabel("What is in the file").fill("print(1)\n");
  await fresh.getByLabel("Name").fill("configs/smaller.yaml");
  await fresh.getByRole("button", { name: "Save", exact: true }).click();
  await fresh.getByText("Nothing was saved: there is a file configs/smaller.yaml already.").waitFor();
  await fresh.getByLabel("Name").fill("configs/new.py");
  await fresh.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByText("Saved as configs/new.py on manifold-data.").waitFor();
  await shot("text-new");
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).click();
  await row("new.py").waitFor();
  ok((await comes("new.py")).text === "print(1)\n", "a new file is written in the page, and never over one that is there");
  await open("manifold-data");
  await row("configs/").waitFor();

  // Several files into the filesystem itself.
  await into.fill("");
  await files.setInputFiles([put("a.txt", "a"), put("b.txt", "b")]);
  await said("Uploaded 2 files to manifold-data.");
  await row("b.txt").waitFor();
  ok(await row("a.txt").count() === 1 && await row("b.txt").count() === 1,
     "several files go where no folder is named");

  await into.fill("/lambda/nfs/manifold-data/x");
  ok(await box.getByRole("button", { name: "Upload files" }).isDisabled()
     && (await box.innerText()).includes("Leave out the / at the beginning"),
     "a place that is none is said before anything is sent");
  await into.fill("datasets/");

  // Lambda is gone while a file is on its way: the browser sees only that the
  // connection broke, and the page finds out why.
  let silent = false;
  await page.route((url) => url.pathname.startsWith("/storage/f"), (route) => {
    if (route.request().method() === "PUT") {
      silent = true;
      return route.abort();
    }
    return silent
      ? route.fulfill({ status: 504, json: { detail: "Lambda gave no usable answer." } })
      : route.continue();
  });
  await files.setInputFiles(put("late.txt", "late"));
  await said("Not uploaded: Lambda gave no usable answer.");
  ok(true, "a transfer that failed says why");
  await shot("failed");
  const again = page.getByRole("button", { name: "Try again" });
  await again.waitFor();                // the list was refused as well
  await page.unrouteAll();
  await again.click();
  await box.getByRole("button", { name: "Dismiss" }).click();
  await open("datasets/");
  await row(name).waitFor();
  ok(await row("late.txt").count() === 0, "and it is not in the list");

  // Without Lambda's storage keys (Phase 533). It asked for the files all the
  // same, and what it showed was a red error about ".env".
  const { box: without, asked, keys } = await withoutKeys();
  await without.getByText("The files of manifold-data can be seen in two ways.").waitFor();
  ok(await page.getByRole("button", { name: "Try again" }).count() === 0
     && await page.getByRole("columnheader", { name: "Modified" }).count() === 0 && asked.length === 0,
     "without the storage keys nothing is asked for, and nothing looks broken", asked.join());
  await shot("without-keys");
  await without.getByRole("button", { name: /^Browse on / }).click();
  await page.getByRole("button", { name: "Upload here" }).waitFor();
  ok(true, "a machine that has the filesystem shows its files");
  await without.getByRole("button", { name: "Add storage keys" }).click();
  await without.getByLabel("Access key ID").fill("an-id");
  await without.getByLabel("Secret access key").fill("a-secret-of-the-check");
  await without.getByRole("button", { name: "Save" }).click();
  await row("models/").waitFor();
  ok(keys.length === 1 && await without.count() === 0, "and with the keys the list is there");
  await page.unrouteAll();

  // What the demo only invented.
  await open("models/");
  await open("llama-3-8b/");
  const invented = row("model.safetensors");
  await invented.getByRole("button", { name: "Download" }).click();
  await page.getByText("This is the demo: the file is invented").waitFor();
  ok(new URL(page.url()).pathname.startsWith("/storage"), "a download that is refused keeps the page");
} catch (e) {
  ok(false, `the check stopped: ${e.message.split("\n").slice(0, 4).join(" ")}`);
  await shot("error");
} finally {
  await browser.close();
  fs.rmSync(mine, { recursive: true, force: true });
}
if (fail.length) {
  console.error(`\n${fail.length} FAILED`);
  process.exit(1);
}
console.log("\nall passed");
