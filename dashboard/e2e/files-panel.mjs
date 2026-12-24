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
  await page.getByText("3.0 MB · 1 files").waitFor();
  ok(true, "a folder has the size of all that is in it");

  await row("latest").hover();
  await row("latest").getByRole("button", { name: "Delete" }).click();
  await page.getByText("Delete latest?").getByRole("button", { name: "Delete" }).or(
    page.locator("div.bg-red-50 button", { hasText: "Delete" })).first().click();
  await page.getByText("Deleted latest").waitFor();
  ok(fs.existsSync(path.join(volume, "models/big.bin")) && !fs.existsSync(path.join(volume, "latest")),
     "deleting a link leaves what it points to");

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
