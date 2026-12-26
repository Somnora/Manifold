// Can a whole folder be sent from the page?
//
//   node e2e/upload-folder.mjs     (after npm run build; SHOTS=<folder> keeps screenshots)
//
// The page makes one archive of the folder while it sends it (lib/folderTar.ts),
// and a real tar unpacks that behind a real SSH server on this machine. The
// connection is cut in the middle, as in upload.mjs.
//
// Nobody can press a button in the browser's own folder dialog here. The folder
// is dropped on the page instead, which gives the same handle that the dialog
// would, and with it the browser's real way of reading a folder.
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { arrived, LAST_WRITE, ok, until, withSshBackend } from "./support/ssh-backend.mjs";

const MB = 1_000_000;

// name -> content of every file below a folder
const files = (root) =>
  Object.fromEntries(
    fs.readdirSync(root, { recursive: true, withFileTypes: true })
      .filter((e) => e.isFile())
      .map((e) => path.join(e.parentPath, e.name))
      .map((file) => [path.relative(root, file).normalize("NFC"), fs.readFileSync(file)]),
  );
const same = (a, b) => {
  const names = Object.keys(a).sort();
  return names.join("\n") === Object.keys(b).sort().join("\n") && names.every((n) => a[n].equals(b[n]));
};
const put = (root, all) => {
  for (const [name, data] of Object.entries(all)) {
    fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
    fs.writeFileSync(path.join(root, name), data);
  }
};

await withSshBackend("upload-folder", async ({ page, folder, base, tell, shot }) => {
  const volume = path.join(folder, "box/lambda/nfs/manifold-data");
  const project = path.join(folder, "my proj");
  const sent = {
    "train.py": Buffer.from("print('hi')\n"),
    "empty.txt": Buffer.alloc(0),
    "exactly/512": randomBytes(512),
    ".env.example": Buffer.from("KEY="),
    [`src/ünï/${"long".repeat(40)}.txt`]: Buffer.from("a long name"),
    "weights/model.bin": randomBytes(40 * MB),
  };
  for (let i = 0; i < 3000; i++) sent[`many/${i % 30}/${i}.json`] = Buffer.from(`{"n": ${i}}`);
  put(project, sent);
  // A link beside the folder it points to: chosen through an <input>, Chrome
  // gave neither, and said nothing.
  sent["runs/run3/loss.txt"] = Buffer.from("0.1");
  put(project, { "runs/run3/loss.txt": "0.1" });
  fs.symlinkSync("run3", path.join(project, "runs/latest"));
  fs.symlinkSync(".", path.join(project, "loop"));
  put(project, { ".env": "KEY=1", ".git/HEAD": "x", "web/node_modules/a/index.js": "x" });
  put(path.join(volume, "code/my proj"), { "train.py": "old", "there.txt": "stays" });

  const puts = [];
  page.on("request", (r) => {
    if (r.method() === "PUT") puts.push(Number(new URL(r.url()).searchParams.get("offset")));
  });
  await page.goto(base, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Files", exact: true }).click();
  const body = page.locator("body");
  const bar = page.getByRole("progressbar", { name: "Upload of my proj/" });
  const far = async () => ((await bar.count()) ? Number(await bar.getAttribute("aria-valuenow")) : 0);

  // The panel with the recent files, into the folder that its field names.
  const into = page.getByTitle("Destination on the persistent filesystem (or absolute path)");
  const cdp = await page.context().newCDPSession(page);
  const pick = async (panel = "first") => {
    await page.evaluate(() => {
      const dropped = new Promise((resolve) => {
        document.addEventListener("dragover", (e) => e.preventDefault());
        document.addEventListener("drop", (e) => {
          e.preventDefault();
          resolve(e.dataTransfer.items[0].getAsFileSystemHandle());
        }, { once: true });
      });
      window.showDirectoryPicker = () => dropped;
    });
    const data = { items: [], files: [project], dragOperationsMask: 1 };
    for (const type of ["dragEnter", "dragOver", "drop"]) {
      await cdp.send("Input.dispatchDragEvent", { type, x: 700, y: 20, data });
    }
    await page.getByRole("button", { name: "Upload folder", exact: true })[panel]().click();
  };
  await into.fill("code");
  await pick();
  await until("a third of the folder", async () => (await far()) > 20 * MB);
  ok(fs.readFileSync(path.join(volume, "code/my proj/train.py"), "utf8") === "old",
     "nothing there is touched before all of it has arrived");
  await shot("under-way");
  const tar = [path.join(volume, "code/my proj"), ".manifold-upload.tar"];
  await until("two writes on the instance", () => arrived(...tar) > 2 * LAST_WRITE);
  tell("refuse");
  tell("break");
  await page.getByText("It goes on where it stopped as soon as it can.").waitFor({ timeout: 30000 });
  const kept = arrived(...tar);
  tell("accept");
  await body.getByText(/^Uploaded my proj: 3007 files \(38\.\d MB\) to \/lambda\/nfs\/manifold-data\/code\/my proj\. Not sent: \.env, \.git, web\/node_modules\. Links are never sent\.$/)
    .waitFor({ timeout: 60000 });
  await shot("done");
  const there = files(path.join(volume, "code/my proj"));
  ok(same(there, { ...sent, "there.txt": Buffer.from("stays") }),
     "every file is there, byte for byte, and what was there besides stays",
     Object.keys(there).filter((n) => !sent[n]).join(" "));
  ok(puts.length === 2 && puts[0] === 0 && puts[1] >= kept - LAST_WRITE,
     "after the break it went on from what had arrived", `offsets ${puts}, ${kept} bytes were there`);

  // Stop leaves what was there alone.
  await into.fill("stopped/");
  await pick();
  await until("the second upload", async () => (await far()) > 10 * MB);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await body.getByText("Stopped my proj. None of its files were put on the instance.").waitFor({ timeout: 30000 });
  ok(Object.keys(files(path.join(volume, "stopped"))).length === 0, "a stopped upload leaves no file behind");

  // The file browser has gone to another folder when it ends.
  await page.getByRole("button", { name: "Browse", exact: true }).first().click();
  const open = (name) => page.getByRole("row").getByRole("button", { name: `${name}/`, exact: true });
  await open("manifold-data").click();
  await open("code").waitFor();
  await pick("last");
  await until("the third upload", async () => (await far()) > 0);
  await open("code").click();
  await open("my proj").waitFor();
  await body.getByText(/Uploaded my proj: 3007 files .* to \/lambda\/nfs\/manifold-data\/my proj\./).waitFor({ timeout: 60000 });
  await page.waitForTimeout(500);
  await shot("elsewhere");
  ok((await open("my proj").count()) === 1 && (await open("code").count()) === 0 && (await page.getByText("Loading…").count()) === 0,
     "the browser still shows the folder that is open", (await body.innerText()).slice(-600));
  await page.getByRole("button", { name: "Files", exact: true }).first().click();

  // It cannot be unpacked there: said at once, and nothing is left lying about.
  fs.rmSync(path.join(project, "weights"), { recursive: true });
  put(path.join(volume, "locked/my proj/src"), { "old.txt": "x" });
  fs.chmodSync(path.join(volume, "locked/my proj/src"), 0o555);
  await into.fill("locked");
  await pick();
  // Both open panels show it.
  await page.getByText("Not uploaded: Not everything could be unpacked into /lambda/nfs/manifold-data/locked/my proj,").first().waitFor({ timeout: 30000 });
  await shot("failed");
  fs.chmodSync(path.join(volume, "locked/my proj/src"), 0o755);
  ok(!fs.readdirSync(path.join(volume, "locked/my proj")).some((n) => n.startsWith(".manifold")),
     "the archive of an upload that failed is removed");
  await page.getByRole("button", { name: "Dismiss", exact: true }).first().click();
  ok((await page.getByText("Not uploaded").count()) === 0, "the reason goes away when it was read");

  // A browser without that dialog, such as the desktop app's on a Mac.
  fs.rmSync(path.join(project, "runs"), { recursive: true });
  fs.rmSync(path.join(project, "loop"));
  await page.evaluate(() => { window.showDirectoryPicker = undefined; });
  await into.fill("other");
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "Upload folder", exact: true }).first().click(),
  ]);
  await chooser.setFiles(project);
  await body.getByText(/Uploaded my proj: 3005 files .* this browser may have left out files whose name begins with a dot\./).waitFor({ timeout: 60000 });
  ok(Object.keys(files(path.join(volume, "other/my proj"))).length === 3005, "the other way to choose a folder sends it too");
});
