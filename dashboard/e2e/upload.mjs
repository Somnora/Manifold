// Does a large upload from the page survive a lost connection?
//
//   node e2e/upload.mjs        (after npm run build; SHOTS=<folder> keeps screenshots)
//
// The backend of support/ssh_backend.py runs one instance that is a real SSH
// server on this machine with a slow line. The page sends it a file, the
// connection is cut in the middle, and the file has to be there in the end,
// byte for byte. Up to v0.3.2 the page gave up on every upload after two
// minutes, said that it "made no progress", and started the next try at zero.
import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { arrived, LAST_WRITE, ok, until, withSshBackend } from "./support/ssh-backend.mjs";

const MB = 1_000_000;

await withSshBackend("upload", async ({ page, folder, base, tell, shot }) => {
  const inbox = path.join(folder, "box/lambda/nfs/manifold-data/inbox");
  const there = () => (fs.existsSync(inbox) ? fs.readdirSync(inbox).sort().join(" ") : "");

  const file = path.join(folder, "data set.tar");
  const data = randomBytes(60 * MB);
  fs.writeFileSync(file, data);

  const puts = [];
  page.on("request", (r) => {
    if (r.method() === "PUT") puts.push(Number(new URL(r.url()).searchParams.get("offset")));
  });
  await page.goto(base, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Files", exact: true }).click();
  const body = page.locator("body");
  const bar = page.getByRole("progressbar", { name: "Upload of data set.tar" });
  const pick = () => page.locator('input[type="file"]').first().setInputFiles(file);

  await pick();
  await bar.waitFor();
  await until("a third of the file", async () => (await bar.getAttribute("aria-valuenow")) > 25 * MB);
  ok(there() === "data set.tar.part", "until it is complete, the file does not have its name", there());
  ok(/\d+(\.\d)? MB of 57\.2 MB/.test(await body.innerText()), "the page says how much of it is sent");
  await shot("under-way");

  // The page is somewhere else while the connection breaks.
  await page.getByRole("link", { name: "Jobs", exact: true }).first().click();
  await page.waitForURL("**/jobs");
  await until("two writes on the instance", () => arrived(inbox, "data set.tar") > 2 * LAST_WRITE);
  tell("refuse");
  tell("break");
  const note = page.getByText("It goes on where it stopped as soon as it can.");
  await note.waitFor({ timeout: 30000 });
  ok(await page.getByText("Interrupted: the connection to").isVisible(),
     "the upload is still shown, on another page and with its reason");
  ok(!/ of 57\.2 MB/.test(await body.innerText()),
     "it does not claim how much of it is there while nobody knows");
  await shot("broken-off");
  const kept = arrived(inbox, "data set.tar");
  tell("accept");

  await body.getByText("Uploaded data set.tar (57.2 MB) to /lambda/nfs/manifold-data/inbox/data set.tar").waitFor({ timeout: 60000 });
  ok(there() === "data set.tar", "then it has its name, and nothing else is left", there());
  const got = createHash("sha256").update(fs.readFileSync(path.join(inbox, "data set.tar"))).digest("hex");
  ok(got === createHash("sha256").update(data).digest("hex"), "it is the same file, byte for byte");
  ok(puts.length === 2 && puts[0] === 0 && puts[1] >= kept - LAST_WRITE,
     "after the break it went on from what had arrived", `offsets ${puts}, ${kept} bytes were there`);
  ok(!(await bar.isVisible()), "the bar is gone when it is done");
  await shot("done");

  // Stop leaves nothing behind, and the finished file alone.
  await pick();
  await until("the second upload", async () => (await bar.count()) && (await bar.getAttribute("aria-valuenow")) > 10 * MB);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await body.getByText("Stopped data set.tar. Nothing of it is left on the instance.").waitFor({ timeout: 30000 });
  ok(there() === "data set.tar", "a stopped upload leaves nothing behind", there());

  // It fails for good while its panel is closed. The reason waits there, also
  // when the list of files cannot be read.
  await pick();
  await until("the third upload", async () => (await bar.count()) && (await bar.getAttribute("aria-valuenow")) > 10 * MB);
  await page.getByTitle("Close this panel").click();
  ok(!(await bar.isVisible()), "the panel is closed");
  fs.appendFileSync(file, "one more line");
  const gaveUp = page.waitForResponse((r) => r.request().method() === "DELETE");
  tell("refuse");
  tell("break");
  ok((await gaveUp).status() === 409, "what had arrived cannot be removed while the instance is out of reach");
  tell("accept");
  await page.route("**/files/recent*", (r) => r.abort());
  await page.getByRole("link", { name: "Instances", exact: true }).first().click();
  await page.getByRole("button", { name: "Files", exact: true }).click();
  await page.getByText("Not uploaded: data set.tar was changed or moved on this computer. Choose it again. " +
                       "What had arrived may still be on the instance, as inbox/data set.tar.part.").waitFor({ timeout: 30000 });
  ok(there() === "data set.tar data set.tar.part", "an upload that cannot go on says why, and what is left of it", there());
  await body.getByText("Files: Backend unreachable").waitFor();
  ok(!/Nothing (written|found)/.test(await body.innerText()),
     "a list that cannot be read is not shown as an empty one");
  await shot("failed");
  await page.getByRole("button", { name: "Dismiss", exact: true }).click();
  ok(!/Not uploaded/.test(await body.innerText()), "the reason goes away when it was read");
});
