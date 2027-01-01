// End-to-end check of helpers and model comparisons, on the page.
//
// A coordinator starts two helpers, each on its own copy of the folder, and
// merges one. A person merges the other from the page: it conflicts with
// their own edit, then merges beside it, is undone, comes back, and its copy
// is deleted without losing work. Then two models are compared, one of which
// never answers, and the page says so instead of grading it.
//
//   cd backend && uv sync            # once: the backend runs from its .venv
//   cd dashboard && npm run build    # the backend serves out/
//   npm i --no-save playwright && node e2e/swarm-session.mjs
//
// What it starts, and why nothing can be spent or touched outside a temporary
// folder, is in support/live-session.mjs.
import fs from "node:fs";
import path from "node:path";
import { check, ok, squash, until } from "./support/live-session.mjs";

const MODEL = "scripted-coder";
const DEAD = "not-loaded";
const BUG = "return a - b";
const FIX = "return a + b";
const CALC = `def add(a, b):\n    ${BUG}\n\n\n# one\n# two\n# three\n`;

// -- the scripted model ------------------------------------------------------------

const idsIn = (results) =>
  results.map((text) => text.match(/"subagent_id": "(hs_[0-9a-f]+)"/)?.[1]).filter(Boolean);

// What the model does, by the words in the newest message to it. Each entry
// is one reply: text, which ends the run, a tool call [name, arguments], a
// list of calls, or a function of the results it has so far.
const SCRIPTS = {
  "Split this up": [
    [
      ["spawn_subagent", { role: "coder", goal: "Write the greeting" }],
      ["spawn_subagent", { role: "coder", goal: "Correct the sum" }],
    ],
    (results) => ["wait_subagents", { subagent_ids: idsIn(results), timeout_seconds: 60 }],
    (results) => ["integrate_subagent_diff", { subagent_id: idsIn(results)[0] }],
    "The greeting is merged. The sum is ready to merge.",
  ],
  "Write the greeting": [
    ["write_file", { path: "greeting.txt", content: "hello\n" }],
    "Wrote greeting.txt.",
  ],
  "Correct the sum": [
    ["edit_file", { path: "calc.py", old_text: BUG, new_text: FIX }],
    "Corrected add().",
  ],
};

function answer({ model, messages }) {
  if (model === DEAD) return { status: 404, error: "model is not loaded" };
  const said = (m) => (typeof m.content === "string" ? m.content : JSON.stringify(m.content));
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role !== "user") continue;
    const script = Object.keys(SCRIPTS).find((words) => said(messages[i]).includes(words));
    if (!script) continue;
    const after = messages.slice(i + 1);
    const step = SCRIPTS[script][after.filter((m) => m.role === "assistant").length];
    return typeof step === "function"
      ? step(after.filter((m) => m.role === "tool").map(said))
      : step ?? "Done.";
  }
  return "Hello.";
}

// -- the run ----------------------------------------------------------------------------

await check({
  files: { "calc.py": CALC }, models: [MODEL, DEAD], answer,
}, async ({ repo, git, data, base, token, page, call, shot }) => {
  const file = (name) => path.join(repo, name);
  const read = (name) => fs.readFileSync(file(name), "utf8");
  const copies = path.join(data, "harness-scratch", "worktrees");
  const post = async (url, body) => {
    const res = await call("POST", url, body);
    if (res.status >= 300) throw new Error(`${url}: ${JSON.stringify(res.body)}`);
    return res.body;
  };

  await post("/harness/local-folders", { path: repo });
  fs.writeFileSync(file("notes.txt"), "not in git yet\n");
  const before = git("rev-parse", "HEAD") + git("ls-files", "-s");
  const session = await post("/harness/sessions", {
    title: "two helpers", model: `local:e2e/${MODEL}`, workspace_kind: "local",
    workspace_root: repo, sandbox: "host", swarm: true, message: "Split this up",
  });

  // 1. The coordinator starts both, waits, and merges the first.
  await page.goto(`${base}/workbench/?token=${token}&session=${session.id}`,
                  { waitUntil: "domcontentloaded" });
  await page.getByText("The greeting is merged. The sum is ready to merge.").first()
    .waitFor({ timeout: 60000 });
  ok(read("greeting.txt") === "hello\n" && read("calc.py") === CALC,
     "the coordinator merged one helper's work and left the other's");
  const greeter = page.getByTestId("swarm-helper").filter({ hasText: "Write the greeting" });
  const summer = page.getByTestId("swarm-helper").filter({ hasText: "Correct the sum" });
  await greeter.getByText("Merged, nothing new since").waitFor();
  await summer.getByText("1 file not merged yet").waitFor();
  ok(await greeter.getByRole("button", { name: "Merge into the folder" }).count() === 0,
     "the page says which helper's work is not merged yet, and offers only that");
  const named = await page.getByTestId("swarm-tree").innerText();
  ok(!named.includes("hs_") && named.includes("two helpers"),
     "helpers are named by what they do, not by an id", named);
  const summerId = await summer.locator("button[title^=hs_]").getAttribute("title");
  ok(fs.readFileSync(path.join(copies, summerId, "notes.txt"), "utf8") === "not in git yet\n",
     "a helper's copy holds files that are not in git yet");
  const [own, all] = [page.getByTestId("workbench-tokens-used"),
                      page.getByTestId("workbench-tokens-with-helpers")];
  const number = async (at) => Number((await at.innerText()).replace(/\D/g, ""));
  ok(await number(all) > await number(own), "the token count includes the helpers");
  const rail = page.getByTestId("session-group");
  const listed = squash(await rail.first().innerText());
  ok(await rail.count() === 1 && /code\/calc two helpers .*↳ .*↳ /.test(listed),
     "helpers are listed under their coordinator, not under their copies' folders", listed);
  await shot("1-two-helpers");

  // 2. The person changed the same line meanwhile: nothing is overwritten.
  const merge = summer.getByRole("button", { name: "Merge into the folder" });
  const result = page.getByTestId("swarm-result");
  const mine = CALC.replace(BUG, "return a * b");
  fs.writeFileSync(file("calc.py"), mine);
  await merge.click();
  await result.getByText("Nothing was merged and no file was changed").waitFor();
  await result.getByText("What the helper changed in those files").click();
  ok(squash(await result.innerText()).includes(`+ ${FIX}`) && read("calc.py") === mine,
     "a conflict changes no file and shows the helper's side", await result.innerText());
  await summer.getByText("the last merge found a conflict").waitFor();
  await shot("2-conflict");

  // 3. An edit elsewhere in the same file: both are kept.
  const beside = CALC.replace("# three", "# three, changed by me");
  fs.writeFileSync(file("calc.py"), beside);
  await merge.click();
  await result.getByText("Merged 1 file(s): M calc.py.").waitFor();
  ok(read("calc.py") === beside.replace(BUG, FIX), "both edits of one file are kept",
     read("calc.py"));
  await summer.getByText("Merged, nothing new since").waitFor();
  await shot("3-merged");

  // 4. Undone: the person's text is back, and the work counts as unmerged.
  const undo = (await result.innerText()).match(/ckpt_[0-9a-f]+/)[0];
  const row = page.getByTestId("checkpoint").filter({ hasText: undo });
  await row.getByText("Before a helper's work was merged").waitFor();
  await row.getByRole("button", { name: "Go back" }).click();
  const back = page.getByText(`The files are as they were at ${undo}.`);
  await back.waitFor();
  const told = await back.innerText();
  ok(told.includes("Put back: calc.py.") && /To take this back, go back to ckpt_[0-9a-f]+\./.test(told),
     "going back says which files it put back and how to take it back", told);
  ok(read("calc.py") === beside && read("greeting.txt") === "hello\n",
     "undoing a merge brings back exactly what was there");
  await summer.getByText("1 file not merged yet").waitFor();
  ok(true, "work whose merge was undone is offered again");

  // 5. Its copy goes, the work stays.
  await summer.getByRole("button", { name: "Delete its copy" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete the copy" }).click();
  await result.getByText("What was not merged is saved").waitFor();
  const saved = (await result.innerText()).match(/git show ([0-9a-f]{12})/)[1];
  ok(git("show", saved).includes(`+    ${FIX}`) && !fs.existsSync(path.join(copies, summerId)),
     "deleting a copy saves the work that was not merged");
  await shot("5-copy-deleted");
  ok(git("rev-parse", "HEAD") + git("ls-files", "-s") === before,
     "nothing was committed or staged in the person's repository");

  // 6. A comparison: one model solves the task, the other never answers.
  await page.goto(`${base}/workbench/?tab=evals`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "+ Compare models" }).click();
  const form = page.getByRole("dialog");
  await form.getByLabel("Name of the comparison").fill("sum");
  await form.getByLabel("Folder on this computer").fill(repo);
  await form.getByLabel(/^Task/).fill("Correct the sum in calc.py");
  await form.getByLabel(/^Command that checks/).fill(`grep "${FIX}" calc.py`);
  await form.getByLabel("Model A", { exact: true }).fill(`local:e2e/${MODEL}`);
  await form.getByLabel("Model B", { exact: true }).fill(`local:e2e/${DEAD}`);
  await shot("6-comparison-form");
  await form.getByRole("button", { name: "Start comparison" }).click();
  await form.waitFor({ state: "detached" });
  const board = page.locator("section", { hasText: "sum" });
  await board.getByText("done", { exact: true }).waitFor({ timeout: 60000 });
  const line = async (label) => squash(await board.locator("tr", { hasText: label }).innerText());
  ok(/ 100\.0% 1\/1 /.test(await line("Model A")), "the model that solved it gets the score",
     await line("Model A"));
  ok(/ — 0\/1 /.test(await line("Model B")), "a model that never answered gets no score",
     await line("Model B"));
  await board.getByText(/^Every run \(2, 1 with an error\)/).click();
  await board.getByText("model is not loaded").waitFor();
  await board.getByText(FIX).waitFor();
  ok(true, "the page shows the check's output, and why the other run failed");
  await shot("7-comparison");

  // 7. What the winner did is read when somebody opens its capsule: the list
  // the page asks for every few seconds has no turns and no patch.
  await page.getByRole("button", { name: /^Run records \(/ }).click();
  const solved = page.locator("tr", { hasText: "Correct the sum in calc.py" })
    .filter({ hasText: `${MODEL} on e2e` });
  await solved.getByText("passed", { exact: true }).waitFor();
  await solved.getByRole("button", { name: "Open" }).click();
  const capsule = page.getByRole("dialog");
  await capsule.getByText("Every step", { exact: true }).waitFor();
  // Its steps stood there as raw JSON (Phase 528).
  ok(await capsule.getByTestId("tool-line").count() > 0
     && await capsule.getByRole("button", { name: "Fork from here" }).count() === 0
     && !(await capsule.innerText()).includes('"step_index"'),
     "its steps are shown as in the Workbench");
  await capsule.getByText(`+    ${FIX}`).first().waitFor();
  ok(true, "an opened capsule shows the turns and the patch");
  await shot("8-capsule");
  await capsule.getByRole("button", { name: "Close" }).click();
  await capsule.waitFor({ state: "detached" });

  // 7b. A training file of run records. With none that counts it was an empty
  // file under the name of the one before, and called written (Phase 659).
  const dead = page.locator("tr", { hasText: "Correct the sum in calc.py" })
    .filter({ hasText: `${DEAD} on e2e` });
  const maker = page.getByRole("dialog");
  const write = async (name) => {
    await page.getByRole("button", { name: /^Make a training file/ }).click();
    await maker.getByLabel("Name of the file").fill(name);
    await maker.getByRole("button", { name: "Write the file" }).click();
  };
  await dead.getByRole("checkbox").check();
  await write("sums");
  const refused = maker.getByText("Nothing was exported, and no file was written.");
  await refused.waitFor();
  ok(/Left out: 1 because /.test(await refused.innerText()), "a training file without a row is not written, and the page says why",
     await refused.innerText());
  await maker.getByRole("button", { name: "Cancel" }).click();
  await solved.getByRole("checkbox").check();
  await write("sums");
  await maker.getByText("1 row written").waitFor();
  const made = squash(await maker.innerText());
  const rows = fs.readFileSync(made.match(/\S+sums\.jsonl/)[0], "utf8").trim().split("\n").map(JSON.parse);
  ok(rows.length === 1 && rows[0].messages.at(-1).role === "assistant"
     && / Left out: 1 run record because /.test(made), "it has the run that passed, and the page says what it has not", made);
  ok(made.includes("configs/distill-sums.yaml")
     && await maker.getByRole("button", { name: "Copy", exact: true }).count() === 1
     && await maker.getByRole("listitem").count() === 4,
     "the recipe says where its config goes, and names its jobs", made);
  await shot("8b-training-file");
  await maker.getByRole("button", { name: "Done" }).click();
  await page.getByRole("button", { name: /^Comparisons \(/ }).click();

  // 8. A check that passes before any work proves nothing.
  const trivial = await post("/harness/evals", {
    name: "trivial", workspace_root: repo,
    tasks: [{ goal: "Say hello", verification_command: "true" }],
    candidates: ["a", "b"].map((label) => ({ label, model_ref: `local:e2e/${MODEL}` })),
  });
  await until("the second comparison", async () =>
    (await call("GET", `/harness/evals/${trivial.id}`)).body.status === "completed", 60000);
  await page.getByText("Not counted as solved: runs whose check had passed before any").waitFor();
  const second = page.locator("section", { hasText: "trivial" });
  ok(/ — 0\/1 /.test(squash(await second.locator("tbody tr").first().innerText())),
     "a check that had passed before any work scores nothing");
  await shot("9-passed-before");
  ok(fs.readdirSync(copies).length === 1 && read("calc.py") === beside,
     "the comparisons left no copy behind and changed nothing in the folder",
     fs.readdirSync(copies).join(" "));
});
