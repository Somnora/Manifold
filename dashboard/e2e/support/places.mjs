// Every page and window, for the checks that look at all of them.
//
// [name, path, what the page asks for (see visit.mjs), [window, how it opens]...]
export const places = (page) => {
  const press = (name) => page.getByRole("button", { name, exact: true }).first().click();
  return [
    ["Machines", "/", "/instances",
      ["the hardware guide", () => page.getByText("Which GPU do I need?").click()],
      ["a chat in the dock", () => press("Chat")],
      ["files in the dock", () => press("Files")],
      ["the disk in the dock", () => press("Browse")],
      ["a new workspace", () => press("+ Launch Workspace")]],
    ["Models", "/models", "/local-runners",
      ["a model for a GPU", async () => {
        await press("+ Deploy Any Model");
        await press("Find machines that fit");
        await page.getByRole("button", { name: /^(Launch and run it|Run it on this machine)$/ }).waitFor();
      }],
      ["a model for this computer", async () => {
        await page.keyboard.press("Escape");
        await press("+ Run on this computer");
      }],
      ["how an agent connects", async () => {
        await page.keyboard.press("Escape");
        await press("Connect Any Agent");
      }]],
    ["Models: this computer", "/models?tab=local", "/local-runners"],
    ["Models: comparisons", "/models?tab=evals", "/harness/evals",
      ["the run records", () => page.getByRole("button", { name: /^Run records \(/ }).click()],
      ["a new comparison", () => press("+ Compare models")]],
    ["Jobs", "/jobs", "/templates",
      ["a job that is chosen", () => press("Run a model on a GPU (vLLM)")],
      ["its rare options", () => page.getByText(/^More options/).click()],
      ["a template that is written", () => press("New template")],
      ["a config that is drafted", () => press("Draft a config")]],
    ["Storage", "/storage", "/filesystems"],
    ["Workbench", "/workbench", "/harness/sessions",
      ["a new session", () => page.getByTestId("new-workbench-session-btn").click()]],
    ["Autopilot", "/autopilot", "/autopilot/runs"],
    ["Activity: spend", "/history", "/launches"],
    ["Activity: audit", "/history?tab=audit", "/audit"],
    ["Settings", "/settings?tab=all", "/settings/status",
      ["the notifications", () => page.locator("summary", { hasText: "Machines" }).click()]],
  ];
};

// A machine and a finished job, so that their cards are there. The checks before
// may have left some.
export const somethingToShow = async (base) => {
  const ask = async (path, body) => {
    const answer = await fetch(`${base}${path}`, body && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return answer.json();
  };
  if (!(await ask("/instances")).instances.some((i) => i.status === "active")) {
    await ask("/instances", {
      instance_type: "gpu_1x_a10", region: "us-east-1",
      filesystem: (await ask("/filesystems")).filesystems[0].name,
      ssh_key_name: (await ask("/ssh-keys")).ssh_keys[0] });
    for (const end = Date.now() + 30000; Date.now() < end; await new Promise((r) => setTimeout(r, 200)))
      if ((await ask("/instances")).instances.some((i) => i.connection_state === "connected")) break;
  }
  await ask("/tasks", { template: "gpu-smoke", parameters: {} });
};
