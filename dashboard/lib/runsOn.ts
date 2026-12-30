import type { Brain } from "./api";

// Where a model runs, in the words of the Models and the Autopilot page.
export const RUNS_ON: Record<Brain["kind"], string> = {
  instance: "GPU machine",
  local: "this computer",
  server: "your own server",
  api: "a company's API",
  cli: "your own login",
};
