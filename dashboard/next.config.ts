import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Pin the workspace root so Next does not guess from stray lockfiles
  // elsewhere on the machine.
  turbopack: { root: __dirname },
  // Static export: every route already prerenders as static HTML, so the
  // build emits plain files (out/) that the FastAPI backend serves at "/".
  // That is what makes the desktop build a single process - no Node at
  // runtime. `npm run dev` is unaffected.
  output: "export",
  // Off, or `next dev` adds a section to AGENTS.md that tells coding agents to
  // follow the upgrade notices its commands print, and stops a build an agent
  // started to show one. See DECISIONS.md, Phase 131.
  experimental: { agentUpgrade: false },
};

export default nextConfig;
