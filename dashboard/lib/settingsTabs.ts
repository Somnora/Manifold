// The parts of the Settings page, each with an address of its own:
// /settings?tab=<id>. `holds` names the cards in it by their titles, because
// messages of the backend say "Settings, Gateway Aliases" and somebody has to
// find that.
export const SETTINGS_TABS = [
  {
    id: "cloud",
    label: "Clouds & storage",
    holds: "Lambda, Google Cloud, Shadeform, default provider, S3 storage keys",
  },
  {
    id: "models",
    label: "Models & gateway",
    holds: "Keys for models, gateway aliases, auto-wake, research API keys",
  },
  {
    id: "agents",
    label: "Agents",
    holds: "Connect an agent, folders agents may work in, external MCP servers",
  },
  {
    id: "limits",
    label: "Limits & team",
    holds: "Spending guardrails, approvals, saving files, worklog, API access, launch policy",
  },
  {
    id: "notifications",
    label: "Notifications",
    holds: "What rings the bell, system notifications, shortcuts",
  },
  { id: "all", label: "All settings", holds: "Everything on one page, to search in" },
] as const;

export type SettingsTab = (typeof SETTINGS_TABS)[number]["id"];
