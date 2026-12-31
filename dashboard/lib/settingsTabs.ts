// The parts of the Settings page, each with an address of its own:
// /settings?tab=<id>. `holds` names the cards in it by their titles, because
// messages of the backend say "Settings, Names for models" and somebody has to
// find that.
export const SETTINGS_TABS = [
  {
    id: "cloud",
    label: "Clouds & storage",
    holds: "Lambda, Google Cloud, Shadeform, default cloud, S3 storage keys",
  },
  {
    id: "models",
    label: "Models",
    holds: "Keys for models, your own model servers, names for models (aliases), research API keys",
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

// The cards that a message of the backend sends somebody to, and where each one is.
// backend/tests/test_settings_places.py looks for the ones that are missing here.
export const SETTINGS_CARDS: Record<string, string> = {
  "Spending guardrails": "limits",
  "API access": "limits",
  "Keys for models": "models#model-keys",
  "Names for models": "models",
  "Default cloud": "cloud#default-cloud",
  "S3 storage keys": "cloud",
  "Google Cloud Configuration": "cloud",
  "Shadeform API key": "cloud",
};

export type SettingsTab = (typeof SETTINGS_TABS)[number]["id"];
