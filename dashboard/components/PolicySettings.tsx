"use client";

import { useRef, useState } from "react";
import {
  api,
  ApiError,
  type NotificationKind,
  type Preferences,
  type PreferencesPatch,
} from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { AmountField } from "@/components/AmountField";

// A folder is saved when the field is left or Enter is pressed, as an amount is.
// Until then the answer to another change on this page does not overwrite it.
function FolderField({
  label,
  value,
  placeholder,
  onSave,
  children,
}: {
  label: string;
  value: string;
  placeholder?: string;
  onSave: (folder: string) => void;
  children: React.ReactNode;
}) {
  const [typed, setTyped] = useState<string | null>(null);
  function commit() {
    if (typed === null) return;
    setTyped(null);
    if (typed.trim() !== value) onSave(typed.trim());
  }
  return (
    <label className="block text-xs font-medium text-zinc-600">
      {label}
      <input
        type="text"
        placeholder={placeholder}
        value={typed ?? value}
        onChange={(e) => setTyped(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
        className="mt-1 block w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
      />
      <span className="mt-1 block text-[11px] font-normal text-zinc-400">
        {typed === null || typed.trim() === value ? children : "Not saved yet. Press Enter."}
      </span>
    </label>
  );
}

// The backend reads 0 as "not set", which is the default and not "nothing".
const ZERO_IS_NO_LIMIT =
  "0 does not stop launches. Leave it empty for the default.";

// Everything that can ring the bell, by what it is about. A kind that is missing
// here is an error when the pages are built.
const PINGS: Record<NotificationKind, { about: string; label: string; hint: string }> = {
  budget_threshold: {
    about: "Money",
    label: "Month-to-date spend crosses a share of the budget",
    hint: "Advisory only: the monthly budget never blocks a launch, so this notification is the whole feature.",
  },
  instance_idle: {
    about: "Money",
    label: "A machine is billing while idle",
    hint: "Once per machine, with what the idle time has cost so far. It never terminates anything.",
  },
  ran_unwatched: {
    about: "Money",
    label: "Machines run on while nobody watches",
    hint: "Manifold ends idle machines only while it is open and this computer is awake. Says so when you quit it, and afterwards how long it was and about what it cost.",
  },
  instance_ceiling: {
    about: "Money",
    label: "A machine is near, or past, its time limit",
    hint: "Before Manifold ends it, and when it was not ended because its files could not be saved.",
  },
  instance_unreachable: {
    about: "Money",
    label: "A running machine cannot be reached",
    hint: "It costs money, and the idle timeout does not end it while Manifold has no connection to it, unless it has never answered at all. Said after 10 minutes.",
  },
  approval_requested: {
    about: "Jobs and agents",
    label: "Autopilot needs my approval",
    hint: "The run is paused until you answer.",
  },
  job_succeeded: {
    about: "Jobs and agents",
    label: "A job succeeds",
    hint: "",
  },
  job_failed: {
    about: "Jobs and agents",
    label: "A job fails",
    hint: "",
  },
  job_waiting: {
    about: "Jobs and agents",
    label: "A job waits until you stop a server",
    hint: "It needs the GPU memory that a model server on its machine keeps. Once per job.",
  },
  run_finished: {
    about: "Jobs and agents",
    label: "An Autopilot run ends",
    hint: "",
  },
  data_transferred: {
    about: "Jobs and agents",
    label: "Files are saved off a machine",
    hint: "Or could not be saved, which is the one you want to hear about.",
  },
  terminal_reaped: {
    about: "Jobs and agents",
    label: "A terminal shell is closed after being left detached",
    hint: "Nobody came back to it in time, so Manifold ended it, with whatever ran inside, also an agent session.",
  },
  session_stopped: {
    about: "Jobs and agents",
    label: "An agent session is done, or stops by itself",
    hint: "Done after two minutes of work or more. Also when it reached a limit, its model is gone, or Manifold was closed.",
  },
  undo_cut_short: {
    about: "Jobs and agents",
    label: "Undoing an agent's changes is cut short",
    hint: "Manifold ended in the middle of it, or of merging a helper's work, so the folder may be half as before.",
  },
  capacity_available: {
    about: "Machines",
    label: "A capacity watch finds its GPU",
    hint: "Without auto-launch, this notification IS the watch.",
  },
  setup_incomplete: {
    about: "Machines",
    label: "A new machine does not finish its setup",
    hint: "It costs money, and jobs may fail there. Manifold does not end it by itself.",
  },
  bootstrap_failed: {
    about: "Machines",
    label: "A launch's setup script fails",
    hint: "The machine runs on and costs money, so this is how you find out.",
  },
  disk_nearly_full: {
    about: "Machines",
    label: "A disk of a machine is nearly full",
    hint: "A job that cannot write fails, for example when it saves a checkpoint. At most once a day for each disk.",
  },
  instance_gone: {
    about: "Machines",
    label: "A machine ended without Manifold",
    hint: "It was ended on the cloud's own page, by the cloud, or turned off from the inside. Nothing could be saved first.",
  },
  update_available: {
    about: "Manifold itself",
    label: "There is a newer version of Manifold",
    hint: "Asks GitHub for the newest version once a day. The request says nothing about you. Off means that nothing is asked.",
  },
  setting_ignored: {
    about: "Manifold itself",
    label: "A line in config.yaml or .env has no effect",
    hint: "A misspelled setting, or a value that makes no sense, leaves the default in force. A spend limit can be one.",
  },
  other_port: {
    about: "Manifold itself",
    label: "Manifold answers on another port than 8000",
    hint: "Another program had port 8000 when the app started. A program that you pointed to localhost:8000 yourself does not reach Manifold then.",
  },
};
const PING_KINDS = Object.keys(PINGS) as NotificationKind[];
const PING_GROUPS = [...new Set(PING_KINDS.map((kind) => PINGS[kind].about))];

// The policies that decide how Manifold behaves when nobody is watching. Two
// parts of the Settings page show them: the limits (what is refused, what pauses
// for you, what happens to your files when a GPU is torn down, the worklog) and
// what pings you.
export function PolicySettings({ part }: { part: "limits" | "notifications" }) {
  const { data: loaded, error: loadError } = usePolling(
    () => api.preferences(),
    ONCE,
  );
  const [changed, setPrefs] = useState<Preferences | null>(null);
  const prefs = changed ?? loaded?.preferences ?? null;
  const defaults = loaded?.guardrail_defaults;
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  // How many changes were sent and not answered yet.
  const sent = useRef(0);

  // Optimistic: flip the switch immediately, then persist. A settings toggle
  // that lags behind the click feels broken even when it is working.
  async function save(patch: PreferencesPatch) {
    if (!prefs) return;
    const optimistic: Preferences = {
      approvals: { ...prefs.approvals, ...patch.approvals },
      notifications: { ...prefs.notifications, ...patch.notifications },
      data_safety: { ...prefs.data_safety, ...patch.data_safety },
      guardrails: { ...prefs.guardrails, ...patch.guardrails },
      providers: { ...prefs.providers, ...patch.providers },
      templates: { ...prefs.templates, ...patch.templates },
      worklog: { ...prefs.worklog, ...patch.worklog },
      // Every section of Preferences must be spread here. TypeScript enforces
      // it, which is the frontend half of the guard that stops a new section
      // being silently unsaveable (see PreferencesPatch in main.py).
      onboarding: { ...prefs.onboarding, ...patch.onboarding },
    };
    setPrefs(optimistic);
    setError("");
    sent.current += 1;
    let now: Preferences;
    try {
      now = await api.updatePreferences(patch);
      setSaved(true);
      setTimeout(() => setSaved(false), 1500);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
      // Nobody can say what is saved when that is not answered either: then what
      // was there before stands, and not a limit that was never saved.
      const fresh = await api.preferences().catch(() => null);
      now = fresh?.preferences ?? prefs;
    }
    // An answer can come from before a change that was made after it was asked
    // for, and took that one back on the page. The last one knows them all.
    sent.current -= 1;
    if (sent.current === 0) setPrefs(now);
  }

  if (!prefs) {
    return (
      <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-500">
        {loadError
          ? `The policies could not be loaded: ${loadError}`
          : "Loading policies..."}
      </section>
    );
  }

  const ds = prefs.data_safety;

  const refused = error && (
    <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
      {error}
    </p>
  );

  if (part === "notifications")
    return (
      <>
        {refused}
        <section className="rounded-lg border border-zinc-200 bg-white p-4">
          <SectionHead title="Ping me when..." note={saved ? "saved" : ""} />
          <p className="mt-1 text-xs text-zinc-500">
            A notification appears in the bell, and (unless you switch it off
            below) as a real system notification so it reaches you in another
            app.
          </p>

          <div className="mt-3 space-y-2.5">
            {PING_GROUPS.map((about) => {
              const kinds = PING_KINDS.filter((kind) => PINGS[kind].about === about);
              const on = kinds.filter((kind) => prefs.notifications[kind]).length;
              return (
                <details key={about} className="rounded border border-zinc-200 px-3 py-2">
                  <summary className="cursor-pointer text-sm text-zinc-800">
                    {about}
                    <span className="ml-2 text-xs text-zinc-500">
                      {on} of {kinds.length} on
                    </span>
                  </summary>
                  <div className="mt-2.5 space-y-2.5">
                    {kinds.map((kind) => (
                      <Toggle
                        key={kind}
                        checked={prefs.notifications[kind]}
                        onChange={(v) => save({ notifications: { [kind]: v } })}
                        label={PINGS[kind].label}
                        hint={PINGS[kind].hint}
                      />
                    ))}
                  </div>
                </details>
              );
            })}
          </div>

          <div className="mt-3 border-t border-zinc-100 pt-3">
            <Toggle
              checked={prefs.notifications.desktop}
              onChange={(v) => save({ notifications: { desktop: v } })}
              label="Use system notifications"
              hint="Off means the bell only. The bell keeps the history either way."
            />
          </div>
        </section>
      </>
    );

  return (
    <>
      {refused}

      {/* -- spending guardrails --------------------------------------------- */}
      <section className="rounded-lg border border-zinc-200 bg-white p-4">
        <SectionHead title="Spending guardrails" note={saved ? "saved" : ""} />
        <p className="mt-1 text-xs text-zinc-500">
          No launch can go over the first two: not yours, not an agent&apos;s, not
          Autopilot&apos;s. An empty field stands for the default in config.yaml.
        </p>

        <div className="mt-3 flex flex-wrap gap-6">
          <AmountField
            label="Max machines at once"
            value={prefs.guardrails.max_concurrent_instances || ""}
            placeholder={String(defaults?.max_concurrent_instances ?? "")}
            rule={{ whole: true, blank: 0, zero: ZERO_IS_NO_LIMIT }}
            onSave={(n) => save({ guardrails: { max_concurrent_instances: n } })}
          />
          <AmountField
            label="Max hourly spend (USD)"
            value={prefs.guardrails.max_hourly_spend_usd || ""}
            placeholder={String(defaults?.max_hourly_spend_usd ?? "")}
            rule={{ blank: 0, zero: ZERO_IS_NO_LIMIT }}
            onSave={(n) => save({ guardrails: { max_hourly_spend_usd: n } })}
          />
          <AmountField
            label="Monthly budget (USD)"
            value={prefs.guardrails.monthly_budget_usd || ""}
            placeholder="none"
            rule={{ blank: 0 }}
            onSave={(n) => save({ guardrails: { monthly_budget_usd: n } })}
          />
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-zinc-400">
          The monthly budget only warns you and never stops a launch. It counts the
          machines that Manifold started, so your bill can be higher.
        </p>
        {prefs.guardrails.max_concurrent_instances > 4 && (
          <p className="mt-2 rounded border border-amber-300/40 bg-amber-50 px-2 py-1 text-[11px] text-amber-700">
            {prefs.guardrails.max_concurrent_instances} machines at once can cost
            a lot quickly. The header shows what they cost together per hour.
          </p>
        )}
      </section>

      {/* -- approvals ------------------------------------------------------ */}
      <section className="rounded-lg border border-zinc-200 bg-white p-4">
        <SectionHead
          title="Ask me before Autopilot..."
          note={saved ? "saved" : ""}
        />
        <p className="mt-1 text-xs text-zinc-500">
          It waits for your answer where you tick a box. Everything else it does
          without asking, within the limits above.
        </p>

        <div className="mt-3 space-y-2.5">
          <Toggle
            checked={prefs.approvals.launch_gpu}
            onChange={(v) => save({ approvals: { launch_gpu: v } })}
            label="starts a GPU machine"
            hint="The one that costs money to say yes to, also for a job that gets a GPU of its own. Recommended."
          />
          <Toggle
            checked={prefs.approvals.run_job}
            onChange={(v) => save({ approvals: { run_job: v } })}
            label="runs a job"
            hint="The GPU is already paid for while this waits."
            warn={
              prefs.approvals.run_job
                ? "A GPU is already billing while this approval sits unanswered."
                : ""
            }
          />
          <Toggle
            checked={prefs.approvals.terminate_instance}
            onChange={(v) => save({ approvals: { terminate_instance: v } })}
            label="terminates a machine"
            hint="Not recommended: see below."
            warn={
              prefs.approvals.terminate_instance
                ? "An unanswered approval auto-denies after 10 minutes, and a denied shutdown means the GPU keeps billing. Gating this costs you money exactly when you are away from the keyboard, which is when Autopilot runs."
                : ""
            }
          />
        </div>

        <p className="mt-3 border-t border-zinc-100 pt-3 text-xs text-zinc-400">
          Why ending a machine does not ask by default: what nobody answers is
          denied. A launch that is denied costs nothing, a machine that is not
          ended goes on costing money.
        </p>
      </section>

      {/* -- data safety ---------------------------------------------------- */}
      <section className="rounded-lg border border-zinc-200 bg-white p-4">
        <SectionHead
          title="When a machine shuts down"
          note={saved ? "saved" : ""}
        />
        <p className="mt-1 text-xs text-zinc-500">
          A machine&apos;s scratch disk is destroyed with the machine. Before
          any shutdown, Manifold saves what is on it.
        </p>

        <p className="mt-3 text-xs font-medium text-zinc-600">Save it where?</p>
        <div className="mt-2 space-y-2.5">
          <Toggle
            checked={ds.to_filesystem}
            onChange={(v) => save({ data_safety: { to_filesystem: v } })}
            label="To the storage attached to the machine"
            hint="A copy inside the datacenter. Fast, free, and it covers everything."
          />
          <Toggle
            checked={ds.to_local}
            onChange={(v) => save({ data_safety: { to_local: v } })}
            label="Download to this computer"
            hint="Comes down the SSH connection while the GPU is still billing, so it is budgeted below."
          />
        </div>

        {ds.to_local && (
          <div className="mt-3 space-y-3 rounded border border-zinc-200 bg-zinc-50 p-3">
            <FolderField
              label="Save to"
              value={ds.local_dir}
              onSave={(local_dir) => save({ data_safety: { local_dir } })}
            >
              Files land in{" "}
              <span className="font-mono">{ds.local_dir}/&lt;machine&gt;/</span>
            </FolderField>

            <AmountField
              label="Transfer at most"
              value={ds.max_local_gib}
              onSave={(n) => save({ data_safety: { max_local_gib: n } })}
            >
              <span className="text-xs font-normal text-zinc-500">
                GiB per machine. Anything that does not fit is left behind and
                reported, never dropped silently.
              </span>
            </AmountField>
          </div>
        )}

        <p className="mt-4 text-xs font-medium text-zinc-600">Save what?</p>
        <div className="mt-2 space-y-2">
          <Radio
            checked={ds.scope === "all"}
            onChange={() => save({ data_safety: { scope: "all" } })}
            label="Everything on the scratch disk"
            hint="Model weights, checkpoints, datasets, results."
          />
          <Radio
            checked={ds.scope === "outputs"}
            onChange={() => save({ data_safety: { scope: "outputs" } })}
            label="Only what the job produced"
            hint="Files under outputs/. Leaves multi-GB checkpoints and caches behind."
          />
        </div>

        <p className="mt-4 text-xs font-medium text-zinc-600">
          And if a file cannot be saved?
        </p>
        <div className="mt-2 space-y-2">
          <Radio
            checked={ds.if_unsaveable === "block"}
            onChange={() => save({ data_safety: { if_unsaveable: "block" } })}
            label="Keep the machine running and tell me"
            hint="The GPU keeps billing, but nothing is lost. Data loss is permanent; a billing hour is not."
          />
          <Radio
            checked={ds.if_unsaveable === "terminate"}
            onChange={() =>
              save({ data_safety: { if_unsaveable: "terminate" } })
            }
            label="Shut it down anyway"
            hint="Stops the billing. Those files are gone. Recorded in the audit log."
          />
        </div>
      </section>

      {/* -- worklog ---------------------------------------------------------- */}
      <section className="rounded-lg border border-zinc-200 bg-white p-4">
        <SectionHead title="Worklog" note={saved ? "saved" : ""} />
        <p className="mt-1 text-xs text-zinc-500">
          Every finished job and Autopilot run is written as a markdown entry
          to worklog.md in the Manifold data folder. Mirror those entries
          into a folder of yours, for example an Obsidian vault or a project,
          so other tools and agents can read what was done.
        </p>
        <div className="mt-3">
          <FolderField
            label="Mirror folder (blank = no mirror)"
            placeholder="/Users/you/ObsidianVault/Manifold"
            value={prefs.worklog.mirror_dir}
            onSave={(mirror_dir) => save({ worklog: { mirror_dir } })}
          >
            Entries append to{" "}
            <span className="font-mono">manifold-worklog.md</span> in that
            folder.
          </FolderField>
        </div>
      </section>
    </>
  );
}

function SectionHead({ title, note }: { title: string; note?: string }) {
  return (
    <div className="flex items-baseline justify-between">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        {title}
      </h2>
      {note && (
        <span className="font-mono text-[11px] text-teal-400">{note}</span>
      )}
    </div>
  );
}

function Toggle({
  checked,
  onChange,
  label,
  hint,
  warn,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  hint?: string;
  warn?: string;
}) {
  return (
    <div>
      <label className="flex cursor-pointer items-start gap-2.5">
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-teal-400"
        />
        <span className="min-w-0">
          <span className="text-sm text-zinc-800">{label}</span>
          {hint && (
            <span className="ml-1.5 text-xs text-zinc-400">{hint}</span>
          )}
        </span>
      </label>
      {warn && (
        <p className="ml-6 mt-1 rounded border border-amber-300/40 bg-amber-50 px-2 py-1 text-[11px] text-amber-700">
          {warn}
        </p>
      )}
    </div>
  );
}

function Radio({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: () => void;
  label: string;
  hint?: string;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-2.5">
      <input
        type="radio"
        checked={checked}
        onChange={onChange}
        className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-teal-400"
      />
      <span className="min-w-0">
        <span className="text-sm text-zinc-800">{label}</span>
        {hint && <span className="ml-1.5 text-xs text-zinc-400">{hint}</span>}
      </span>
    </label>
  );
}
