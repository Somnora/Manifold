"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  ApiError,
  type DetachedCommandRow,
  type DetachedCommandStatus,
  type Instance,
  type RescueReport,
  type HomeFiles,
  type UnpersistedFile,
} from "@/lib/api";
import { ActivityLine } from "@/components/ActivityLine";
import { Badge, StatusBadge } from "@/components/Badge";
import { CopyButton } from "@/components/CopyButton";
import { ModalPortal } from "@/components/ModalPortal";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { TelemetryChart } from "@/components/TelemetryChart";
import { useTerminalDock } from "@/components/TerminalDock";
import { ask } from "@/components/Ask";
import { endAnyway } from "@/lib/endAnyway";
import { cloudName, formatBytes, formatDate, formatMoney, whatIsLeft } from "@/lib/format";
import { usePolling } from "@/lib/usePolling";
import { motion } from "framer-motion";
import { Terminal, MessageSquare, FileClock, FolderTree } from "lucide-react";

export function InstanceCard({
  instance,
  onChanged,
  onEnded,
}: {
  instance: Instance;
  onChanged: () => void;
  onEnded: (rescue: RescueReport | null) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  // When the dock (or a narrow window) squeezes the card, the action row
  // used to push its buttons off the page. Below the needed width the dock
  // buttons collapse into a ">>" menu; Terminate always stays visible.
  // Hysteresis: remember the width the full row NEEDED when it overflowed,
  // and only expand again once that much room is back (no flicker).
  const actionsRef = useRef<HTMLDivElement>(null);
  const neededWidth = useRef(0);
  const [collapsed, setCollapsed] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  useEffect(() => {
    const row = actionsRef.current;
    if (!row) return;
    const check = () => {
      if (!collapsed && row.scrollWidth > row.clientWidth + 1) {
        neededWidth.current = row.scrollWidth;
        setCollapsed(true);
      } else if (collapsed && row.clientWidth >= neededWidth.current) {
        setCollapsed(false);
        setMenuOpen(false);
      }
    };
    check();
    const obs = new ResizeObserver(check);
    obs.observe(row);
    return () => obs.disconnect();
  }, [collapsed]);
  // Terminal / Chat / Files / Browse all open in the DOCK (snappable bottom
  // or right, tabs or split) instead of unrolling inside this card.
  const { dockInstance, dockPanel } = useTerminalDock();
  const [renaming, setRenaming] = useState(false);
  const [newName, setNewName] = useState("");
  const [editingTimeout, setEditingTimeout] = useState(false);
  const [newTimeout, setNewTimeout] = useState("");
  const [editingCeiling, setEditingCeiling] = useState(false);
  const [newCeiling, setNewCeiling] = useState("");
  const [busy, setBusy] = useState<"" | "terminating" | "rescuing" | "restarting">("");
  // Set when termination was REFUSED: the rescue ran and some file still
  // could not be saved. `blockedRescue` says what it did manage to save.
  const [blockedFiles, setBlockedFiles] = useState<UnpersistedFile[] | null>(
    null,
  );
  const [blockedRescue, setBlockedRescue] = useState<RescueReport | null>(null);
  // Set when termination stopped to ask: these files are in the home folder,
  // which is never saved. Nothing was done yet.
  const [homeFiles, setHomeFiles] = useState<HomeFiles | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [ideInfo, setIdeInfo] = useState<{
    vscode_url: string;
    cursor_url: string;
    ssh_alias: string;
    ssh_command: string;
  } | null>(null);
  const [attachingIde, setAttachingIde] = useState(false);
  // The run whose log is shown first; "" is the list alone, null is closed.
  const [detachedOpen, setDetachedOpen] = useState<string | null>(null);

  // Latch "has been connected". The SSH supervisor can briefly flip to
  // reconnecting when the box is saturated (e.g. downloading a 15GB model),
  // and gating the action buttons/panels on the LIVE state made the whole
  // UI — terminal included — disappear and reappear on every blip. Once an
  // instance has connected, keep the controls mounted; each panel shows its
  // own connection status. The card leaves entirely when the instance is
  // terminated (it drops out of the list), so nothing lingers.
  const connected = instance.connection_state === "connected";
  // It runs and nobody can reach it: the idle check or the max lifetime says so.
  const neverAnswered = !connected && instance.activity?.state === "never_answered";
  const outOfReach =
    !connected &&
    (neverAnswered ||
      instance.activity?.state === "unreachable" ||
      instance.ceiling_deferred_by === "instance unreachable");
  const [everConnected, setEverConnected] = useState(false);
  if (connected && !everConnected) setEverConnected(true);

  // Termination saves the instance's scratch files first (per the data-safety
  // policy in Settings), then stops the billing. It only refuses if a file
  // could NOT be saved — and then it says which, and what it did save. Before
  // any of that it asks about files in the home folder, unless loseHomeFiles.
  // saveHere copies them to this computer, whatever the policy says.
  async function terminate(force = false, loseHomeFiles = false, saveHere = false) {
    setBusy(saveHere ? "rescuing" : "terminating");
    setError("");
    try {
      const ended = await endAnyway(instance.id, (owner) =>
        api.terminate(instance.id, force, loseHomeFiles, owner, saveHere),
      );
      if (ended) {
        onEnded(ended.rescue);
        onChanged();
      } else setConfirming(false);
    } catch (err) {
      setHomeFiles(null);
      if (err instanceof ApiError && err.status === 409 && err.body?.home_files) {
        setHomeFiles(err.body.home_files as HomeFiles);
        setBlockedFiles(null);
        setConfirming(false);
      } else if (err instanceof ApiError && err.status === 409 && err.body?.blocked) {
        setBlockedFiles(err.body.unpersisted_files as UnpersistedFile[]);
        setBlockedRescue((err.body.rescue as RescueReport) ?? null);
        setConfirming(false);
      } else {
        setError(err instanceof ApiError ? err.message : String(err));
        setConfirming(false);
      }
    } finally {
      setBusy("");
    }
  }

  const whyNotHere = blockedRescue?.skipped?.[0]?.reason;
  // Not when that was tried, nor while nobody can reach the machine.
  const canCopyHere =
    blockedRescue?.local_dir == null && blockedRescue?.files_found !== null;

  async function restart() {
    const yes = await ask({
      title: `Restart ${instance.name || instance.id}?`,
      text:
        "Its cloud switches it off and on again. Whatever still runs on it " +
        "stops, and a file that is being written can be damaged. It can take " +
        "some minutes until it answers; Manifold connects again by itself.",
      action: "Restart",
    });
    if (!yes) return;
    setBusy("restarting");
    setError("");
    try {
      await endAnyway(
        instance.id, (owner) => api.restart(instance.id, owner), "Restart");
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy("");
    }
  }

  async function toggleKeepAlive() {
    setError("");
    try {
      await api.setKeepAlive(instance.id, !instance.idle?.keep_alive);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  // Run the data-safety policy again without terminating. Worth a click when
  // the first attempt failed for a transient reason (an SSH blip), or after
  // widening the policy in Settings.
  async function retryRescue() {
    setBusy("rescuing");
    setError("");
    try {
      const { rescue } = await api.rescue(instance.id);
      if (rescue.files_found === null) {
        setError(`Could not look for unsaved files: ${rescue.check_error}`);
        return;
      }
      if (rescue.unsaved.length === 0) {
        setNotice(
          rescue.synced_to
            ? `Saved to ${rescue.synced_to}`
            : rescue.downloaded.length > 0
              ? `Saved ${rescue.downloaded.length} file(s) to ${rescue.local_dir}`
              : "No results are left to save",
        );
        setBlockedFiles(null);
        setBlockedRescue(null);
        await terminate(false);
        return;
      }
      setBlockedFiles(rescue.unsaved);
      setBlockedRescue(rescue);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy("");
    }
  }

  return (
    <motion.div 
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-xl border border-zinc-200/80 bg-white/80 backdrop-blur-md p-5 shadow-sm transition-all hover:shadow-md hover:border-zinc-300"
    >
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            {renaming ? (
              <form
                onSubmit={async (e) => {
                  e.preventDefault();
                  try {
                    await api.renameInstance(instance.id, newName.trim());
                    setRenaming(false);
                    onChanged();
                  } catch (err) {
                    setError(
                      err instanceof ApiError ? err.message : String(err),
                    );
                  }
                }}
                className="flex items-center gap-1.5"
              >
                <input
                  autoFocus
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  maxLength={64}
                  placeholder={instance.name || instance.id}
                  className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-sm font-medium"
                />
                <button
                  type="submit"
                  className="rounded bg-zinc-900 px-2 py-0.5 text-xs font-medium text-white hover:bg-zinc-700"
                >
                  Save
                </button>
                <button
                  type="button"
                  onClick={() => setRenaming(false)}
                  className="text-xs text-zinc-500 hover:text-zinc-800"
                >
                  Cancel
                </button>
              </form>
            ) : (
              <>
                <div className="flex items-center gap-2">
                  <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-[10px] font-medium text-zinc-600 border border-zinc-200 tracking-wider">
                    {cloudName(instance.provider ?? "lambda")}
                  </span>
                  <h3 className="font-medium">{instance.name || instance.id}</h3>
                </div>
                <button
                  onClick={() => {
                    setNewName(instance.name || "");
                    setRenaming(true);
                  }}
                  title="Rename this instance (display name; empty restores Lambda's)"
                  className="text-xs text-zinc-400 hover:text-zinc-700"
                >
                  rename
                </button>
              </>
            )}
            <StatusBadge status={instance.status} />
            {instance.as_of && (
              <span className="text-xs text-amber-700">
                as of {formatDate(instance.as_of)}
              </span>
            )}
          </div>
          <p className="mt-1 text-sm text-zinc-500">
            {instance.gpu_description || instance.instance_type} in{" "}
            {instance.region} at {formatMoney(instance.hourly_rate_usd)}/hr
            {/* Which cloud, said only when it is not the default: a fleet
                of Lambda boxes needs no label, a mixed fleet needs it
                exactly where the money line is. */}
            {instance.provider && instance.provider !== "lambda" && (
              <span className="ml-1.5 rounded bg-sky-100 px-1.5 py-0.5 font-mono text-[10px] uppercase text-sky-700">
                {instance.provider}
              </span>
            )}
          </p>
          <ActivityLine instance={instance} />
        </div>
        <div
          ref={actionsRef}
          className="flex items-center gap-2 overflow-hidden text-right"
        >
          {everConnected &&
            (() => {
              const dockActions = [
                [{ label: "Terminal", says: "A shell on this machine", icon: <Terminal className="w-3.5 h-3.5" /> }, () => dockInstance(instance.id, instance.name || instance.id)],
                [{ label: "Chat", says: "Talk to the model that runs on this machine", icon: <MessageSquare className="w-3.5 h-3.5" /> }, () => dockPanel("chat", instance.id, instance.name || instance.id)],
                [{ label: "Files", says: "What was written lately, and a place to upload to", icon: <FileClock className="w-3.5 h-3.5" /> }, () => dockPanel("files", instance.id, instance.name || instance.id)],
                [{ label: "Browse", says: "Every folder on this machine: open, download, delete", icon: <FolderTree className="w-3.5 h-3.5" /> }, () => dockPanel("browse", instance.id, instance.name || instance.id)],
              ] as [{ label: string; says: string; icon: React.ReactNode }, () => void][];
              if (!collapsed) {
                return dockActions.map(([info, action]) => (
                  <button
                    key={info.label}
                    onClick={action}
                    title={info.says}
                    className="flex items-center gap-1.5 rounded border border-zinc-300 px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50 hover:border-zinc-400 transition-colors"
                  >
                    {info.icon}
                    {info.label}
                  </button>
                ));
              }
              return (
                <div className="relative">
                  <button
                    onClick={() => setMenuOpen((o) => !o)}
                    aria-label="More actions"
                    aria-expanded={menuOpen}
                    title="More panels (not enough room to show every button)"
                    className="rounded border border-zinc-300 px-2 py-1 font-mono text-xs font-medium text-zinc-700 hover:bg-zinc-50"
                  >
                    {">>"}
                  </button>
                  {menuOpen && (
                    <div className="absolute right-0 z-30 mt-1 w-32 rounded border border-zinc-200 bg-white py-1 shadow-lg">
                      {dockActions.map(([info, action]) => (
                        <button
                          key={info.label}
                          title={info.says}
                          onClick={() => {
                            setMenuOpen(false);
                            action();
                          }}
                          className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs text-zinc-700 hover:bg-zinc-50 transition-colors"
                        >
                          {info.icon}
                          {info.label}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })()}
          {confirming ? (
            <div className="flex items-center gap-2">
              <span className="text-xs text-zinc-500">
                {connected
                  ? "Terminate?"
                  : "No connection, so no files can be saved first. Terminate?"}
              </span>
              <button
                onClick={() => terminate(false)}
                disabled={busy !== ""}
                title={
                  connected
                    ? "Saves the instance's scratch files first (Settings decides where), then stops the billing"
                    : "Everything on its own disk is lost. A filesystem or data volume is kept."
                }
                className="rounded bg-red-600 px-3 py-1 text-xs font-medium text-white hover:bg-red-500 disabled:opacity-50"
              >
                {connected
                  ? busy === "terminating"
                    ? "Saving your files..."
                    : "Save files & terminate"
                  : busy === "terminating"
                    ? "Terminating..."
                    : "Terminate without saving"}
              </button>
              <button
                onClick={() => setConfirming(false)}
                disabled={busy !== ""}
                className="rounded border border-zinc-300 px-3 py-1 text-xs hover:bg-zinc-50"
              >
                Cancel
              </button>
            </div>
          ) : (
            <>
              {outOfReach && (
                <button
                  onClick={restart}
                  disabled={busy !== ""}
                  className="rounded border border-zinc-300 px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                >
                  {busy === "restarting" ? "Restarting..." : "Restart"}
                </button>
              )}
              <button
                onClick={() => setConfirming(true)}
                className="rounded border border-red-200 px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50"
              >
                Terminate
              </button>
            </>
          )}
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-1 text-sm md:grid-cols-4">
        <div>
          <dt className="text-xs text-zinc-400">SSH connection</dt>
          <dd className="mt-0.5">
            <StatusBadge status={instance.connection_state} />
          </dd>
        </div>
        <div>
          <dt className="text-xs text-zinc-400">Mode</dt>
          <dd className="mt-0.5 text-zinc-700">
            {instance.connection_mode ?? "unknown"}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-zinc-400">IP</dt>
          <dd className="mt-0.5 font-mono text-xs text-zinc-700">
            {instance.ip ?? "assigning..."}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-zinc-400">Filesystem</dt>
          <dd className="mt-0.5 text-zinc-700">
            {instance.filesystems.join(", ") || "none"}
          </dd>
        </div>
      </dl>

      {instance.saving_files && (
        <p className="mt-2 text-xs font-medium text-amber-700">
          Saving its files. This goes on with the page closed, and can take an
          hour when there is a lot.
        </p>
      )}

      {instance.idle && (connected || neverAnswered) && (
        <div className="mt-2 flex items-center gap-2 text-xs">
          {instance.idle.keep_alive ? (
            <span className="text-emerald-700">
              Idle auto-termination is off; this instance runs until you
              terminate it
              {instance.max_lifetime_seconds
                ? " or it reaches its max lifetime below (keep-alive does not lift that)"
                : ""}
              .
            </span>
          ) : neverAnswered ? (
            <span className="text-zinc-500">
              Idle timeout: {Math.round(instance.idle.timeout_seconds / 60)}m
            </span>
          ) : (
            <span
              className={
                instance.idle.timeout_seconds - instance.idle.idle_seconds <
                300
                  ? "font-medium text-amber-700"
                  : "text-zinc-500"
              }
            >
              Idle {Math.floor(instance.idle.idle_seconds / 60)}m; auto
              terminates after{" "}
              {Math.round(instance.idle.timeout_seconds / 60)}m idle (
              {Math.max(
                0,
                Math.ceil(
                  (instance.idle.timeout_seconds -
                    instance.idle.idle_seconds) /
                    60,
                ),
              )}
              m left)
            </span>
          )}
          {editingTimeout ? (
            <form
              onSubmit={async (e) => {
                e.preventDefault();
                try {
                  await api.setIdleTimeout(instance.id, newTimeout ? parseInt(newTimeout, 10) : null);
                  setEditingTimeout(false);
                  onChanged();
                } catch (err) {
                  setError(err instanceof ApiError ? err.message : String(err));
                }
              }}
              className="flex items-center gap-1.5"
            >
              <select
                autoFocus
                value={newTimeout}
                onChange={(e) => setNewTimeout(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-xs"
              >
                <option value="">Default</option>
                <option value="1800">30 min</option>
                <option value="3600">1 hour</option>
                <option value="7200">2 hours</option>
                <option value="14400">4 hours</option>
                <option value="28800">8 hours</option>
              </select>
              <button type="submit" className="rounded bg-zinc-900 px-2 py-0.5 text-xs text-white">Save</button>
              <button type="button" onClick={() => setEditingTimeout(false)} className="text-zinc-500">Cancel</button>
            </form>
          ) : (
            <button
              onClick={() => {
                setNewTimeout(instance.idle!.timeout_seconds.toString());
                setEditingTimeout(true);
              }}
              className="text-zinc-400 hover:text-zinc-700"
              title="Edit idle timeout"
            >
              (edit)
            </button>
          )}
          <button
            onClick={toggleKeepAlive}
            className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-50"
          >
            {instance.idle.keep_alive ? "Resume auto-off" : "Keep alive"}
          </button>
        </div>
      )}

      {/* The launch's bootstrap script, and ONLY when the field is there:
          absent means either no script or one that has not started, and a
          line reading "no bootstrap" for both would be a guess. Four states,
          rendered as literally as the backend reports them. */}
      {instance.bootstrap ? (
        <p
          className={`mt-2 text-xs ${
            instance.bootstrap.state === "exited" &&
            instance.bootstrap.exit_code !== 0
              ? "font-medium text-red-700"
              : "text-zinc-500"
          }`}
        >
          {instance.bootstrap.state === "running"
            ? "Bootstrap script is still running. The instance counts as busy while it works, so the idle timeout will not reap it."
            : instance.bootstrap.state === "exited"
              ? instance.bootstrap.exit_code === 0
                ? "Bootstrap script finished successfully."
                : `Bootstrap script failed (exit ${instance.bootstrap.exit_code}). The instance was left running and nothing was destroyed.`
              : instance.bootstrap.state === "vanished"
                ? "Bootstrap script ended without recording a result, so how it ended is not knowable. A reboot or something stopping it would both look like this."
                : "Bootstrap script state unknown: this instance cannot be reached right now, which says nothing about whether the script is still running."}
          {instance.bootstrap.state === "exited" && instance.bootstrap.exit_code !== 0 ? (
            <>
              {" "}
              <button
                type="button"
                onClick={() => setDetachedOpen(instance.bootstrap?.handle ?? "")}
                className="underline"
              >
                {instance.bootstrap.reason ? "See its log" : "See why in its log"}
              </button>
              {instance.bootstrap.reason ? (
                <span className="mt-0.5 block break-words font-normal">
                  {instance.bootstrap.reason}
                </span>
              ) : null}
            </>
          ) : null}
        </p>
      ) : null}

      {/* The ceiling sits OUTSIDE the connected/idle block on purpose: a box
          that has dropped off SSH past its ceiling is the one whose limit the
          user most needs to see, and `idle` is null for exactly that box. */}
      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
        {instance.max_lifetime_seconds ? (
          <span
            className={
              instance.ceiling_seconds_remaining !== null &&
              instance.ceiling_seconds_remaining < 900
                ? "font-medium text-amber-700"
                : "text-zinc-500"
            }
          >
            Max lifetime {Math.round(instance.max_lifetime_seconds / 3600)}h
            {instance.ceiling_seconds_remaining === null
              ? " (start time unknown, so no countdown)"
              : instance.ceiling_seconds_remaining > 0
                ? ` (${Math.ceil(instance.ceiling_seconds_remaining / 60)}m left)`
                : " (reached)"}
            . Manifold terminates it then, if it can reach it and save its
            files first.
            {instance.ceiling_deferred_by
              ? ` Holding off: ${instance.ceiling_deferred_by}.`
              : ""}
          </span>
        ) : (
          <span className="text-zinc-400">
            No max lifetime; this instance bills until it is idle or you stop
            it.
          </span>
        )}
        {/* The ACTIVE-anchored ceiling (Phase 97): run time, boot excluded.
            Only rendered when set - and its countdown distinguishes "not
            active yet, no clock" from a real number. */}
        {instance.max_active_seconds ? (
          <span
            className={
              instance.active_seconds_remaining !== null &&
              instance.active_seconds_remaining < 900
                ? "font-medium text-amber-700"
                : "text-zinc-500"
            }
          >
            Max active {Math.round(instance.max_active_seconds / 3600)}h
            {instance.active_seconds_remaining === null
              ? " (clock starts when the instance is active)"
              : instance.active_seconds_remaining > 0
                ? ` (${Math.ceil(instance.active_seconds_remaining / 60)}m left)`
                : " (reached)"}
            {". Counted from health-check pass, so boot never spent it."}
          </span>
        ) : null}
        {editingCeiling ? (
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              try {
                await api.setMaxLifetime(
                  instance.id,
                  newCeiling ? parseInt(newCeiling, 10) : null,
                );
                setEditingCeiling(false);
                onChanged();
              } catch (err) {
                // The backend REJECTS a value under its minimum rather than
                // clamping it, and the message explains the boot budget.
                setError(err instanceof ApiError ? err.message : String(err));
              }
            }}
            className="flex items-center gap-1.5"
          >
            <select
              autoFocus
              value={newCeiling}
              onChange={(e) => setNewCeiling(e.target.value)}
              className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-xs"
            >
              <option value="">None</option>
              <option value="7200">2 hours</option>
              <option value="14400">4 hours</option>
              <option value="28800">8 hours</option>
              <option value="86400">24 hours</option>
              <option value="259200">3 days</option>
            </select>
            <button type="submit" className="rounded bg-zinc-900 px-2 py-0.5 text-xs text-white">Save</button>
            <button type="button" onClick={() => setEditingCeiling(false)} className="text-zinc-500">Cancel</button>
          </form>
        ) : (
          <button
            onClick={() => {
              setNewCeiling(
                instance.max_lifetime_seconds
                  ? String(Math.round(instance.max_lifetime_seconds))
                  : "",
              );
              setEditingCeiling(true);
            }}
            className="text-zinc-400 hover:text-zinc-700"
            title="Total lifetime from launch acceptance, boot included"
          >
            (edit)
          </button>
        )}
      </div>

      {everConnected && <TelemetryChart key={instance.id} instanceId={instance.id} />}

      {everConnected && (
        <div className="mt-3 rounded border border-zinc-200 bg-zinc-50 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-sm font-medium text-zinc-700">IDE, SSH &amp; Background Runs</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setDetachedOpen("")}
                className="rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-100"
                title="Inspect detached background commands and log tails on this instance"
              >
                Detached Runs
              </button>
              {!ideInfo ? (
                <button
                  onClick={async () => {
                    setAttachingIde(true);
                    try {
                      const info = await api.attachIDE(instance.id);
                      setIdeInfo(info);
                    } catch (err) {
                      setError(err instanceof ApiError ? err.message : String(err));
                    } finally {
                      setAttachingIde(false);
                    }
                  }}
                  disabled={attachingIde}
                  className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
                >
                  {attachingIde ? "Configuring..." : "Configure Attach"}
                </button>
              ) : (
                <>
                  <a href={ideInfo.vscode_url} className="rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50">
                    Open in VS Code
                  </a>
                  <a href={ideInfo.cursor_url} className="rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50">
                    Open in Cursor
                  </a>
                </>
              )}
            </div>
          </div>
          {ideInfo && (
            <div className="mt-2 flex items-center gap-2 rounded bg-white p-2 text-xs font-mono text-zinc-600 border border-zinc-200">
              <span className="flex-1">{ideInfo.ssh_command}</span>
              <CopyButton
                text={ideInfo.ssh_command}
                className="rounded border border-zinc-300 px-2 py-0.5 hover:bg-zinc-50"
              />
            </div>
          )}
        </div>
      )}

      {/* Terminal, Chat, Files, and Browse all live in the DOCK (buttons
          above): they survive page navigation there, snap bottom or right,
          and sit side by side with the local shell instead of stretching
          this card. */}

      {homeFiles && (
        <div className="mt-3 rounded border border-amber-300 bg-amber-50 p-3">
          <p className="text-sm font-medium text-amber-900">
            Still running: {homeFiles.count} file
            {homeFiles.count === 1 ? "" : "s"} in its home folder would be deleted
          </p>
          <p className="mt-1 text-xs text-amber-800">
            Manifold does not save the home folder ({formatBytes(homeFiles.size_bytes)}).
            To keep something, move it to{" "}
            <span className="font-mono">/workspace/ephemeral</span> in the terminal
            and terminate again. The instance is still billing.
          </p>
          <ul className="mt-2 max-h-40 overflow-y-auto font-mono text-xs text-amber-900">
            {homeFiles.files.map((f) => (
              <li key={f.path} className="flex justify-between gap-4 py-0.5">
                <span className="truncate">{f.path}</span>
                <span className="shrink-0 text-amber-700">
                  {formatBytes(f.size_bytes)}
                </span>
              </li>
            ))}
          </ul>
          {homeFiles.count > homeFiles.files.length && (
            <p className="mt-1 text-xs text-amber-800">
              and {homeFiles.count - homeFiles.files.length} smaller ones
            </p>
          )}
          {!!homeFiles.others?.count && (
            <p className="mt-1 text-xs text-amber-800">
              and {homeFiles.others.count} other file
              {homeFiles.others.count === 1 ? "" : "s"} such as scripts and logs, the
              newest: <span className="font-mono">{homeFiles.others.newest.join(", ")}</span>
            </p>
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              onClick={() => terminate(false, true)}
              disabled={busy !== ""}
              className="rounded border border-red-300 px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
            >
              {busy === "terminating" ? "Terminating..." : "Delete them and terminate"}
            </button>
            <button
              onClick={() => setHomeFiles(null)}
              disabled={busy !== ""}
              className="rounded border border-zinc-300 px-3 py-1 text-xs hover:bg-zinc-50"
            >
              Keep running
            </button>
          </div>
        </div>
      )}

      {blockedFiles && (
        <div className="mt-3 rounded border border-amber-300 bg-amber-50 p-3">
          <p className="text-sm font-medium text-amber-900">
            Kept running: {whatIsLeft(blockedFiles)} could not be saved
          </p>
          <p className="mt-1 text-xs text-amber-800">
            Manifold tried to save this instance&apos;s scratch disk before
            shutting it down and could not. It is still billing, because losing
            these files is permanent and an extra billing hour is not.
          </p>

          {blockedRescue && (
            <p className="mt-2 text-xs text-amber-800">
              {blockedRescue.files_found === null ? (
                <>
                  Could not look at the instance just now, so these files from
                  the last look still count:{" "}
                  <span className="font-mono">{blockedRescue.check_error}</span>
                </>
              ) : blockedRescue.downloaded.length > 0 ? (
                <>
                  Saved {blockedRescue.downloaded.length} file(s) to{" "}
                  <span className="font-mono">{blockedRescue.local_dir}</span>.
                  These are not saved:
                </>
              ) : !instance.filesystems.length ? (
                <>It has no filesystem that they could be copied to.</>
              ) : blockedRescue.sync_error ? (
                <>
                  Could not copy to its filesystem:{" "}
                  <span className="font-mono">{blockedRescue.sync_error}</span>
                </>
              ) : (
                <>
                  Nowhere to put them: turn on a destination in{" "}
                  <a href="/settings?tab=limits" className="underline">
                    Settings
                  </a>
                  .
                </>
              )}
            </p>
          )}

          <ul className="mt-2 max-h-40 overflow-y-auto font-mono text-xs text-amber-900">
            {blockedFiles.map((f) => (
              <li key={f.path} className="flex justify-between gap-4 py-0.5">
                <span className="truncate">{f.path}</span>
                <span className="shrink-0 text-amber-700">
                  {f.size_bytes === null ? "cannot be read" : formatBytes(f.size_bytes)}
                </span>
              </li>
            ))}
          </ul>
          {whyNotHere && (
            <p className="mt-1 break-words text-xs text-amber-800">
              Not copied to this computer: {whyNotHere}
            </p>
          )}

          <div className="mt-3 flex flex-wrap gap-2">
            {canCopyHere && (
              <button
                onClick={() => terminate(false, false, true)}
                disabled={busy !== ""}
                className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
              >
                {busy === "rescuing"
                  ? "Saving..."
                  : "Copy them to this computer, then terminate"}
              </button>
            )}
            {(instance.filesystems.length > 0 || !canCopyHere) && (
              <button
                onClick={retryRescue}
                disabled={busy !== ""}
                className="rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium hover:bg-zinc-50 disabled:opacity-50"
              >
                {busy === "rescuing"
                  ? "Saving..."
                  : "Try saving them again, then terminate"}
              </button>
            )}
            <button
              onClick={() => terminate(true)}
              disabled={busy !== ""}
              className="rounded border border-red-300 px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
            >
              Terminate anyway (lose {whatIsLeft(blockedFiles)})
            </button>
            <button
              onClick={() => setBlockedFiles(null)}
              disabled={busy !== ""}
              className="rounded border border-zinc-300 px-3 py-1 text-xs hover:bg-zinc-50"
            >
              Keep running
            </button>
          </div>
        </div>
      )}

      {detachedOpen !== null && (
        <DetachedCommandsModal
          instanceId={instance.id}
          instanceLabel={instance.name || instance.id}
          firstShown={detachedOpen || null}
          onClose={() => setDetachedOpen(null)}
        />
      )}

      {notice && <p className="mt-2 text-xs text-emerald-700">{notice}</p>}
      {instance.low_disks?.map((disk) => (
        <p key={disk.path} className="mt-2 text-xs font-medium text-amber-700">
          Disk nearly full: {formatBytes(disk.free_bytes)} of{" "}
          {formatBytes(disk.total_bytes)} free ({disk.path})
        </p>
      ))}
      {instance.setup_problem && (
        <p className="mt-2 break-words text-xs text-amber-700">
          {instance.setup_problem}
        </p>
      )}
      {(instance.connection_error || outOfReach) && (
        <p className="mt-2 text-xs text-amber-700">
          Connection: {instance.connection_error || "none"}
          {outOfReach &&
            ". It costs money meanwhile" +
              (neverAnswered
                ? `: ${instance.activity?.reason}. `
                : ", and the idle timeout does not end it. ") +
              (instance.restart_asked_at
                ? `Its cloud was asked to restart it at ${new Date(
                    instance.restart_asked_at,
                  ).toLocaleTimeString()}, which can take some minutes.`
                : neverAnswered
                  ? ""
                  : "If it hangs, try Restart first: ending it deletes its files.")}
        </p>
      )}
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
    </motion.div>
  );
}

function DetachedCommandsModal({
  instanceId,
  instanceLabel,
  firstShown,
  onClose,
}: {
  instanceId: string;
  instanceLabel: string;
  firstShown: string | null;
  onClose: () => void;
}) {
  const loadList = useCallback(() => api.detachedCommands(instanceId), [instanceId]);
  const {
    data: rows,
    error,
    stale,
    lastSuccess,
    refresh,
  } = usePolling<DetachedCommandRow[]>(loadList, 4000);
  const [selectedHandle, setSelectedHandle] = useState<string | null>(firstShown);

  return (
    <ModalPortal onClose={onClose} labelledBy="detached-commands-title">
      <div className="absolute inset-0 bg-black/50 backdrop-blur-sm" onClick={onClose} />
      <div className="relative z-10 my-auto max-h-[calc(100vh-2rem)] w-full max-w-3xl overflow-y-auto rounded-xl border border-zinc-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3 border-b border-zinc-200 pb-3">
          <div>
            <h3 id="detached-commands-title" className="text-base font-semibold text-zinc-900">
              Detached Background Commands
            </h3>
            <p className="text-xs text-zinc-500">
              Instance <span className="font-mono">{instanceLabel}</span> · Survives SSH disconnects; logs live at{" "}
              <span className="font-mono">~/.manifold/detached/</span>
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={refresh}
              className="rounded border border-zinc-300 px-2.5 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
            >
              Refresh
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-zinc-300 px-2.5 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
            >
              Close
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-4">
          <PollErrorBanner
            error={error}
            stale={stale}
            lastSuccess={lastSuccess}
            what="detached commands"
          />

          {rows === null ? (
            <p className="text-xs text-zinc-400">Loading detached commands...</p>
          ) : rows.length === 0 ? (
            <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-xs text-zinc-500">
              No detached commands recorded on this instance.
            </p>
          ) : (
            <div className="space-y-2">
              {rows.map((row) => {
                const active = selectedHandle === row.handle;
                const settled = row.exited_at != null;
                return (
                  <div
                    key={row.handle}
                    className={`rounded-lg border p-3 ${
                      active ? "border-teal-300 bg-teal-50/40" : "border-zinc-200 bg-zinc-50/50"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-xs font-medium text-zinc-900">
                          {row.handle}
                        </span>
                        {settled ? (
                          <Badge
                            label={
                              row.exit_code === 0
                                ? "exit 0"
                                : row.exit_code != null
                                  ? `exit ${row.exit_code}`
                                  : "vanished"
                            }
                            tone={row.exit_code === 0 ? "green" : "amber"}
                          />
                        ) : (
                          <Badge label="active / unprobed" tone="zinc" />
                        )}
                        {row.note && (
                          <span className="truncate text-xs text-zinc-600">{row.note}</span>
                        )}
                      </div>
                      <div className="flex items-center gap-2 text-[11px] text-zinc-500">
                        <span>{formatDate(row.started_at)}</span>
                        <button
                          type="button"
                          onClick={() =>
                            setSelectedHandle(active ? null : row.handle)
                          }
                          className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
                        >
                          {active ? "Hide tail" : "Probe & tail"}
                        </button>
                      </div>
                    </div>
                    <p className="mt-1.5 truncate font-mono text-[11px] text-zinc-600" title={row.command}>
                      {row.command ? `$ ${row.command}` : "The launch's script. A viewer does not see what it says."}
                    </p>
                    {row.reason ? (
                      <p className="mt-1 break-words text-[11px] text-red-700">{row.reason}</p>
                    ) : null}
                    {active && (
                      <DetachedCommandTail
                        instanceId={instanceId}
                        handle={row.handle}
                      />
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </ModalPortal>
  );
}

function DetachedCommandTail({
  instanceId,
  handle,
}: {
  instanceId: string;
  handle: string;
}) {
  const loadStatus = useCallback(
    () => api.detachedCommandStatus(instanceId, handle),
    [instanceId, handle],
  );
  const { data, error } = usePolling<DetachedCommandStatus>(loadStatus, 3000);

  if (error) {
    return (
      <p className="mt-2 rounded border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-700">
        Probe failed: {error}
      </p>
    );
  }
  if (!data) {
    return <p className="mt-2 text-xs text-zinc-400">Probing live status &amp; log tail...</p>;
  }
  return (
    <div className="mt-2 space-y-1.5 border-t border-zinc-200 pt-2">
      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        <Badge
          label={data.state}
          tone={
            data.state === "running"
              ? "green"
              : data.state === "exited" && data.exit_code === 0
                ? "green"
                : data.state === "unreachable"
                  ? "amber"
                  : "zinc"
          }
        />
        {data.exit_code !== null && (
          <span className="font-mono text-zinc-600">exit_code={data.exit_code}</span>
        )}
        {data.created_by && (
          <span className="text-zinc-400">by {data.created_by}</span>
        )}
      </div>
      {data.log_tail != null ? (
        <pre className="max-h-60 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2.5 font-mono text-[11px] leading-relaxed text-zinc-800 whitespace-pre-wrap break-words">
          {data.log_tail || "(log is empty)"}
        </pre>
      ) : (
        <p className="text-xs text-zinc-500">
          Log tail unavailable ({data.state === "unreachable" ? "instance unreachable" : "no log returned"}).
        </p>
      )}
    </div>
  );
}
