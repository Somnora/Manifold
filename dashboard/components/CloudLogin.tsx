"use client";

import { useState } from "react";

import { ask } from "@/components/Ask";
import { CommandLine } from "@/components/ConnectAgentPanel";
import { GoogleSignIn } from "@/components/GoogleSignIn";
import { WithLinks } from "@/components/WithLinks";
import { GuideLink } from "@/components/GuideLink";
import { api, ApiError, type CloudSaved } from "@/lib/api";
import { cloudName } from "@/lib/format";

// How a cloud is connected, in the first-run guide and under Settings.

// `works`: the cloud let Manifold in. Google's project is saved either way.
type Saved = (works: boolean) => void;

const KEYS = {
  lambda: {
    hint: "paste your Lambda Cloud API key",
    where:
      "From the Lambda Cloud console, under API keys. Manifold checks it against Lambda before it saves it.",
  },
  shadeform: {
    hint: "paste your Shadeform API key",
    where:
      "One account for the machines of many clouds. Manifold checks the key with one read-only call before it saves it.",
  },
};

// Nobody chose it, so it is said.
function newDefault(name: string | null | undefined) {
  return name ? ` ${cloudName(name)} is now the cloud for launches that name none.` : "";
}

// A key of another account, or another project: machines that Manifold started
// run on there, unseen. null: not saved.
async function unlessLeftRunning<T>(
  save: (leaveRunning: boolean) => Promise<T>,
): Promise<T | null> {
  try {
    return await save(false);
  } catch (err) {
    if (!(err instanceof ApiError) || !err.body?.left_running) throw err;
    const yes = await ask({
      title: "Leave machines running?",
      text: err.message,
      action: "Save, and leave them running",
      no: "Do not save",
    });
    return yes ? save(true) : null;
  }
}

export function CloudKeyForm({
  cloud,
  onSaved,
}: {
  cloud: keyof typeof KEYS;
  onSaved: Saved;
}) {
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const answer = await unlessLeftRunning<CloudSaved>((leave) =>
        cloud === "lambda"
          ? api.setLambdaKey(key.trim(), leave)
          : api.setShadeformKey(key.trim(), leave),
      );
      if (!answer) return;
      setNotice(
        (answer.applied_live
          ? "The key works and is in use."
          : "The key works and is saved for real mode.") + newDefault(answer.new_default),
      );
      setKey("");
      onSaved(true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit}>
      <p className="text-xs text-zinc-500">{KEYS[cloud].where}</p>
      <div className="mt-2 flex gap-2">
        <input
          type="password"
          className="min-w-0 flex-1 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
          aria-label={`API key of ${cloudName(cloud)}`}
          placeholder={KEYS[cloud].hint}
          value={key}
          readOnly={busy}
          onChange={(e) => setKey(e.target.value)}
          autoComplete="off"
        />
        <button
          type="submit"
          disabled={busy || key.trim().length < 8}
          className="shrink-0 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {busy ? "Checking..." : "Validate and save"}
        </button>
      </div>
      {notice && <p className="mt-2 text-xs text-emerald-700">{notice}</p>}
      {error && (
        <p className="mt-2 break-words text-xs text-red-700">
          <WithLinks text={error} />
        </p>
      )}
    </form>
  );
}

// Where somebody chooses a cloud that is not set up here: it can be done right
// there (Phase 530). The form comes with a click, for the guide of the first
// visit has the same one.
export function ConnectCloud({ cloud, onSaved }: { cloud: string; onSaved: Saved }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="space-y-3 text-sm text-zinc-600">
      <p>{cloudName(cloud)} is not set up here yet.</p>
      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700"
        >
          Connect {cloudName(cloud)}
        </button>
      ) : cloud === "gcp" ? (
        <GoogleForm onSaved={onSaved} />
      ) : (
        <CloudKeyForm cloud={cloud as keyof typeof KEYS} onSaved={onSaved} />
      )}
    </div>
  );
}

export function GoogleForm({ onSaved }: { onSaved: Saved }) {
  const [projectId, setProjectId] = useState("");
  const [zone, setZone] = useState("");
  const [credentialsPath, setCredentialsPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const answer = await unlessLeftRunning((leave) =>
        api.setGcpConfig(projectId.trim(), zone.trim(), credentialsPath.trim(), leave));
      if (!answer) return;
      if (answer.problem) {
        // What was typed stays: the same again is how one asks Google again.
        setError(`Saved, but it does not work yet. ${answer.problem}`);
      } else {
        setNotice(
          (answer.applied_live
            ? "Saved. Google let Manifold in."
            : "Saved for real mode.") +
            newDefault(answer.new_default) + (answer.note ? ` ${answer.note}` : ""),
        );
        setProjectId("");
        setZone("");
        setCredentialsPath("");
      }
      onSaved(!answer.problem);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const box =
    "min-w-0 flex-1 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm";
  return (
    <form onSubmit={submit} className="space-y-2">
      <p className="text-xs text-zinc-500">
        Google needs no API key. Manifold uses the login of Google&apos;s own{" "}
        <a
          href="https://cloud.google.com/sdk/docs/install"
          target="_blank"
          rel="noreferrer"
          className="text-teal-700 hover:underline"
        >
          gcloud program
        </a>{" "}
        on this computer. Sign in once:
      </p>
      <GoogleSignIn
        always
        otherwise={
          <CommandLine label="Terminal" command="gcloud auth application-default login" />
        }
      />
      <p className="text-xs text-zinc-500">
        Then name the project that pays. A new project may use no GPUs at all until
        Google raises its quota; the launch form shows it.{" "}
        <GuideLink guide="gcp">Google Cloud, step by step</GuideLink>
      </p>
      <div className="flex gap-2">
        <input
          type="text"
          className={box}
          aria-label="Project ID"
          placeholder="Project ID (e.g. manifold-ai)"
          value={projectId}
          readOnly={busy}
          onChange={(e) => setProjectId(e.target.value)}
          autoComplete="off"
        />
        <button
          type="submit"
          // Only the project id is required (the backend's own rule): the
          // normal login has no credentials file, and the zone has a default.
          disabled={busy || !projectId.trim()}
          className="shrink-0 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {busy ? "Checking..." : "Save project"}
        </button>
      </div>
      <details className="text-xs text-zinc-500">
        <summary className="cursor-pointer">Zone, or a service account (optional)</summary>
        <div className="mt-2 flex gap-2">
          <input
            type="text"
            className={box}
            aria-label="Default zone"
            placeholder="Default zone (e.g. us-central1-a)"
            value={zone}
            readOnly={busy}
            onChange={(e) => setZone(e.target.value)}
            autoComplete="off"
          />
          <input
            type="text"
            className={box}
            aria-label="Path of the service account's JSON file"
            placeholder="Path of its JSON file"
            value={credentialsPath}
            readOnly={busy}
            onChange={(e) => setCredentialsPath(e.target.value)}
            autoComplete="off"
          />
        </div>
      </details>
      {notice && <p className="text-xs text-emerald-700">{notice}</p>}
      {error && (
        <p className="break-words text-xs text-red-700">
          <WithLinks text={error} />
        </p>
      )}
    </form>
  );
}
