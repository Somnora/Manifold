"use client";

// Without an SSH key of this computer in the Lambda account no machine can be
// started there. Says so and adds one: on the launch form, and where a model is
// deployed.
import { useState } from "react";
import { api, ApiError } from "@/lib/api";

export type SshKeys = Awaited<ReturnType<typeof api.sshKeys>>;

export function AddThisKey({
  sshKeys,
  onAdded,
}: {
  sshKeys: SshKeys | null; // null: not known (yet)
  onAdded: (name: string) => void;
}) {
  const [adding, setAdding] = useState(false);
  const [note, setNote] = useState("");
  const noneFits =
    sshKeys !== null &&
    sshKeys.ssh_keys.every((k) => sshKeys.opens[k] === false);

  async function add() {
    setAdding(true);
    setNote("");
    try {
      const { name, made } = await api.addSshKey();
      onAdded(name);
      setNote(
        `Added to your Lambda account as "${name}".` +
          (made ? " It is a new key: ~/.ssh/manifold_ed25519." : ""),
      );
    } catch (err) {
      setNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setAdding(false);
    }
  }

  if (!noneFits && !note) return null;
  return (
    <div className="col-span-full mt-3 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
      {noneFits && (
        <>
          {sshKeys.ssh_keys.length
            ? "None of the SSH keys in your Lambda account belongs to this computer, so Manifold could not log in to a machine. "
            : "Your Lambda account has no SSH key yet, and Manifold needs one to log in to a machine. "}
          <button
            type="button"
            onClick={add}
            disabled={adding}
            className="ml-1 rounded border border-amber-300 bg-white px-2 py-0.5 font-medium hover:bg-amber-100 disabled:opacity-50"
          >
            {adding ? "Adding..." : "Add this computer\u2019s key"}
          </button>
        </>
      )}
      {note && <p className={noneFits ? "mt-1" : ""}>{note}</p>}
    </div>
  );
}
