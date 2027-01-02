"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type StoredText } from "@/lib/api";
import { API_BASE } from "@/lib/backend";
import { ask } from "@/components/Ask";
import { ModalPortal } from "@/components/ModalPortal";
import { WithLinks } from "@/components/WithLinks";
import { formatBytes, formatDate } from "@/lib/format";

/** Folders of a filesystem whose files a person writes. */
export const WRITTEN_BY_HAND = ["scripts/", "configs/", "specs/"];

/** A name that says: this is text. Not `.env`: what stands in there is nothing for a
 *  screen. The backend looks at what is in the file. */
export const isText = (name: string) =>
  /\.(ya?ml|jsonl?|txt|md|csv|tsv|srt|vtt|log|py|sh|toml|ini|cfg|conf|xml|html?|css|js|ts)$/i.test(name);

// A text field has only these at the end of its lines.
const lines = (text: string) => text.replace(/\r\n/g, "\n");
const said = (err: unknown) => (err instanceof ApiError ? err.message : String(err));

// A text file of a filesystem, to read it and to change it while no machine runs
// (Phase 663). "A lower batch size in its config", says a training that failed, and
// that config had to be downloaded, changed somewhere and uploaded again. A file that
// is not there yet is written here; `path` may be a folder then (Phase 664).
export function TextFile({
  filesystem,
  path,
  below = "",
  usedAt,
  onClose,
  onSaved,
}: {
  filesystem: string;
  path: string;
  // The folder that a job reads it from: it has to be saved there.
  below?: string;
  // When the job started that had this file.
  usedAt?: string | null;
  onClose: () => void;
  // With the name that it has now.
  onSaved?: (key: string) => void;
}) {
  const [file, setFile] = useState<StoredText | null>(null);
  const [text, setText] = useState("");
  const [name, setName] = useState(path);
  const [attempt, setAttempt] = useState(0);
  const [problem, setProblem] = useState("");
  const [saved, setSaved] = useState("");
  const [wrong, setWrong] = useState("");
  const [busy, setBusy] = useState(false);
  const asking = useRef(false);

  useEffect(() => {
    let late = false;
    const fresh: StoredText = { key: path, text: "", size_bytes: 0, mark: "" };
    const read = path.endsWith("/") || !path
      // Asked before somebody writes: whether anything can be saved there.
      ? api.storageFolder(filesystem, path).then(() => fresh)
      : api.storedText(filesystem, path).catch((err) => {
          if (err instanceof ApiError && err.body?.missing) return fresh;
          throw err;
        });
    read.then(
      (read) => {
        if (late) return;
        setFile(read);
        setText(lines(read.text));
        setName(read.key);
        setProblem("");
      },
      (err) => {
        if (!late) setProblem(said(err));
      },
    );
    return () => {
      late = true;
    };
  }, [filesystem, path, attempt]);

  const whole = file?.mark !== undefined;
  const fresh = file?.mark === "";
  const key = name.trim();
  const misplaced = !key.startsWith(below);
  const since = usedAt && file?.last_modified && Date.parse(file.last_modified) > Date.parse(usedAt);
  const changed = !!file && whole && (text !== lines(file.text) || key !== file.key);

  const close = useCallback(async () => {
    if (asking.current) return;
    if (changed) {
      asking.current = true;
      const yes = await ask({
        title: "Close it without saving?",
        text: fresh ? "What you wrote is lost then." : `What you changed in ${file?.key} is lost then.`,
        action: "Close it",
        no: "Go on",
      });
      // Not at once: the key that answered the question comes here as well.
      setTimeout(() => { asking.current = false; });
      if (!yes) return;
    }
    onClose();
  }, [changed, fresh, file?.key, onClose]);

  const ready = changed && !!key && !key.endsWith("/") && !misplaced && !busy;
  async function save() {
    if (!file || !ready) return;
    setBusy(true);
    setProblem("");
    setSaved("");
    setWrong("");
    const all = file.text.includes("\r\n") ? text.replace(/\n/g, "\r\n") : text;
    try {
      const now = await api.saveStoredText({
        filesystem,
        path: key,
        text: all,
        // Without one it is a new file.
        ...(key === file.key && !fresh && { mark: file.mark }),
      });
      setFile({ key: now.key, text: all, mark: now.mark, size_bytes: now.size_bytes });
      setName(now.key);
      setSaved(`Saved as ${now.key} on ${filesystem}.`);
      setWrong(now.wrong ?? "");
      onSaved?.(now.key);
    } catch (err) {
      setProblem(said(err));
    } finally {
      setBusy(false);
    }
  }

  async function download() {
    try {
      await api.startDownload(`${API_BASE}${api.storageFilePath(filesystem, file?.key ?? path)}`);
    } catch (err) {
      setProblem(said(err));
    }
  }

  const button = "rounded border border-zinc-300 px-3 py-1.5 text-sm text-zinc-700 hover:bg-zinc-50";
  return (
    <ModalPortal onClose={close} labelledBy="text-file-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={close} />
      <div
        // What everybody presses who has changed a text. A browser would save the page.
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
            e.preventDefault();
            void save();
          }
        }}
        className="relative z-10 flex max-h-[calc(100vh-2rem)] w-full max-w-4xl flex-col gap-3 rounded-xl border border-zinc-200 bg-white p-5 shadow-2xl"
      >
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 id="text-file-title" className="break-all font-mono text-sm font-semibold">
              {fresh ? "A new file" : (file?.key ?? path)}
            </h3>
            <p className="text-xs text-zinc-500">
              on {filesystem}
              {file && !fresh && `, ${formatBytes(file.size_bytes)}`}
              {file?.last_modified && `, changed ${formatDate(file.last_modified)}`}
            </p>
          </div>
          <button type="button" onClick={close} className={button}>
            Close
          </button>
        </div>
        {!file && !problem && <p className="text-sm text-zinc-500">Loading...</p>}
        {file && (
          <>
            {fresh && !path.endsWith("/") && path && (
              <p className="break-words text-xs text-zinc-600">
                {path} is not there yet. What you write here becomes it.
              </p>
            )}
            {since && (
              <p className="text-xs text-amber-800">
                The file was changed after this job started, so the job may have had another text.
              </p>
            )}
            {!whole && (
              <p className="text-xs text-amber-800">
                This is only its beginning, {formatBytes(file.shown_bytes ?? 0)} of{" "}
                {formatBytes(file.size_bytes)}. Download it to see all of it or to change it.
              </p>
            )}
            <textarea
              aria-label="What is in the file"
              value={text}
              readOnly={!whole || busy}
              onChange={(e) => {
                setText(e.target.value);
                setSaved("");
              }}
              spellCheck={false}
              className="h-[55vh] min-h-32 w-full resize-none rounded border border-zinc-300 bg-white p-3 font-mono text-xs leading-relaxed"
            />
          </>
        )}
        {problem && (
          <p className="text-sm text-red-700">
            <WithLinks text={problem} />
            {!file && (
              <button
                type="button"
                className="ml-3 rounded border border-red-300 px-2 py-0.5 text-xs hover:bg-red-100"
                onClick={() => {
                  setProblem("");
                  setAttempt((n) => n + 1);
                }}
              >
                Try again
              </button>
            )}
          </p>
        )}
        {saved && <p className="break-words text-sm text-emerald-700">{saved}</p>}
        {wrong && (
          <p className="break-words text-sm text-amber-800">
            A program that reads it will not understand it: {wrong}.
          </p>
        )}
        {file && (
          <div className="flex flex-wrap items-end gap-2">
            {whole && (
              <>
                <label className="min-w-0 flex-1 text-xs font-medium text-zinc-600">
                  {fresh ? "Name" : "Name. With another one, this file stays as it was"}
                  <input
                    value={name}
                    readOnly={busy}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void save();
                    }}
                    onChange={(e) => {
                      setName(e.target.value);
                      setSaved("");
                    }}
                    className="mt-1 w-full min-w-0 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
                  />
                  {misplaced && (
                    <span className="mt-1 block font-normal text-amber-800">
                      The job looks for it in {below}, so its name has to begin with that.
                    </span>
                  )}
                </label>
                <button
                  type="button"
                  onClick={save}
                  disabled={!ready}
                  className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
                >
                  {busy ? "Saving..." : "Save"}
                </button>
              </>
            )}
            {!fresh && (
              <button type="button" onClick={download} className={button}>
                Download
              </button>
            )}
          </div>
        )}
      </div>
    </ModalPortal>
  );
}
