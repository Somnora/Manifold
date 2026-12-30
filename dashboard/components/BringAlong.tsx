"use client";

import { useRef, useState } from "react";
import { notSent } from "@/components/UploadFolderButton";
import { fromHandle, fromInput, pickFolder, type Chosen } from "@/lib/folderPick";
import { formatBytes } from "@/lib/format";
import { sizeOf, type Along, type Picked } from "@/lib/jobFiles";

const button =
  "rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100 disabled:opacity-50";

// Under a field of the job form that names a file on the filesystem: the file
// can come from this computer. It is only chosen here, and sent with the job.
export function BringAlong({
  folder,
  picked,
  onPick,
}: {
  folder: boolean;
  picked: Picked | undefined;
  onPick: (picked: Picked | undefined) => void;
}) {
  const files = useRef<HTMLInputElement>(null);
  const folders = useRef<HTMLInputElement>(null);
  const [reading, setReading] = useState(false);
  const [problem, setProblem] = useState("");

  async function take(read: () => Chosen | Promise<Chosen>) {
    setReading(true);
    setProblem("");
    try {
      const chosen = await read();
      if (chosen.items.length > 0) onPick(chosen);
      else setProblem(`There is no file to send in ${chosen.name}.${notSent(chosen)}`);
    } catch (err) {
      setProblem(`The folder could not be read: ${err instanceof Error ? err.message : err}`);
    } finally {
      setReading(false);
    }
  }

  const what = !picked ? null : Array.isArray(picked)
    ? {
        name: picked.length === 1 ? picked[0].name : `${picked.length} files`,
        size: picked.reduce((sum, file) => sum + file.size, 0),
        left: "",
      }
    : {
        name: `${picked.name}/ (${picked.items.length} file${picked.items.length === 1 ? "" : "s"})`,
        size: sizeOf(picked),
        left: notSent(picked),
      };

  return (
    <div className="mt-1.5 text-xs text-zinc-500" data-along>
      <input
        ref={files}
        type="file"
        multiple={folder}
        className="hidden"
        onChange={(e) => {
          const chosen = [...(e.target.files ?? [])];
          e.target.value = ""; // the same file can be chosen again
          setProblem("");
          if (chosen.length > 0) onPick(chosen);
        }}
      />
      {folder && (
        <input
          ref={(element) => {
            folders.current = element;
            element?.setAttribute("webkitdirectory", "");
          }}
          type="file"
          className="hidden"
          onChange={(e) => {
            const chosen = [...(e.target.files ?? [])];
            e.target.value = "";
            if (chosen.length > 0) take(() => fromInput(chosen));
          }}
        />
      )}
      {what ? (
        <p className="flex flex-wrap items-center gap-2">
          <span className="break-all text-teal-700">
            {what.name}, {formatBytes(what.size)}, comes from this computer with the job.
          </span>
          <button type="button" className={button} onClick={() => onPick(undefined)}>
            Leave it out
          </button>
          {what.left && <span className="w-full">{what.left.trim()}</span>}
        </p>
      ) : (
        <p className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className={button}
            disabled={reading}
            onClick={() => files.current?.click()}
          >
            {folder ? "Choose files" : "Choose a file"}
          </button>
          {folder && (
            <button
              type="button"
              className={button}
              disabled={reading}
              onClick={async () => {
                const handle = await pickFolder(() => folders.current?.click());
                if (handle) take(() => fromHandle(handle));
              }}
            >
              {reading ? "Reading the folder..." : "Choose a folder"}
            </button>
          )}
          <span>from this computer, or name one that is on the filesystem already.</span>
        </p>
      )}
      {problem && <p className="mt-1 text-red-600">{problem}</p>}
    </div>
  );
}

// Files that no field of the form names: the data that a config or a script
// reads. Each has its place on the filesystem, which can be typed.
export function MoreFiles({
  files,
  onChange,
}: {
  files: Along[];
  onChange: (files: Along[]) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="space-y-2 text-xs text-zinc-500" data-more-files>
      {files.map((file, i) => (
        <div key={i} className="flex flex-wrap items-center gap-2">
          <label className="min-w-0 flex-1">
            <span className="mb-1 block text-teal-700">
              {file.what.name}, {formatBytes(sizeOf(file.what))}, comes from this
              computer to this place on the filesystem
            </span>
            <input
              className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm text-zinc-800"
              value={file.path}
              required
              onChange={(e) =>
                onChange(files.map((f, n) => (n === i ? { ...f, path: e.target.value } : f)))
              }
            />
          </label>
          <button
            type="button"
            className={`${button} self-end`}
            onClick={() => onChange(files.filter((_, n) => n !== i))}
          >
            Leave it out
          </button>
        </div>
      ))}
      <input
        ref={input}
        type="file"
        multiple
        className="hidden"
        onChange={(e) => {
          const chosen = [...(e.target.files ?? [])];
          e.target.value = "";
          onChange([
            ...files,
            ...chosen.map((what) => ({ path: `datasets/${what.name}`, what })),
          ]);
        }}
      />
      <p className="flex flex-wrap items-center gap-2">
        <button type="button" className={button} onClick={() => input.current?.click()}>
          Bring other files
        </button>
        <span>that the job reads, such as the data its config names.</span>
      </p>
    </div>
  );
}
