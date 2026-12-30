"use client";

import { useRef, useState } from "react";
import { notSent } from "@/components/UploadFolderButton";
import { fromHandle, fromInput, pickFolder, type Chosen } from "@/lib/folderPick";
import type { Picked } from "@/lib/jobFiles";

// Two buttons to choose files of this computer, or a folder. What was chosen
// goes to `onPick`; nothing is sent here.
export function ChooseFiles({
  several = true,
  words,
  className,
  disabled = false,
  hidden = false,
  onPick,
  children,
}: {
  several?: boolean; // false: one file, and no folder
  words: { files: string; folder: string };
  className: string; // of the buttons
  disabled?: boolean;
  hidden?: boolean; // the buttons; the inputs stay
  onPick: (picked: Picked) => void;
  children?: React.ReactNode; // beside the buttons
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

  return (
    <>
      <input
        ref={files}
        type="file"
        multiple={several}
        className="hidden"
        onChange={(e) => {
          const chosen = [...(e.target.files ?? [])];
          e.target.value = ""; // the same file can be chosen again
          setProblem("");
          if (chosen.length > 0) onPick(chosen);
        }}
      />
      {several && (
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
      {!hidden && (
        <p className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className={className}
            disabled={reading || disabled}
            onClick={() => files.current?.click()}
          >
            {words.files}
          </button>
          {several && (
            <button
              type="button"
              className={className}
              disabled={reading || disabled}
              onClick={async () => {
                const handle = await pickFolder(() => folders.current?.click());
                if (handle) take(() => fromHandle(handle));
              }}
            >
              {reading ? "Reading the folder..." : words.folder}
            </button>
          )}
          {children}
        </p>
      )}
      {problem && <p className="mt-1 text-red-600">{problem}</p>}
    </>
  );
}
