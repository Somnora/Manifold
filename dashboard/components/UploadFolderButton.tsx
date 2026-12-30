"use client";

import { useRef, useState } from "react";
import {
  fromHandle,
  fromInput,
  pickFolder,
  type Chosen,
} from "@/lib/folderPick";
import { formatBytes } from "@/lib/format";
import { uploadFolder } from "@/lib/uploads";

// Sends a whole folder into `dest`. How far it is, and why one failed, is in
// the UploadList; `onNotice` gets what to say when it has ended.
export function UploadFolderButton({
  instanceId,
  dest,
  className,
  onNotice,
}: {
  instanceId: string;
  dest: string;
  className: string;
  onNotice: (notice: string) => void;
}) {
  const [uploading, setUploading] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function choose() {
    const folder = await pickFolder(() => input.current?.click());
    if (folder) send(() => fromHandle(folder));
  }

  async function send(look: () => Chosen | Promise<Chosen>) {
    setUploading(true);
    onNotice("");
    try {
      let chosen: Chosen;
      try {
        chosen = await look();
      } catch (err) {
        onNotice(`Nothing was sent, the folder cannot be read: ${err}`);
        return;
      }
      const { name, items } = chosen;
      if (items.length === 0) {
        onNotice(`Nothing was sent, no file was found in ${name}.${notSent(chosen)}`);
        return;
      }
      const done = await uploadFolder(instanceId, chosen, dest);
      onNotice(
        done
          ? `Uploaded ${name}: ${items.length} ${items.length === 1 ? "file" : "files"} (${formatBytes(done.bytes)}) to ${done.path}.${notSent(chosen)}`
          : `Stopped ${name}. None of its files were put on the instance.`,
      );
    } catch {
      // UploadList says why.
    } finally {
      setUploading(false);
      if (input.current) input.current.value = "";
    }
  }

  return (
    <>
      <input
        ref={(element) => {
          input.current = element;
          // React does not know this attribute.
          element?.setAttribute("webkitdirectory", "");
        }}
        type="file"
        aria-label="Folder to upload"
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          if (files.length > 0) send(() => fromInput(files));
        }}
      />
      <button
        onClick={choose}
        disabled={uploading}
        className={className}
        title="Send a whole folder. Files of the same name there are replaced, others stay. Not sent: links, .git, node_modules, virtual environments and .env files."
      >
        {uploading ? "Uploading..." : "Upload folder"}
      </button>
    </>
  );
}

export function notSent({ leftOut, mayLack }: Chosen): string {
  const more = leftOut.length > 5 ? ` and ${leftOut.length - 5} more` : "";
  const named = leftOut.length
    ? ` Not sent: ${leftOut.slice(0, 5).join(", ")}${more}.`
    : "";
  // No browser hands over links, or says that there were any.
  return `${named} Links are never sent${
    mayLack
      ? ", and this browser may have left out files whose name begins with a dot"
      : ""
  }.`;
}
