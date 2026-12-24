// Choosing a folder on this computer, and what of it is sent.

export type Item = { path: string; file: File }; // its place in the folder

export type Chosen = {
  name: string;
  items: Item[];
  leftOut: string[];
  // The browser may have left out more than links, and does not say so.
  mayLack: boolean;
};

// Not sent, like in the agents' upload_file (_stays_here in
// backend/app/mcp_server.py): what is made anew on the instance, and the
// files that hold keys.
const NOT_SENT = new Set([
  ".git",
  "node_modules",
  ".venv",
  "venv",
  "__pycache__",
  ".DS_Store",
]);

function staysHere(name: string): boolean {
  return (
    NOT_SENT.has(name) ||
    name === ".env" ||
    (name.startsWith(".env.") && !/\.(example|sample|template)$/.test(name))
  );
}

type Picker = () => Promise<FileSystemDirectoryHandle>;

// Chromium's own dialog for folders. The <input webkitdirectory> works there
// too, but when a link points to a folder beside it ("latest" to "run3"), that
// folder is missing from what it gives, and nothing says so (seen in Chrome
// 159). Where a browser has only the <input>, `openInput` opens that one.
export async function pickFolder(
  openInput: () => void,
): Promise<FileSystemDirectoryHandle | null> {
  const pick = (window as { showDirectoryPicker?: Picker }).showDirectoryPicker;
  if (!pick) {
    openInput(); // at once: a dialog opens only right after a click
    return null;
  }
  try {
    return await pick.call(window);
  } catch (err) {
    // AbortError: closed without choosing a folder.
    if ((err as DOMException).name !== "AbortError") openInput();
    return null;
  }
}

export async function fromHandle(
  folder: FileSystemDirectoryHandle,
): Promise<Chosen> {
  const items: Item[] = [];
  const leftOut: string[] = [];
  const waiting = [{ below: "", handle: folder }];
  for (let next = waiting.pop(); next; next = waiting.pop()) {
    const { below, handle } = next;
    const files: Promise<Item>[] = [];
    for await (const entry of handle.values()) {
      const path = below + entry.name;
      if (staysHere(entry.name)) leftOut.push(path);
      else if (entry.kind === "directory") {
        waiting.push({
          below: `${path}/`,
          handle: entry as FileSystemDirectoryHandle,
        });
      } else {
        files.push(
          (entry as FileSystemFileHandle)
            .getFile()
            .then((file) => ({ path, file })),
        );
      }
    }
    items.push(...(await Promise.all(files)));
  }
  return { name: folder.name, items, leftOut: leftOut.sort(), mayLack: false };
}

// What an <input webkitdirectory> gives. Each file knows its path, which
// begins with the name of the chosen folder.
export function fromInput(files: File[]): Chosen {
  const items: Item[] = [];
  const leftOut = new Set<string>();
  for (const file of files) {
    const path = file.webkitRelativePath.split("/").slice(1);
    const stays = path.findIndex(staysHere);
    if (stays < 0) items.push({ path: path.join("/"), file });
    else leftOut.add(path.slice(0, stays + 1).join("/"));
  }
  return {
    name: files[0].webkitRelativePath.split("/")[0],
    items,
    leftOut: [...leftOut].sort(),
    mayLack: true,
  };
}
