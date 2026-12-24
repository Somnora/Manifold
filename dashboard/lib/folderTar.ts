import type { Item } from "./folderPick";

// A folder chosen in the browser, as one tar archive. The backend unpacks it
// on the instance (PUT .../files/upload?unpack=true).
//
// The archive is a Blob put together from headers and the chosen files. The
// browser reads the files from the disk only while it sends them, so the size
// does not matter, and any part can be sent once more.

const BLOCK = 512; // tar works in blocks of 512 bytes
export const ARCHIVE = ".manifold-upload.tar";

export function packFolder(items: Item[]): Blob {
  const parts: BlobPart[] = [];
  for (const { path, file } of items) {
    parts.push(...headers(path, file), file, zeros(padding(file.size)));
  }
  parts.push(zeros(2 * BLOCK)); // the end of a tar
  return new Blob(parts);
}

function headers(name: string, file: File): Uint8Array<ArrayBuffer>[] {
  const bytes = new TextEncoder().encode(name);
  const time = Math.floor(file.lastModified / 1000);
  if (bytes.length <= 100) return [header(bytes, file.size, time, "0")];
  // A longer name comes before its file, as the content of an entry of its own.
  return [
    header(new TextEncoder().encode("././@LongLink"), bytes.length + 1, 0, "L"),
    bytes,
    zeros(1 + padding(bytes.length + 1)),
    header(bytes.slice(0, 100), file.size, time, "0"),
  ];
}

function header(
  name: Uint8Array,
  size: number,
  time: number,
  type: string,
): Uint8Array<ArrayBuffer> {
  const block = zeros(BLOCK);
  const text = (at: number, value: string) =>
    block.set(new TextEncoder().encode(value), at);
  const octal = (at: number, digits: number, value: number) =>
    text(at, value.toString(8).padStart(digits, "0"));
  block.set(name, 0);
  octal(100, 7, 0o644); // a browser does not say whether it is a program
  octal(108, 7, 0); // nor whose it is, and nobody there has to know
  octal(116, 7, 0);
  if (size < 8 ** 11) {
    octal(124, 11, size);
  } else {
    // 8 GB and more: as a binary number, marked by the first bit.
    new DataView(block.buffer).setBigUint64(128, BigInt(size));
    block[124] = 0x80;
  }
  octal(136, 11, Math.max(0, time));
  text(156, type);
  text(257, "ustar  "); // GNU's form, which has the long names
  // The sum of all bytes, with spaces in the place of the sum itself.
  text(148, "        ");
  octal(148, 6, block.reduce((sum, byte) => sum + byte, 0));
  block[154] = 0;
  return block;
}

function zeros(length: number): Uint8Array<ArrayBuffer> {
  return new Uint8Array(length);
}

function padding(size: number): number {
  return (BLOCK - (size % BLOCK)) % BLOCK;
}
