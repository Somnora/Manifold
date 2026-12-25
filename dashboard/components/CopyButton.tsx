"use client";

import { useState } from "react";

// navigator.clipboard is not there on a page served over plain HTTP from
// anything but this computer, and a browser can refuse it. Then the button says
// so: "Copied" over an old clipboard sends the wrong text somewhere.
export function CopyButton({ text, className }: { text: string; className?: string }) {
  const [said, setSaid] = useState("Copy");

  async function copy() {
    let done = "Copied";
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      done = "Not copied: select the text";
    }
    setSaid(done);
    setTimeout(() => setSaid("Copy"), done === "Copied" ? 2000 : 6000);
  }

  return (
    <button type="button" onClick={copy} className={className}>
      {said}
    </button>
  );
}
