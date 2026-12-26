"use client";

import { useEffect, useState } from "react";
import { ModalPortal } from "@/components/ModalPortal";

// "Really?" before something that cannot be undone:
//
//   if (!(await ask({ title: "Remove job x?", text: "...", action: "Remove" }))) return;
//
// In place of window.confirm(), which the desktop app does not have: its
// window on a Mac answers "no" at once and shows nothing, so every button
// behind such a question did nothing there. The linter refuses it now.

type Question = {
  title: string;
  text: string;
  // What the button does, in a word or two: "Terminate", never "OK".
  action: string;
  // The other button. "Cancel" would be unclear where something is cancelled.
  no?: string;
};
type Asked = Question & { answer: (yes: boolean) => void };

let show: ((asked: Asked) => void) | null = null;

export function ask(question: Question): Promise<boolean> {
  return new Promise((answer) => {
    if (show) show({ ...question, answer });
    else answer(false);
  });
}

// Shows the questions. Once, in the layout.
export function AskHost() {
  const [asked, setAsked] = useState<Asked[]>([]);
  useEffect(() => {
    show = (question) => setAsked((all) => [...all, question]);
    return () => {
      show = null;
    };
  }, []);

  const question = asked[0];
  if (!question) return null;
  const answer = (yes: boolean) => {
    question.answer(yes);
    setAsked((all) => all.slice(1));
  };
  return (
    <ModalPortal onClose={() => answer(false)} labelledBy="ask-title">
      <div
        className="absolute inset-0 bg-black/60 backdrop-blur-sm"
        onClick={() => answer(false)}
      />
      <div className="relative z-10 max-h-[calc(100vh-2rem)] w-full max-w-md overflow-y-auto rounded-lg border border-zinc-200 bg-white p-5 shadow-xl">
        <h3 id="ask-title" className="break-words text-sm font-semibold text-zinc-900">
          {question.title}
        </h3>
        <p className="mt-2 text-sm text-zinc-600">{question.text}</p>
        <div className="mt-4 flex justify-end gap-2">
          {/* Has the focus, so that Enter destroys nothing. */}
          <button
            autoFocus
            onClick={() => answer(false)}
            className="rounded border border-zinc-300 px-3 py-1.5 text-sm text-zinc-700 hover:bg-zinc-50"
          >
            {question.no ?? "Cancel"}
          </button>
          <button
            onClick={() => answer(true)}
            className="rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-500"
          >
            {question.action}
          </button>
        </div>
      </div>
    </ModalPortal>
  );
}
