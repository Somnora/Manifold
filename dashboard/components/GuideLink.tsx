import { type ReactNode } from "react";

// A link to a guide of docs/. An installed app has no docs folder, so the name
// of a file there would lead nowhere (Phase 480). A test looks whether the
// guide and its heading exist (backend/tests/test_guides.py).
export function GuideLink({
  guide,
  at = "",
  children,
}: {
  guide: string;
  /** the anchor of a heading in it */
  at?: string;
  children: ReactNode;
}) {
  return (
    <a
      href={`https://github.com/Somnora/Manifold/blob/main/docs/${guide}.md${at && `#${at}`}`}
      target="_blank"
      rel="noreferrer"
      className="text-teal-700 hover:underline"
    >
      {children}
    </a>
  );
}
