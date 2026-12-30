import { type ReactNode } from "react";

// A page's name, and in one or two sentences what one does there.
export function PageTitle({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div>
      <h1 className="text-xl font-semibold tracking-tight text-zinc-900">{name}</h1>
      <p className="mt-0.5 max-w-3xl text-sm text-zinc-500">{children}</p>
    </div>
  );
}
