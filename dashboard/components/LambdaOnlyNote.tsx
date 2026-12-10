"use client";

import { useEffect, useState } from "react";
import { api, LAMBDA_PROVIDER } from "@/lib/api";

// Same names the launch form's toggle and Settings use.
const LABELS: Record<string, string> = {
  lambda: "Lambda AI",
  gcp: "Google Cloud",
};

// One line saying which cloud a Lambda-only form works with.
//
// The auto-manage, capacity-watch and GPU-workspace forms list Lambda's
// catalog and name Lambda on submit (see LAMBDA_PROVIDER in lib/api.ts).
// That is a choice of cloud, so it is printed where the choice takes
// effect: a form that quietly rented on Lambda for an account whose default
// is Google Cloud would be the silent redirect the default exists to stop.
//
// When the account default IS another cloud, the line says so, because that
// is the reader who would otherwise wonder why this list is not theirs. A
// preferences read that fails adds nothing: the form still names its own
// cloud, and it makes no claim about a default it could not read.
export function LambdaOnlyNote({ className = "" }: { className?: string }) {
  const [defaultProvider, setDefaultProvider] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .preferences()
      .then((r) => {
        if (!cancelled) {
          setDefaultProvider(r.preferences.providers.default_provider);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const other =
    defaultProvider && defaultProvider !== LAMBDA_PROVIDER
      ? (LABELS[defaultProvider] ?? defaultProvider)
      : null;

  return (
    <p className={`text-xs text-zinc-500 ${className}`}>
      {other ? (
        <>
          Works with {LABELS[LAMBDA_PROVIDER]} only. Your default cloud is{" "}
          {other}, which this form does not use.
        </>
      ) : (
        <>Works with {LABELS[LAMBDA_PROVIDER]}.</>
      )}
    </p>
  );
}
