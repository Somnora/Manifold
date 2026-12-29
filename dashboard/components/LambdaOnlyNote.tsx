"use client";

import Link from "next/link";

import { LAMBDA_PROVIDER } from "@/lib/api";
import { cloudName } from "@/lib/format";
import { useUsualCloud } from "@/lib/useClouds";

// One line saying which cloud a Lambda-only form works with.
//
// The capacity-watch and GPU-workspace forms list Lambda's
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
  const defaultProvider = useUsualCloud();

  const other =
    defaultProvider && defaultProvider !== LAMBDA_PROVIDER
      ? cloudName(defaultProvider)
      : null;

  return (
    <p className={`text-xs text-zinc-500 ${className}`}>
      {other ? (
        <>
          Works with {cloudName(LAMBDA_PROVIDER)} only. Your default cloud is{" "}
          {other}, which this form does not use.
        </>
      ) : (
        <>Works with {cloudName(LAMBDA_PROVIDER)}.</>
      )}
    </p>
  );
}

// In the place of such a form when its cloud is not set up.
export function NeedsCloud({
  what,
  cloud = LAMBDA_PROVIDER,
  className = "",
}: {
  what: string;
  cloud?: string;
  className?: string;
}) {
  return (
    <p className={`text-xs text-zinc-500 ${className}`}>
      {what} {cloudName(cloud)}, which is not set up here. That is done under{" "}
      <Link href="/settings" className="underline">
        Settings
      </Link>
      .
    </p>
  );
}
