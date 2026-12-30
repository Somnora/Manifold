"use client";

import { api } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";

// Whether a cloud is set up here. Some panels work with one cloud alone; without
// a key for it they asked it all the same, and somebody with another cloud saw
// the missing key as an error on every page. null while nobody has answered: not
// guessed.
export function useSetUp(cloud: string): boolean | null {
  const { data } = usePolling(() => api.settingsStatus(), ONCE);
  if (!data) return null;
  if (data.mock) return true;
  return {
    lambda: data.lambda_configured,
    gcp: data.gcp_configured,
    shadeform: data.shadeform_configured,
  }[cloud] ?? null;
}
export const useLambda = () => useSetUp("lambda");
export const useGoogle = () => useSetUp("gcp");

// The cloud for launches that name none. null while nobody has answered.
export function useUsualCloud(): string | null {
  const { data } = usePolling(() => api.preferences(), ONCE);
  return data && data.preferences.providers.default_provider;
}
