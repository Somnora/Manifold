"use client";

import { api } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";

// Whether a cloud is set up here. Some panels work with one cloud alone; without
// a key for it they asked it all the same, and somebody with another cloud saw
// the missing key as an error on every page. null while nobody has answered: not
// guessed.
export function useSetUp(cloud: string): boolean | null {
  return useCloudsSetUp()?.[cloud] ?? null;
}

export function useCloudsSetUp(): Record<string, boolean | undefined> | null {
  const { data } = usePolling(() => api.settingsStatus(), ONCE);
  if (!data) return null;
  return {
    lambda: data.mock || data.lambda_configured,
    gcp: data.mock || data.gcp_configured,
    shadeform: data.mock || data.shadeform_configured,
  };
}
export const useLambda = () => useSetUp("lambda");
export const useGoogle = () => useSetUp("gcp");

// The cloud for launches that name none. null while nobody has answered.
export function useUsualCloud(): string | null {
  const { data } = usePolling(() => api.preferences(), ONCE);
  return data && data.preferences.providers.default_provider;
}
