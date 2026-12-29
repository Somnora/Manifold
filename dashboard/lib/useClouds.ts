"use client";

import { api } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";

// Whether there is a Lambda key. Some forms work with Lambda alone; without one
// they asked it all the same, and somebody with Google Cloud saw its missing key
// as an error on every page. null while nobody has answered: not guessed.
export function useLambda(): boolean | null {
  const { data } = usePolling(() => api.settingsStatus(), ONCE);
  return data && (data.mock || data.lambda_configured);
}

// The cloud for launches that name none. null while nobody has answered.
export function useUsualCloud(): string | null {
  const { data } = usePolling(() => api.preferences(), ONCE);
  return data && data.preferences.providers.default_provider;
}
