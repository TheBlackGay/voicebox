import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '@/lib/api/client';
import type { ExternalModel, ExternalModelUpdate } from '@/lib/api/types';
import { READINESS_QUERY_KEY } from '@/lib/hooks/useReadiness';

export const EXTERNAL_MODELS_QUERY_KEY = ['externalModels'] as const;

/** Display name of an external row: its label, or the model string when unlabeled. */
export function externalModelDisplayName(row: ExternalModel): string {
  return row.label?.trim() || row.model;
}

/**
 * Hook for the external (OpenAI-compatible remote) model rows — TTS, STT and
 * LLM. Follows the useSettings.ts react-query pattern: a list query plus
 * CRUD/test mutations. Every write also invalidates ``['modelStatus']`` and
 * the readiness query, because /models/status mirrors the external rows and
 * the engine / STT selectors and the readiness checklist read from there.
 */
export function useExternalModels() {
  const queryClient = useQueryClient();

  const query = useQuery({
    queryKey: EXTERNAL_MODELS_QUERY_KEY,
    queryFn: () => apiClient.listExternalModels(),
  });

  const invalidateAll = () => {
    queryClient.invalidateQueries({ queryKey: EXTERNAL_MODELS_QUERY_KEY });
    queryClient.invalidateQueries({ queryKey: ['modelStatus'] });
    queryClient.invalidateQueries({ queryKey: READINESS_QUERY_KEY });
  };

  const create = useMutation({
    mutationFn: (data: ExternalModelUpdate) => apiClient.createExternalModel(data),
    onSuccess: invalidateAll,
  });

  const update = useMutation({
    mutationFn: ({ id, data }: { id: number; data: ExternalModelUpdate }) =>
      apiClient.updateExternalModel(id, data),
    onSuccess: invalidateAll,
  });

  const remove = useMutation({
    mutationFn: (id: number) => apiClient.deleteExternalModel(id),
    onSuccess: invalidateAll,
  });

  /** Probe an endpoint (POST /{id}/test). Result is per-call state; the
   *  caller decides where to show {ok, detail} — it does not change rows. */
  const test = useMutation({
    mutationFn: (id: number) => apiClient.testExternalModel(id),
  });

  return {
    models: query.data,
    isLoading: query.isLoading,
    create,
    update,
    remove,
    test,
  };
}
