import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { apiClient } from '@/lib/api/client';
import type { ExternalModel, ExternalModelUpdate } from '@/lib/api/types';
import { READINESS_QUERY_KEY } from '@/lib/hooks/useReadiness';
import { useCaptureSettings } from '@/lib/hooks/useSettings';
import { useUIStore } from '@/stores/uiStore';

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

  const setSelectedSpeechModel = useUIStore((st) => st.setSelectedSpeechModel);
  const captureSettings = useCaptureSettings();

  /** Global-default propagation: a row that just became its capability's
   *  default is what that capability uses until a per-context switch
   *  (generate box engine, captures STT select) overrides it. */
  const propagateDefault = (row: ExternalModel) => {
    if (!row.is_default) return;
    if (row.capability === 'tts') setSelectedSpeechModel(`external:tts:${row.id}`);
    else if (row.capability === 'stt')
      captureSettings.update({ stt_model: `external:stt:${row.id}` });
  };

  const create = useMutation({
    mutationFn: (data: ExternalModelUpdate) => apiClient.createExternalModel(data),
    onSuccess: (row) => {
      invalidateAll();
      propagateDefault(row);
    },
  });

  const update = useMutation({
    mutationFn: ({ id, data }: { id: number; data: ExternalModelUpdate }) =>
      apiClient.updateExternalModel(id, data),
    onSuccess: (row) => {
      invalidateAll();
      propagateDefault(row);
    },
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

/** Factory values standing for "no per-context switch yet". */
const FACTORY_SPEECH_MODEL = 'qwen-tts-1.7B';
const FACTORY_STT_MODEL = 'turbo';

/**
 * Load-time half of the global-default rule: the Models page's default row
 * per capability is what that capability uses until the user switches a
 * model somewhere (generate box engine, captures STT select). Applies the
 * default only while the context still holds its factory value.
 */
export function useGlobalDefaultModels() {
  const { models } = useExternalModels();
  const selectedSpeechModel = useUIStore((st) => st.selectedSpeechModel);
  const setSelectedSpeechModel = useUIStore((st) => st.setSelectedSpeechModel);
  const { settings: captureSettings, update: updateCapture } = useCaptureSettings();

  useEffect(() => {
    if (!models) return;
    const tts = models.find((m) => m.capability === 'tts' && m.is_default);
    if (tts && selectedSpeechModel === FACTORY_SPEECH_MODEL) {
      setSelectedSpeechModel(`external:tts:${tts.id}`);
    }
    const stt = models.find((m) => m.capability === 'stt' && m.is_default);
    if (stt && captureSettings && captureSettings.stt_model === FACTORY_STT_MODEL) {
      updateCapture({ stt_model: `external:stt:${stt.id}` });
    }
  }, [
    models,
    selectedSpeechModel,
    captureSettings?.stt_model,
    updateCapture,
    setSelectedSpeechModel,
  ]);
}
