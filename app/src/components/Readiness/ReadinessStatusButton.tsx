import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from '@tanstack/react-router';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import type { CaptureSettingsUpdate, CapabilityId, CapabilityReadiness } from '@/lib/api/types';
import { PARAKEET_MODEL, WHISPER_SIZES, sttModelFullLabel } from '@/lib/constants/stt';
import { externalModelDisplayName, useExternalModels } from '@/lib/hooks/useExternalModels';
import { READINESS_QUERY_KEY, isCapabilityUsable, useReadiness } from '@/lib/hooks/useReadiness';
import { useServerHealth } from '@/lib/hooks/useServer';
import { useCaptureSettings } from '@/lib/hooks/useSettings';
import { cn } from '@/lib/utils/cn';

/** Where each capability's fix lives: the page that shows its banner. */
const FIX_PATH: Record<CapabilityId, string> = {
  speech: '/generate',
  dictation: '/captures',
  transcription: '/captures',
  writing_help: '/captures',
};

function dotClass(capability: CapabilityReadiness | undefined, serverDown: boolean): string {
  if (serverDown || capability?.state === 'error') return 'bg-destructive';
  if (!capability) return 'bg-muted-foreground/40';
  if (capability.state === 'ready') return 'bg-emerald-500';
  if (capability.state === 'downloading' || capability.state === 'loading') return 'bg-sky-500';
  return 'bg-amber-500';
}

const EXTERNAL_STT_PREFIX = 'external:stt:';

/**
 * Inline model picker for a capability whose configured model vanished (an
 * external row was deleted): pick any whisper size, Parakeet, or the
 * remaining external STT rows — writes straight into capture settings.
 */
function SttFixSelect() {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { settings, update } = useCaptureSettings();
  const { models } = useExternalModels();

  const externals = (models ?? []).filter((m) => m.capability === 'stt');
  const options: string[] = [
    ...WHISPER_SIZES,
    PARAKEET_MODEL,
    ...externals.map((m) => `${EXTERNAL_STT_PREFIX}${m.id}`),
  ];
  const value = settings?.stt_model ?? '';
  const labelFor = (id: string) => {
    if (id.startsWith(EXTERNAL_STT_PREFIX)) {
      const row = externals.find((m) => m.id === Number(id.slice(EXTERNAL_STT_PREFIX.length)));
      return sttModelFullLabel(id, row ? externalModelDisplayName(row) : undefined);
    }
    return sttModelFullLabel(id);
  };

  return (
    <Select
      value={value}
      onValueChange={(v) => {
        update({ stt_model: v as CaptureSettingsUpdate['stt_model'] });
        queryClient.invalidateQueries({ queryKey: READINESS_QUERY_KEY });
      }}
    >
      <SelectTrigger className="h-7 w-full text-xs" aria-label={t('readiness.changeModelAria')}>
        <SelectValue placeholder="…" />
      </SelectTrigger>
      <SelectContent>
        {options.map((id) => (
          <SelectItem key={id} value={id} className="text-xs">
            {labelFor(id)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

/** Rail button whose dot summarises readiness; its popover lists each capability. */
export function ReadinessStatusButton() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const { isError: serverDown } = useServerHealth();
  const readiness = useReadiness();
  const capabilities = readiness.capabilities;
  // Captures only shows the Writing help banner while auto-refine is on;
  // otherwise its fix lives on the Models page.
  const { settings: captureSettings } = useCaptureSettings();
  const fixPath = (id: CapabilityId) =>
    id === 'writing_help' && !(captureSettings?.auto_refine ?? true) ? '/models' : FIX_PATH[id];

  const worst = serverDown
    ? undefined
    : (capabilities.find((c) => c.state === 'error') ??
      capabilities.find((c) => !isCapabilityUsable(c) && c.state !== 'downloading') ??
      capabilities.find((c) => c.state === 'downloading' || c.state === 'loading') ??
      capabilities[0]);
  const summary = serverDown
    ? t('readiness.serverDown.title')
    : capabilities.every(isCapabilityUsable)
      ? t('readiness.status.allReady')
      : t('readiness.status.needsAttention');

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          className="flex h-8 w-8 items-center justify-center rounded-full hover:bg-muted/50"
          title={summary}
          aria-label={summary}
        >
          <span
            className={cn(
              'h-2.5 w-2.5 rounded-full',
              dotClass(serverDown ? undefined : worst, serverDown),
            )}
          />
        </button>
      </PopoverTrigger>
      <PopoverContent side="right" align="end" className="w-72 p-2">
        <div className="px-2 pb-1.5 pt-1 text-xs font-medium text-muted-foreground">
          {t('readiness.status.title')}
        </div>
        {serverDown ? (
          <p className="px-2 pb-2 text-sm">{t('readiness.serverDown.title')}</p>
        ) : (
          capabilities.map((capability) =>
            (() => {
              const pickable =
                (capability.id === 'dictation' || capability.id === 'transcription') &&
                capability.state === 'needs_setup' &&
                capability.fix === 'choose_another';
              const rowClass =
                'flex w-full items-start gap-2.5 rounded-md px-2 py-1.5 text-left hover:bg-muted/60';
              const inner = (
                <>
                  <span
                    className={cn('mt-1.5 h-2 w-2 shrink-0 rounded-full', dotClass(capability, false))}
                  />
                  <span className="min-w-0 flex-1 space-y-1">
                    <span className="block text-sm">{t(`readiness.capability.${capability.id}`)}</span>
                    <span className="block truncate text-xs text-muted-foreground">
                      {capability.display_name}
                      {' · '}
                      {capability.state === 'downloading' && capability.progress != null
                        ? `${t('readiness.state.downloading')} ${Math.round(capability.progress)}%`
                        : t(`readiness.state.${capability.state}`)}
                    </span>
                    {pickable ? <SttFixSelect /> : null}
                  </span>
                </>
              );
              return pickable ? (
                <div key={capability.id} className={rowClass}>
                  {inner}
                </div>
              ) : (
                <button
                  key={capability.id}
                  type="button"
                  onClick={() => {
                    setOpen(false);
                    navigate({ to: fixPath(capability.id) });
                  }}
                  className={rowClass}
                >
                  {inner}
                </button>
              );
            })(),
          )
        )}
      </PopoverContent>
    </Popover>
  );
}
