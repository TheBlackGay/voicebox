import type { SttModel } from '@/lib/api/types';
import { LANGUAGE_CODES } from '@/lib/constants/languages';

/** The Parakeet speech-to-text model id (NVIDIA Parakeet TDT 0.6B v3). */
export const PARAKEET_MODEL = 'parakeet-v3' as const;

/** Whisper sizes, smallest first. */
export const WHISPER_SIZES = ['base', 'small', 'medium', 'large', 'turbo'] as const;

/** Whether an STT model id is an external row (``external:stt:<id>``). */
export function isExternalSttModel(model: string): boolean {
  return model.startsWith('external:stt:');
}

/** The external_models row id behind ``external:stt:<id>``, or null. */
export function parseExternalSttId(model: string): number | null {
  const match = /^external:stt:(\d+)$/.exec(model);
  return match ? Number(match[1]) : null;
}
/**
 * The 25 European languages Parakeet transcribes. Mirrors
 * PARAKEET_LANGUAGES in backend/backends/__init__.py; the backend refuses any
 * other language for Parakeet, so the pickers disable those combinations.
 */
export const PARAKEET_LANGUAGES: ReadonlySet<string> = new Set([
  'bg',
  'cs',
  'da',
  'de',
  'el',
  'en',
  'es',
  'et',
  'fi',
  'fr',
  'hr',
  'hu',
  'it',
  'lt',
  'lv',
  'mt',
  'nl',
  'pl',
  'pt',
  'ro',
  'ru',
  'sk',
  'sl',
  'sv',
  'uk',
]);

/**
 * Languages a capture can be transcribed in: the voice-profile languages
 * plus Parakeet's. Whisper covers all of them. Mirrors the retranscribe
 * schema in backend/models.py.
 */
export const TRANSCRIPTION_LANGUAGE_CODES: readonly string[] = [
  ...new Set<string>([...LANGUAGE_CODES, ...PARAKEET_LANGUAGES]),
];

/** Whether `model` can transcribe `language` (null or 'auto' means auto-detect, which every model takes). */
export function sttSupportsLanguage(model: string, language: string | null | undefined): boolean {
  // External rows have no language table — the language rides through to the
  // API as-is (spec §4.1, stt_router skips the language check for them).
  if (isExternalSttModel(model)) return true;
  if (model !== PARAKEET_MODEL || !language || language === 'auto') return true;
  return PARAKEET_LANGUAGES.has(language.replace('_', '-').split('-')[0].toLowerCase());
}

/** Display name of an STT model id with its engine: "Whisper Turbo", "Parakeet v3".
 *  External rows (``external:stt:<id>``) show the caller-resolved row display
 *  name, falling back to ``externalLabel``'s default when the row is gone. */
export function sttModelFullLabel(model: SttModel | string, externalLabel?: string): string {
  if (isExternalSttModel(model)) return externalLabel?.trim() || 'External';
  return model === PARAKEET_MODEL ? sttModelLabel(model) : `Whisper ${sttModelLabel(model)}`;
}

/** Short display name of an STT model id: "Turbo", "Parakeet v3". */
export function sttModelLabel(model: SttModel | string, externalLabel?: string): string {
  if (isExternalSttModel(model)) return externalLabel?.trim() || 'External';
  if (model === PARAKEET_MODEL) return 'Parakeet v3';
  return model.charAt(0).toUpperCase() + model.slice(1);
}
