import { zodResolver } from '@hookform/resolvers/zod';
import { useEffect } from 'react';
import { useForm } from 'react-hook-form';
import { useTranslation } from 'react-i18next';
import * as z from 'zod';
import { Button } from '@/components/ui/button';
import { Form, FormControl, FormField, FormItem, FormMessage } from '@/components/ui/form';
import { Input } from '@/components/ui/input';
import { useToast } from '@/components/ui/use-toast';
import { useHfSettings } from '@/lib/hooks/useSettings';
import { SettingRow, SettingSection } from './SettingRow';

type HfFormValues = { endpoint: string; token: string };

const hfSchema = z.object({
  endpoint: z.string(),
  token: z.string(),
});

/**
 * HuggingFace download accelerator — mirror endpoint URL + access token,
 * persisted server-side in the per-user config file (~/.voicebox/config.json)
 * and applied to huggingface_hub without a restart.
 */
export function HuggingFaceSection() {
  const { t } = useTranslation();
  const { settings, isLoading, isSaving, save } = useHfSettings();
  const { toast } = useToast();

  const form = useForm<HfFormValues>({
    resolver: zodResolver(hfSchema),
    defaultValues: { endpoint: '', token: '' },
  });

  useEffect(() => {
    if (settings) {
      form.reset({ endpoint: settings.endpoint, token: settings.token });
    }
  }, [settings, form]);

  const { isDirty } = form.formState;

  function onSubmit(data: HfFormValues) {
    save(
      { endpoint: data.endpoint.trim(), token: data.token.trim() },
      {
        onSuccess: (saved) => {
          form.reset({ endpoint: saved.endpoint, token: saved.token });
          toast({
            title: t('settings.general.huggingface.updatedTitle'),
            description: t('settings.general.huggingface.updatedDescription', {
              endpoint: saved.endpoint || 'https://huggingface.co',
            }),
          });
        },
        onError: () => {
          toast({
            title: t('settings.general.huggingface.failedTitle'),
            description: t('settings.general.huggingface.failedDescription'),
            variant: 'destructive',
          });
        },
      },
    );
  }

  return (
    <SettingSection
      title={t('settings.general.huggingface.title')}
      description={t('settings.general.huggingface.description')}
    >
      <Form {...form}>
        <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-0">
          <SettingRow
            title={t('settings.general.huggingface.endpoint.title')}
            description={t('settings.general.huggingface.endpoint.description')}
          >
            <FormField
              control={form.control}
              name="endpoint"
              render={({ field }) => (
                <FormItem>
                  <FormControl>
                    <Input
                      placeholder="https://hf-mirror.com"
                      autoComplete="off"
                      spellCheck={false}
                      disabled={isLoading || isSaving}
                      {...field}
                    />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
          </SettingRow>

          <SettingRow
            title={t('settings.general.huggingface.token.title')}
            description={t('settings.general.huggingface.token.description')}
          >
            <FormField
              control={form.control}
              name="token"
              render={({ field }) => (
                <FormItem>
                  <FormControl>
                    <Input
                      placeholder="hf_xxxxxxxxxxxxxxxx"
                      autoComplete="off"
                      spellCheck={false}
                      disabled={isLoading || isSaving}
                      {...field}
                    />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
          </SettingRow>

          {isDirty && (
            <div className="py-3 flex justify-end">
              <Button type="submit" size="sm" disabled={isSaving}>
                {t('common.save')}
              </Button>
            </div>
          )}
        </form>
      </Form>
    </SettingSection>
  );
}
