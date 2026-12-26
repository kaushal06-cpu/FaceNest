import { useState } from 'react';
import { Check, Copy, Terminal } from 'lucide-react';
import { BLUEPRINT_STEPS } from '../data/flutterBlueprint';

export function BlueprintView() {
  const [activeStepId, setActiveStepId] = useState(BLUEPRINT_STEPS[0].id);
  const step = BLUEPRINT_STEPS.find((s) => s.id === activeStepId) ?? BLUEPRINT_STEPS[0];
  const [activeFileId, setActiveFileId] = useState(step.files[0].id);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const selectedFile = step.files.find((f) => f.id === activeFileId) ?? step.files[0];

  const handleStepChange = (id: typeof activeStepId) => {
    setActiveStepId(id);
    const nextStep = BLUEPRINT_STEPS.find((s) => s.id === id) ?? BLUEPRINT_STEPS[0];
    setActiveFileId(nextStep.files[0].id);
  };

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1800);
    } catch {
      // Clipboard API fallback ignored silently in restricted frames
    }
  };

  return (
    <div className="space-y-6 animate-fn-enter">
      <div className="space-y-1.5">
        <h1 className="font-display text-2xl font-bold tracking-tight text-white">
          Flutter & PC Engine Blueprint
        </h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Follow the exact build sequence: start with the standalone PC folder sorting engine and pytest suite, wire it into the Flutter cross-platform UI, then enable offline Android and iOS album sorting.
        </p>
      </div>

      {/* Step selector */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {BLUEPRINT_STEPS.map((item) => {
          const active = item.id === step.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleStepChange(item.id)}
              className={`text-left rounded-2xl p-4 border transition-colors cursor-pointer ${
                active
                  ? 'glass-panel-strong border-violet-400/50 text-white'
                  : 'glass-panel border-white/10 text-slate-300 hover:border-white/25'
              }`}
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className={active ? 'text-cyan-300 font-medium' : ''}>{item.number}</span>
                <span>{item.platforms}</span>
              </div>
              <p className="font-display text-base font-semibold mt-1 text-white">{item.title}</p>
            </button>
          );
        })}
      </div>

      {/* Active step instructions */}
      <section className="glass-panel rounded-2xl p-6 space-y-5">
        <div>
          <h2 className="font-display text-lg font-semibold text-white">
            {step.number}: {step.title}
          </h2>
          <p className="text-sm text-slate-300 mt-1">{step.subtitle}</p>
        </div>

        <div className="space-y-2.5">
          <h3 className="text-xs font-medium text-slate-400">How to run</h3>
          <div className="space-y-2">
            {step.commands.map((cmd, idx) => {
              const key = `${step.id}-cmd-${idx}`;
              const isCopied = copiedKey === key;
              return (
                <div
                  key={key}
                  className="rounded-xl bg-slate-950/75 border border-white/10 px-4 py-3 flex items-center justify-between gap-4"
                >
                  <div className="min-w-0 space-y-0.5">
                    <p className="text-xs text-slate-400 flex items-center gap-1.5">
                      <Terminal className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
                      <span>{cmd.label}</span>
                    </p>
                    <code className="block font-mono text-xs text-slate-100 overflow-x-auto whitespace-nowrap">
                      {cmd.cmd}
                    </code>
                  </div>
                  <button
                    type="button"
                    onClick={() => copyText(key, cmd.cmd)}
                    aria-label={`Copy command: ${cmd.label}`}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs text-slate-300 hover:text-white bg-slate-800/80 border border-white/10 shrink-0 cursor-pointer"
                  >
                    {isCopied ? <Check className="w-3.5 h-3.5 text-cyan-300" /> : <Copy className="w-3.5 h-3.5" />}
                    {isCopied ? 'Copied' : 'Copy'}
                  </button>
                </div>
              );
            })}
          </div>
        </div>

        {/* File viewer */}
        <div className="pt-2 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Blueprint source files">
              {step.files.map((file) => (
                <button
                  key={file.id}
                  type="button"
                  role="tab"
                  aria-selected={selectedFile.id === file.id}
                  onClick={() => setActiveFileId(file.id)}
                  className={`px-3 py-1.5 rounded-lg font-mono text-xs transition-colors cursor-pointer whitespace-nowrap ${
                    selectedFile.id === file.id
                      ? 'bg-violet-500/20 text-white border border-violet-400/40'
                      : 'bg-slate-900/60 text-slate-400 hover:text-slate-200 border border-white/10'
                  }`}
                >
                  {file.path}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => copyText(selectedFile.id, selectedFile.code)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-slate-800/80 hover:bg-slate-700 border border-white/10 cursor-pointer whitespace-nowrap"
            >
              {copiedKey === selectedFile.id ? (
                <Check className="w-3.5 h-3.5 text-cyan-300" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedKey === selectedFile.id ? 'Copied File' : 'Copy Source'}
            </button>
          </div>
          <p className="text-xs text-slate-400">{selectedFile.summary}</p>
          <pre className="rounded-xl bg-[#050811] border border-white/10 p-4 overflow-x-auto text-xs leading-relaxed font-mono text-slate-200 max-h-[460px]">
            <code>{selectedFile.code}</code>
          </pre>
        </div>
      </section>
    </div>
  );
}
