import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

const COMMAND_GROUPS = [
  {
    title: 'Fixed facenest_sort.py (photo folder + video)',
    note: 'Fixes both bugs from the previous script: (1) raises default cosine match to 0.55 with conservative complete/anchor merging so different people stay in separate folders instead of snowballing into Person 1, and excludes prior *_FaceNest_* output folders; (2) adds GPU auto-selection (CUDA, DirectML, CoreML), --fast mode (buffalo_s + 320px), removes the slow 4x border re-scan, and writes video frames asynchronously so every frame extracts smoothly without interruption.',
    commands: [
      {
        label: 'Run unit tests verifying separate people, group copies, and output exclusion',
        cmd: 'PYTHONPATH=facenest_pc_engine python3 -m unittest discover -s facenest_pc_engine/tests -v',
      },
      {
        label: 'Install dependencies (+ optional DirectML on Windows or GPU on NVIDIA)',
        cmd: 'pip install insightface onnxruntime opencv-python pillow numpy pillow-heif',
      },
      {
        label: 'Sort a photo folder fast (singletons kept, separate people)',
        cmd: 'python facenest_pc_engine/facenest_sort.py "path/to/folder" --fast --match 0.55',
      },
      {
        label: 'Extract EVERY frame from a video cleanly (no face sorting)',
        cmd: 'python facenest_pc_engine/facenest_sort.py "path/to/video.mp4" --video-mode extract-only',
      },
      {
        label: 'Extract ALL frames AND classify them into Person folders',
        cmd: 'python facenest_pc_engine/facenest_sort.py "path/to/video.mp4" --video-mode both --match 0.55',
      },
      {
        label: 'Faster video classification (check faces every 3rd frame while saving all frames)',
        cmd: 'python facenest_pc_engine/facenest_sort.py "path/to/video.mp4" --video-mode both --classify-every 3 --fast',
      },
    ],
  },
  {
    title: '200+ Real Photo Benchmark',
    note: 'Compares engine output against ground_truth.json and honestly prints precision, recall, F1, false merges (wrong matches), and false splits.',
    commands: [
      {
        label: 'Run benchmark report',
        cmd: 'python3 facenest_pc_engine/benchmark_200.py --results-json facenest_results.json --ground-truth ground_truth.json',
      },
    ],
  },
  {
    title: 'Flutter App (Android, iOS, Windows, macOS)',
    note: 'Lives in flutter_app/. Uses det_10g.onnx + w600k_r50.onnx on desktop and lighter det_500m.onnx + w600k_mbf.onnx on phones.',
    commands: [
      { label: 'Install Flutter packages', cmd: 'cd flutter_app && flutter pub get' },
      { label: 'Run on desktop', cmd: 'flutter run -d windows   # or: macos' },
      { label: 'Run on mobile', cmd: 'flutter run -d android   # or: ios' },
    ],
  },
];

export function CodeGuideView() {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const copy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1600);
    } catch {
      // ignore clipboard restriction
    }
  };

  return (
    <div className="space-y-8 max-w-4xl">
      <div className="space-y-1.5">
        <h1 className="text-2xl font-semibold text-[#F2EFE9]">PC engine and Flutter app</h1>
        <p className="text-sm text-[#9A968F] leading-relaxed">
          All fixed Python code is saved in <span className="text-[#F2EFE9]">facenest_pc_engine/facenest_sort.py</span> and the Flutter scaffold is in <span className="text-[#F2EFE9]">flutter_app/</span>.
        </p>
      </div>

      <div className="space-y-6">
        {COMMAND_GROUPS.map((group) => (
          <section key={group.title} className="fn-surface rounded-lg p-6 space-y-4">
            <div className="space-y-1">
              <h2 className="text-base font-medium text-[#F2EFE9]">{group.title}</h2>
              <p className="text-xs leading-relaxed text-[#9A968F]">{group.note}</p>
            </div>
            <div className="space-y-2.5">
              {group.commands.map((item, idx) => {
                const key = `${group.title}-${idx}`;
                return (
                  <div
                    key={key}
                    className="rounded-md bg-[#0A0A0B] border border-[#26262A] px-4 py-3 flex items-center justify-between gap-4"
                  >
                    <div className="min-w-0 space-y-1">
                      <p className="text-[11px] text-[#9A968F]">{item.label}</p>
                      <code className="block font-sans text-xs text-[#F2EFE9] whitespace-pre-wrap break-all leading-relaxed">
                        {item.cmd}
                      </code>
                    </div>
                    <button
                      type="button"
                      onClick={() => copy(key, item.cmd)}
                      aria-label={`Copy command: ${item.label}`}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs text-[#9A968F] hover:text-[#F2EFE9] border border-[#26262A] cursor-pointer shrink-0"
                    >
                      {copiedKey === key ? (
                        <Check className="w-3.5 h-3.5 text-[#D99B26]" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
                      {copiedKey === key ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
