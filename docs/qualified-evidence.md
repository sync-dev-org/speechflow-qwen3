# Qualified GPU evidence

この文書は `docs/qualified-records/*.json` の schema-v3 record と一致する公開状態です。
native target の同梱と実機 runtime evidence を区別し、性能値に合否閾値を設けません。

VRAM の測り方は record の `gpu_memory.poll_interval_seconds` で区別します。
`0` の record は、NVML で model の用意前を基準に、用意後と各合成の計測終了後だけ使用量を取得します。
Peak VRAM delta は、その取得時点の最大使用量と基準の差です。合成中の一時的な最大使用量は観測しません。
`sample_count` は成功した取得の数、`expected_sample_count` は基準を含む取得予定の数です。
正の周期を持つ既存 record は、従来の周期取得による値を保持します。

## Architecture evidence

| Architecture | Compute capability | Representative GPU | Native target | Runtime evidence | Record |
|---|---:|---|---|---|---|
| `sm_86` | 8.6 | NVIDIA RTX A6000 | included | pending | — |
| `sm_89` | 8.9 | NVIDIA RTX 6000 Ada | included | pending | — |
| `sm_120a` | 12.0 | NVIDIA RTX PRO 4000 Blackwell | included | qualified | [qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json), [qwen3-tts-0.6b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q8_0--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json), [qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json), [qwen3-tts-1.7b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q8_0--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json) |

## Model-pair results

| Model identifier | Gate | Executed at | Architecture | Record | Warm get (s) | Streaming TTFA (s) | Peak RSS (bytes) | Peak VRAM delta (MiB) |
|---|---|---|---|---|---:|---:|---:|---:|
| `qwen3-tts-0.6b-customvoice-Q4_K_M` | qualified | 2026-12-10T02:01:04+09:00 | sm_120a | [qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json) | 0.380 | 0.040 | 1754873856 | 3695.098 |
| `qwen3-tts-0.6b-customvoice-Q8_0` | qualified | 2026-12-10T02:01:08+09:00 | sm_120a | [qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-0.6b-base-Q4_K_M` | qualified | 2026-12-10T02:01:22+09:00 | sm_120a | [qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json) | 0.490 | 0.054 | 1922093056 | 3269.098 |
| `qwen3-tts-0.6b-base-Q8_0` | qualified | 2026-12-10T02:01:27+09:00 | sm_120a | [qwen3-tts-0.6b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-customvoice-Q4_K_M` | qualified | 2026-12-10T02:01:12+09:00 | sm_120a | [qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-customvoice-Q8_0` | qualified | 2026-12-10T02:01:17+09:00 | sm_120a | [qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-base-Q4_K_M` | qualified | 2026-12-10T02:01:33+09:00 | sm_120a | [qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-base-Q8_0` | qualified | 2026-12-10T02:01:39+09:00 | sm_120a | [qwen3-tts-1.7b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q8_0--sm_120a.json) | — | — | — | — |

`pending` は record 未採用、`qualified` は pass record 採用、`failed` は fail record 採用を示します。
fail record を `qualified` または `supported` と表示しません。
