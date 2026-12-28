# GPU の動作確認記録

sm_120a では、OS ごとに通常の依存解決で合成を確認した 8 組の記録を採用します。
各版のリンクから wheel の SHA-256、OS とその版、driver、TensorRT、tensoracle と合成の結果を確認できます。
保存した engine は別のプロセスで読み込みます。初回と再利用時の準備時間は秒単位です。

TensorRT を使う版の wheel は、独自の GPU カーネルを収めた cubin を同梱しません。
`pending` は、その OS と GPU 世代での合成をまだ確認していないことを表します。

## v0.15.0 — TensorRT

通常の依存解決で合成を確認した結果です。

| OS | Architecture | Compute capability | Runtime evidence | Record |
|---|---|---|---|---|
| Linux | `sm_86` | 8.6 | pending | — |
| Linux | `sm_89` | 8.9 | pending | — |
| Linux | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q4_K_M--linux.json), [qwen3-tts-0.6b-base-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q8_0--linux.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q8_0--linux.json), [qwen3-tts-1.7b-base-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q4_K_M--linux.json), [qwen3-tts-1.7b-base-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q8_0--linux.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q8_0--linux.json) |
| Windows | `sm_86` | 8.6 | pending | — |
| Windows | `sm_89` | 8.9 | pending | — |
| Windows | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q4_K_M--windows.json), [qwen3-tts-0.6b-base-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q8_0--windows.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q8_0--windows.json), [qwen3-tts-1.7b-base-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q4_K_M--windows.json), [qwen3-tts-1.7b-base-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q8_0--windows.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q8_0--windows.json) |

| OS | Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|---|
| Linux | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json) |
| Linux | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q8_0--linux.json) |
| Linux | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q4_K_M--linux.json) |
| Linux | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q8_0--linux.json) |
| Linux | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json) |
| Linux | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q8_0--linux.json) |
| Linux | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q4_K_M--linux.json) |
| Linux | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q8_0--linux.json) |
| Windows | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json) |
| Windows | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-customvoice-Q8_0--windows.json) |
| Windows | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q4_K_M--windows.json) |
| Windows | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-0.6b-base-Q8_0--windows.json) |
| Windows | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json) |
| Windows | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-customvoice-Q8_0--windows.json) |
| Windows | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q4_K_M--windows.json) |
| Windows | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows.json](qualified-records/v0.15.0/qwen3-tts-1.7b-base-Q8_0--windows.json) |

## 過去の版

## 切り替え前の Linux 版

以下の表は、以前の推論実装を使った Linux の記録です。
`docs/qualified-records/*.json` の schema-v3 に当時の build と測定の条件を残しています。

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
| `qwen3-tts-0.6b-customvoice-Q4_K_M` | qualified | 2026-12-28T09:54:03+09:00 | sm_120a | [qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json) | 0.349 | 0.044 | 1806450688 | 1863.098 |
| `qwen3-tts-0.6b-customvoice-Q8_0` | qualified | 2026-12-28T09:54:07+09:00 | sm_120a | [qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-0.6b-base-Q4_K_M` | qualified | 2026-12-28T09:54:19+09:00 | sm_120a | [qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json) | 0.656 | 0.125 | 1992261632 | 2231.098 |
| `qwen3-tts-0.6b-base-Q8_0` | qualified | 2026-12-28T09:54:25+09:00 | sm_120a | [qwen3-tts-0.6b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-0.6b-base-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-customvoice-Q4_K_M` | qualified | 2026-12-28T09:54:11+09:00 | sm_120a | [qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-customvoice-Q8_0` | qualified | 2026-12-28T09:54:15+09:00 | sm_120a | [qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-base-Q4_K_M` | qualified | 2026-12-28T09:54:31+09:00 | sm_120a | [qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json) | — | — | — | — |
| `qwen3-tts-1.7b-base-Q8_0` | qualified | 2026-12-28T09:54:38+09:00 | sm_120a | [qwen3-tts-1.7b-base-Q8_0--sm_120a.json](qualified-records/qwen3-tts-1.7b-base-Q8_0--sm_120a.json) | — | — | — | — |

`pending` は record 未採用、`qualified` は pass record 採用、`failed` は fail record 採用を示します。
fail record を `qualified` または `supported` と表示しません。
