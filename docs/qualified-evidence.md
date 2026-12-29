# 装置ごとの動作確認記録

表の `qualified` は、その版の wheel で合成を確認し、記録を採用した組を示します。
`pending` の組には、その版で採用した記録がありません。
装置の列がない版の model 表は、NVIDIA GPU での結果です。
OS、装置、model の行から JSON を開き、`artifact` の wheel 名と SHA-256、`environment` の
OS 名と版、tensoracle の版、`evidence` の合成結果を確認できます。

- NVIDIA GPU では、OS と世代ごとに通常の依存解決で 8 組が揃った記録を掲載します。
  `environment` は GPU 名、driver と TensorRT の版を持ちます。GPU の世代の表は実行した世代を示します。
  TensorRT を使う版の wheel は独自の GPU カーネルを収めた cubin を同梱しません。
- CPU の記録は `profile=cpu-pair` です。`environment.device` は `cpu`、`hardware` は CPU の名前、
  `cpu_threads` は推論用 thread の上限、`openvino` は実際に読み込んだ版です。
- Intel 内蔵 GPU と NPU の記録は `profile=openvino-pair` です。`environment.device` は
  `intel-gpu` または `intel-npu`、`hardware` は OpenVINO が返す装置の正式名です。
  Windows の版と、実際に読み込んだ OpenVINO と tensoracle の版を記録します。
  内蔵 GPU は 8 組、NPU は CustomVoice の 4 組を対象とします。

`warm_get.wall_rtf` は合成時間を音声の長さで割った値で、`streaming` に最初の音までの時間があります。
`measurements` のメモリ使用量はプロセスの `peak_rss_bytes` です。

OpenVINO を使う装置では `evidence.measurements.streaming.buffer_s` が、最初の音を受け取ってから
途切れずに再生するために必要だった待ち時間を秒で示します。各 chunk の到着までの経過時間から、
その直前までに届いた音声の長さを引きます。その最大値から最初の chunk の到着までの時間
(`ttfa_seconds`) を引いた値が `buffer_s` です。たとえば最初の 1 秒分の音が届き、
その 1.5 秒後に次の音が届いた時は、再生開始を少なくとも 0.5 秒待つ必要があります。
測定値の大小で合否は決まりません。

`evidence.checks` は準備、音声の取得と配信、取消、診断、終了の結果を示します。
`evidence.measurements` には時間と音の測定値があります。`evidence.engine_cache` の
`engines` は再利用した TensorRT の engine または OpenVINO の保存済み model の件数、
`weights` は変換した重みの件数です。別のプロセスで初回の合成を行い、保存物を読み直します。
初回と再利用時の準備時間は秒単位です。

## v0.18.0 — TensorRT / OpenVINO

通常の依存解決で合成を確認した結果です。

| OS | Architecture | Compute capability | Runtime evidence | Record |
|---|---|---|---|---|
| Linux | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | `sm_89` | 8.9 | pending | — |
| Linux | `sm_120a` | 12.0 | pending | — |
| Windows | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | `sm_89` | 8.9 | pending | — |
| Windows | `sm_120a` | 12.0 | pending | — |

| OS | Device | Architecture | Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|---|---|---|
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--linux.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--cpu--linux.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--cpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json](qualified-records/v0.18.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json](qualified-records/v0.18.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json) |

## 過去の版

## v0.17.0 — TensorRT / OpenVINO

通常の依存解決で合成を確認した結果です。

| OS | Architecture | Compute capability | Runtime evidence | Record |
|---|---|---|---|---|
| Linux | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | `sm_89` | 8.9 | pending | — |
| Linux | `sm_120a` | 12.0 | pending | — |
| Windows | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | `sm_89` | 8.9 | pending | — |
| Windows | `sm_120a` | 12.0 | pending | — |

| OS | Device | Architecture | Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|---|---|---|
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--linux.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--cpu--linux.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--cpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json](qualified-records/v0.17.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json](qualified-records/v0.17.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json) |

## v0.16.0 — TensorRT / OpenVINO

通常の依存解決で合成を確認した結果です。

| OS | Architecture | Compute capability | Runtime evidence | Record |
|---|---|---|---|---|
| Linux | `sm_86` | 8.6 | pending | — |
| Linux | `sm_89` | 8.9 | pending | — |
| Linux | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--linux.json), [qwen3-tts-0.6b-base-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--linux.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--linux.json), [qwen3-tts-1.7b-base-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--linux.json), [qwen3-tts-1.7b-base-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--linux.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--linux.json) |
| Windows | `sm_86` | 8.6 | pending | — |
| Windows | `sm_89` | 8.9 | pending | — |
| Windows | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--windows.json), [qwen3-tts-0.6b-base-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--windows.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--windows.json), [qwen3-tts-1.7b-base-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--windows.json), [qwen3-tts-1.7b-base-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--windows.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--windows.json) |

| OS | Device | Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|---|---|
| Linux | cuda | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux.json) |
| Linux | cuda | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--linux.json) |
| Linux | cuda | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--linux.json) |
| Linux | cuda | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--linux.json) |
| Linux | cuda | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux.json) |
| Linux | cuda | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--linux.json) |
| Linux | cuda | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--linux.json) |
| Linux | cuda | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--linux.json) |
| Linux | cpu | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--linux.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--cpu--linux.json) |
| Windows | cuda | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows.json) |
| Windows | cuda | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--windows.json) |
| Windows | cuda | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--windows.json) |
| Windows | cuda | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--windows.json) |
| Windows | cuda | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows.json) |
| Windows | cuda | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--windows.json) |
| Windows | cuda | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--windows.json) |
| Windows | cuda | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--windows.json) |
| Windows | cpu | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-0.6b-base-Q8_0--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--windows.json](qualified-records/v0.16.0/qwen3-tts-1.7b-base-Q8_0--cpu--windows.json) |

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
