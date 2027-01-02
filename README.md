# speechflow-qwen3

speechflow-qwen3 は Python から Qwen3-TTS で音声を合成する SpeechFlow のエンジンです。
NVIDIA GPU、CPU、Intel の内蔵 GPU では、登録済みの声を使う CustomVoice と、参照音声から声を作る Clone を選べます。
Intel NPU は CustomVoice に対応します。
音声の合成には tensoracle を使い、NVIDIA GPU では TensorRT、CPU と Intel の内蔵 GPU、NPU では OpenVINO で推論します。

## 対応環境

- Linux x86_64 (glibc 2.28 以上) または Windows x86_64
- Python 3.12 または 3.13

合成に使う装置を選びます。指定を省くと NVIDIA GPU を使います。

- OpenVINO が対応する x86_64 の CPU では、0.6B と 1.7B の CustomVoice と Base（Clone）で Q8_0 と Q4_K_M を使えます。
  一度に合成できるのは 1 件です。
- Windows の Intel 内蔵 GPU と NPU を使うには、OpenVINO が装置を認識する Intel ドライバーが必要です。
  内蔵 GPU では CPU と同じ 8 組、NPU では 0.6B と 1.7B の CustomVoice の Q8_0 と Q4_K_M を使えます。
- NVIDIA GPU を使う場合は、CUDA 13.2 以上に対応する NVIDIA ドライバーと TensorRT 11.2 以上 12 未満が必要です。
  推論用の engine を作るための builder resource も用意してください。

## インストール

### CPU で合成する場合

次のコマンドで本体と OpenVINO を入れます。CPU だけで合成する場合は NVIDIA ドライバー、CUDA、TensorRT は不要です。

```bash
python -m pip install "speechflow-qwen3[openvino]"
```

次の例では、0.6B CustomVoice の Q8_0 の重みを `/models` に置き、エンジンを作る時に `device="cpu"` を渡します。
`cpu_threads` には推論に使うスレッド数の上限を正の整数で指定します。省略すると OpenVINO が決めます。
同時に合成する件数は `max_batch=1` のままにします。

```python
from speechflow.qwen3 import Qwen3CustomVoiceTTSEngine, qwen3_model

source = qwen3_model("qwen3-tts-0.6b-customvoice-Q8_0").source("/models")
engine = Qwen3CustomVoiceTTSEngine(source, device="cpu", cpu_threads=4)
```

Clone には Base の重みを使います。次の例では 0.6B Base の Q8_0 を選び、24 kHz、モノラル、float32 の参照音声を
`AudioData` で渡し、その声で日本語の一文を合成します。

```python
from speechflow import AudioData
from speechflow.qwen3 import Qwen3CloneTTSEngine, qwen3_model


async def clone_on_cpu(reference_audio: AudioData) -> AudioData:
    source = qwen3_model("qwen3-tts-0.6b-base-Q8_0").source("/models")
    async with Qwen3CloneTTSEngine(source, device="cpu", cpu_threads=4) as engine:
        return await engine.get("こんにちは。", reference_audio=reference_audio, language="ja")
```

Windows では `/models` を `C:/models` のような絶対パスに置き換えてください。
Q4_K_M を使う時は、モデルの識別子の末尾も `Q4_K_M` に替えます。

Linux で Q4_K_M の CustomVoice と Base の両方を使った時、変換した重みと OpenVINO のモデルを
保存するのに、0.6B では合計約 10 GB、1.7B では合計約 22 GB が必要でした。
元の GGUF の容量は別に必要です。保存先は[初回の準備とキャッシュ](#初回の準備とキャッシュ)の表を参照してください。

次の表は、Windows、AMD Ryzen Threadripper PRO 3995WX、`cpu_threads=8` で測った目安です。
Q4_K_M と Q8_0 のうち、大きい方の値を載せています。

| モデル | 初回の準備 | 保存後の準備 | メモリ | 最初の音まで | 合成時間 / 音声の長さ |
|---|---:|---:|---:|---:|---:|
| 1.7B CustomVoice | 66 秒 | 32 秒 | 9.7 GiB | 0.4 秒 | 1.9 |
| 1.7B Base | 70 秒 | 33 秒 | 9.7 GiB | 0.4 秒 | 1.9 |
| 0.6B CustomVoice | 38 秒 | 14 秒 | 3.5 GiB | 0.3 秒 | 1.2 |
| 0.6B Base | 40 秒 | 15 秒 | 4.1 GiB | 0.3 秒 | 1.3 |

- 合成時間を音声の長さで割った値が 1 を超えると、音声を再生する時間より合成に長くかかります。
  途切れずに再生するには、必要な分を合成してから再生を始めてください。
- 速さは CPU の世代と core の数、同時に動く処理で大きく変わります。0.6B の CustomVoice は、
  AMD Ryzen Threadripper PRO 7955WX の 8 core では 0.8〜0.9 でした。
- 時間は 5 秒以下の英語の文を `stream()` で合成した値です。メモリは、このプロセスが使った最大の量です。

### Intel 内蔵 GPU または NPU で合成する場合

Windows で、CPU の場合と同じ `python -m pip install "speechflow-qwen3[openvino]"` で OpenVINO を入れます。
エンジンを作る時に内蔵 GPU は `device="intel-gpu"`、NPU は `device="intel-npu"` を渡します。
NPU を選ぶと、NPU が音の符号を生成し、CPU が 4 スレッドで波形を復元します。
一括合成でも逐次合成でも、CPU が波形を復元している間に NPU は次の符号を生成します。
どちらも同時に合成する件数は `max_batch=1` です。

```python
from speechflow.qwen3 import Qwen3CustomVoiceTTSEngine, qwen3_model

source = qwen3_model("qwen3-tts-0.6b-customvoice-Q8_0").source("C:/models")
engine = Qwen3CustomVoiceTTSEngine(source, device="intel-npu")
```

Windows の Intel Core Ultra 5 235 で、内蔵 GPU の 8 組と NPU の CustomVoice 4 組の合成を確認しました。
同じ機械で測った準備時間、合成時間を音声の長さで割った値、プロセスの最大メモリ使用量の目安を示します。

| 装置と合成条件 | 準備 | 合成時間 / 音声の長さ | メモリ |
|---|---:|---:|---:|
| Intel 内蔵 GPU、0.6B CustomVoice Q8_0 の短文 | 初回 38.0 秒、保存後 17.5 秒 | 1.44 | 4.6 GiB |
| Intel NPU、0.6B CustomVoice Q8_0 の短文 | 初回 82 秒、保存後 9.4 秒 | 0.87 | 4.3 GiB |
| Intel NPU、1.7B CustomVoice Q8_0 の短文 | 初回 112 秒、保存後 20.6 秒 | 1.15 | 12.7 GiB |
| Intel 内蔵 GPU、対応する 8 組 | 初回 40〜142 秒 | 1.34〜1.97 | 0.6B は 6.2 GiB、1.7B は 7.3 GiB |
| Intel NPU、CustomVoice の 4 組 | 初回 82〜115 秒、保存後 9〜21 秒 | 0.87〜1.15 | 0.6B は 4.3 GiB、1.7B は 12.7 GiB |

この機械では、内蔵 GPU と、NPU の 1.7B は、合成に音声の長さより時間がかかり、前もって作る音声に向きます。
NPU の 0.6B は、音声の長さより短い時間で合成を終えました。
NPU の CustomVoice Q8_0 で最初の音が届くまでの時間は、`instruct` なしで、0.6B が 0.20 秒、1.7B が 0.24 秒でした。
40 文ほどの長い指示を初めて渡した時は、長い入力に使うモデルを作るため、一度だけ 1 分ほど待ちます。

### NVIDIA GPU で合成する場合

TensorRT を Python の仮想環境に入れる場合は、次のコマンドで本体と一緒にインストールします。

```bash
python -m pip install speechflow-qwen3 "tensoracle[tensorrt]>=3.11.0"
```

OS に TensorRT を入れる場合は、Linux で `libnvinfer.so.11`、Windows で `nvinfer_11.dll` を
読み込めるようにしてから、次のコマンドを実行します。Windows では、パッケージの import 前に DLL のあるディレクトリを
`os.add_dll_directory()` で登録し、合成が終わるまで戻り値を保持します。

```bash
python -m pip install speechflow-qwen3
```

どちらの手順でも pip が `speechflow>=0.22.0` と `tensoracle>=3.11.0` を入れます。
tensoracle はホストの TensorRT を先に探し、読み込めない場合に pip で入れたものを使います。

次のコマンドで、実際に読み込んだ TensorRT の場所と版を確認できます。

```bash
python -c "import tensoracle.tensorrt as trt; rt = trt.tensorrt_runtime(); print(rt.path, rt.version)"
```

## NVIDIA GPU の動作確認

[動作確認記録](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-evidence.md) には、
OS と版ごとに GPU、ドライバー、TensorRT、使用した wheel と合成結果を掲載します。
`qualified` はその OS と GPU で下表のモデル 8 組すべてが合格したことを表します。
`pending` は記録待ち、`failed` は検査で失敗したことを表します。

この wheel は独自の GPU カーネルを収めた cubin を同梱しません。
TensorRT が利用者の環境で推論用の engine を作るため、利用できる GPU の世代は、その環境の TensorRT とドライバーが対応する範囲で決まります。

| OS | Architecture | Compute capability | Runtime evidence | Record |
|---|---|---|---|---|
| Linux | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | `sm_89` | 8.9 | pending | — |
| Linux | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_120a.json), [qwen3-tts-0.6b-base-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_120a.json), [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_120a.json), [qwen3-tts-1.7b-base-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_120a.json) |
| Windows | `sm_86` | 8.6 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | `sm_89` | 8.9 | pending | — |
| Windows | `sm_120a` | 12.0 | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_120a.json), [qwen3-tts-0.6b-base-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_120a.json), [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_120a.json), [qwen3-tts-1.7b-base-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_120a.json) |

## 初回の準備とキャッシュ

[モデル一覧](#モデルと重みの一覧) で使うモデルを選び、同じ行の GGUF を二つ用意してください。
モデルの重みは wheel に含まれません。

`await engine.prepare()` は GGUF を照合し、重みを変換します。
NVIDIA GPU では TensorRT の engine を、CPU と Intel の内蔵 GPU、NPU では OpenVINO のモデルを作ります。
初回は時間がかかるため、合成を受け付ける前に呼び出してください。次の起動からは、
保存した重みと engine またはモデルを再利用できます。保存先には書き込み権限と空き容量が必要です。

| 保存するもの | Linux | Windows |
|---|---|---|
| 変換した重み | `~/.cache/speechflow/qwen3/weights` | `%LOCALAPPDATA%\speechflow\qwen3\weights` |
| TensorRT の engine と OpenVINO のモデル | `~/.cache/tensoracle/v3` | `%USERPROFILE%\.cache\tensoracle\v3` |

`XDG_CACHE_HOME` に絶対パスを設定すると、Linux では両方の `~/.cache` が、Windows では
TensorRT と OpenVINO の `%USERPROFILE%\.cache` がそのパスに替わります。

- GGUF の内容、変換方式の版、保存する数値の型が変わると、重みを変換し直します。
- GPU の特性、OS、TensorRT の版、重み、ネットワークの版、入力の範囲が変わると、該当する engine を作り直します。
  独自の GPU カーネルや TensorRT プラグインが変わった場合も、それを使う engine を作り直します。
  `max_batch` を変えた場合も、同時に処理できる件数に合わせて別の engine を作ります。
- ドライバーを更新した後でも、保存した engine を再利用できる時があります。読み込みに失敗すると作り直します。
  再利用の条件は [tensoracle のキャッシュの説明](https://sync-dev-org.github.io/tensoracle/docs/#save-and-reuse-an-engine) を参照してください。
- 導入の時に engine を先に作っておくには、使う時と同じモデル、`max_batch`、GPU、保存先で `await engine.prepare()` を呼び、
  続けて `await engine.aclose()` を呼びます。合成は要りません。CustomVoice では、合成に使う engine がこれで全部そろいます。
- engine は、GPU をほかの処理が使っていない時に作ってください。TensorRT は作成中に計算の候補の速さを測って選ぶので、
  混んだ GPU で作った engine は、保存した後もずっと遅いことがあります。
- Clone は準備の時に 20 秒までの参照音声に対応します。これを超える音声を初めて渡すと、
  その長さを扱える engine を作るので、約 20 秒待ちます (RTX A6000 での目安)。
  作成中は同じインスタンスで進むほかの合成も待ちます。作った engine は保存し、
  次の起動からは読み込むだけで使います。使う GPU のメモリも、扱う長さに合わせて増えます。
  さらに長い音声が用意した範囲を超えると、その都度作成が必要です。

`tensoracle cache list` で保存した engine の場所と容量を確認できます。

### 準備の時間と必要な容量の目安

RTX A6000 (48 GB) を一つのプロセスだけで使い、Linux (WSL2)、TensorRT 11.5、CPU 8 スレッド、`max_batch=1` で測った値です。
GPU の世代、CPU、ストレージ、OS で変わります。
1.7B の Q8_0 の値は 0.19.9、ほかの値は 0.19.5 で測りました。ほかの処理で混んでいるコンピューターでは、初回の準備に 2 倍以上かかることがありました。

| モデル | 形式 | 初回の準備 | 保存後の準備 | 保存する容量 | GPU のメモリ | 最初の音まで | 合成時間 / 音声の長さ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.7B CustomVoice | Q8_0 | 97 秒 | 9 秒 | 6.7 GB | 3,400 MiB | 19 ms | 0.09 |
| 1.7B CustomVoice | Q4_K_M | 139 秒 | 8 秒 | 8.1 GB | 4,550 MiB | 27 ms | 0.19 |
| 1.7B Base | Q8_0 | 111 秒 | 9 秒 | 7.0 GB | 3,950 MiB | 60 ms | 0.10 |
| 1.7B Base | Q4_K_M | 158 秒 | 8 秒 | 8.5 GB | 5,100 MiB | 61 ms | 0.17 |
| 0.6B CustomVoice | Q8_0 | 114 秒 | 5 秒 | 4.0 GB | 2,470 MiB | 23 ms | 0.11 |
| 0.6B CustomVoice | Q4_K_M | 115 秒 | 4 秒 | 4.1 GB | 2,630 MiB | 26 ms | 0.14 |
| 0.6B Base | Q8_0 | 124 秒 | 5 秒 | 4.3 GB | 3,020 MiB | 60 ms | 0.12 |
| 0.6B Base | Q4_K_M | 124 秒 | 5 秒 | 4.4 GB | 3,150 MiB | 54 ms | 0.14 |

- 合成時間を音声の長さで割った値は、小さいほど速いことを示します。0.12 なら、1 秒の音声を 0.12 秒で作ります。
- Q8_0 は、`max_batch=1` で `sm_86`、`sm_89`、`sm_120` の GPU を使うと、重みを 8 bit のまま読んで計算します。
  1.7B では重みの多くが、0.6B では一部がこの対象です。1.7B では、計算の一部を準備の時に済ませて GPU に置くので、
  GPU のメモリをおよそ 280 MiB 多く使います。`max_batch` を 2 以上にした時は、FP16 へ広げます。
- Q4_K_M は、読み込む時に重みを FP16 へ広げます。
- TensorRT は engine を作るたびに計算の候補を選び直すので、同じモデルでも、作り直すと合成時間が 1〜2 割変わることがあります。
- 保存する容量は、変換した重みと engine の合計で、GGUF を含みません。モデルごとに別に保存します。
  準備を始める前に、使うモデルの分の空きを用意してください。
- GPU のメモリは、CUDA の管理領域を含めてこのプロセスが使う最大の量です。1.7B Base の Q8_0 で `max_batch=2` にすると 5,580 MiB でした。
- 初回の準備では、ホストのメモリも 1.7B で 12 GiB ほど使います。
- 時間は英語の文を最長 4.8 秒 (60 フレーム) まで `stream()` で合成した 5 回の中央値です。Base の最初の音までには、2 秒の参照音声の処理を含みます。

## 合成の手順

以下の例では Linux の `/models` に Q8_0 のファイルを置きます。
Windows では `/models` を `C:/models` のようにドライブ名を含む絶対パスに置き換えてください。
Q4_K_M を使う時は、モデルの識別子と talker、codec のファイル名のそれぞれで `Q8_0` を `Q4_K_M` に替えます。
Q4_K_M は GGUF のファイルが小さい形式です。読み込んだ後の GPU のメモリは Q8_0 より少なくならないので、ファイルの大きさに制約がなければ Q8_0 を使ってください。

`Qwen3ModelSource` には talker GGUF と同じ quantization の codec GGUF の absolute path を渡します。constructor は path の構造だけを検査します。`await engine.prepare()` は wheel 同梱 `weights-manifest-v1.json` の basename、byte size、SHA-256 と weights を照合し、model の読み込みと短い試しの推論を行います。manifest の差し替えや照合 bypass はできません。weights のファイル自体が symbolic link の場合は受理しません。別の場所にある weights を使う時は、hard link かファイルのコピーを置いてください。

`qwen3_models()` は対応する model の目録を返します。識別子が分かっている場合は `qwen3_model()` で `Qwen3ModelInfo` を取得できます。`mode`、`talker_file`、`codec_file` で mode とファイル名を確認し、`source(directory)` に配置先の絶対パスを渡すと `Qwen3ModelSource` を作れます。目録の参照と source の作成は、GPU、native library、配置済みの weights がなくても行えます。

```python
from speechflow.qwen3 import qwen3_model

info = qwen3_model("qwen3-tts-0.6b-customvoice-Q8_0")
print(info.mode, info.talker_file, info.codec_file)
source = info.source("/models")
```

CustomVoice checkpoint は built-in speaker を使います。

```python
import asyncio

from speechflow.qwen3 import Qwen3CustomVoiceTTSEngine, Qwen3ModelSource


async def main() -> None:
    engine = Qwen3CustomVoiceTTSEngine(
        Qwen3ModelSource(
            talker_path="/models/qwen-talker-0.6b-customvoice-Q8_0.gguf",
            codec_path="/models/qwen-tokenizer-12hz-Q8_0.gguf",
        ),
        default_voice="ryan",
    )
    try:
        await engine.prepare()
        print(engine.list_voices())
        audio = await engine.get("こんにちは。", language="ja", max_new_tokens=256)
        print(audio.sample_rate, audio.data.shape)
        async for chunk in engine.stream("Streaming synthesis.", voice="Ryan"):
            print(chunk.data.shape)
    finally:
        await engine.aclose()


asyncio.run(main())
```

Base checkpoint の voice clone は、24 kHz / mono / finite float32 / `[-1, 1]` の `AudioData` を call ごとの `reference_audio` に渡します。参照音声は、`reference_text` を省略するか `None` または空文字列を渡す場合は 1,280 サンプル (約 53.33 ミリ秒) 以上、参照文を渡す場合は 1,920 サンプル (80 ミリ秒) 以上必要です。参照条件は engine に登録・保持されず、毎 call で抽出されます。

```python
import asyncio

from speechflow import AudioData
from speechflow.qwen3 import Qwen3CloneTTSEngine, Qwen3ModelSource


async def synthesize_reference(reference_audio: AudioData) -> None:
    async with Qwen3CloneTTSEngine(
        Qwen3ModelSource(
            talker_path="/models/qwen-talker-0.6b-base-Q8_0.gguf",
            codec_path="/models/qwen-tokenizer-12hz-Q8_0.gguf",
        )
    ) as clone:
        cloned = await clone.get(
            "This voice was cloned.",
            reference_audio=reference_audio,
            reference_text="Reference transcript.",
            language="en",
        )
        print(cloned.data.shape)
        async for chunk in clone.stream("Streaming clone.", reference_audio=reference_audio):
            print(chunk.data.shape)


# reference_audio は application が用意した 24 kHz mono float32 の AudioData。
asyncio.run(synthesize_reference(reference_audio))
```

`language` は共通の言語コードで指定します。Qwen3-TTS が扱う言語では、受理する code は `zh`、`en`、`de`、`it`、`pt`、`es`、`ja`、`ko`、`fr`、`ru` です。`language=None` は言語を指定せず、model が text から自動判定します。受理しない値は合成前に `ConfigurationError` になります。言語名、大文字、地域付き、3 文字の表記から対応する受理可能な code が一つに決まる場合、error message にその code を示します。合成する文の言語が決まっている時は、`language` でその言語を明示すると、自動判定よりイントネーションが自然になります。CustomVoice の各 speaker は、その speaker の母語で合成した時に質が最も高くなります (日本語は `ono_anna`。[Qwen3-TTS の model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice))。

CustomVoice と Clone の両方で、`get()` と `stream()` に `do_sample`、`temperature`、`top_k`、`top_p`、`repetition_penalty` を keyword argument として渡せます。これらは呼び出しごとの talker sampling に効きます。`do_sample` は bool、`temperature` と `repetition_penalty` は正の有限数、`top_k` は 0 から 2,147,483,647 までの整数、`top_p` は 0 より大きく 1 以下の有限数を受け付けます。`do_sample=False` は greedy、`top_k=0` と `top_p=1` はそれぞれの制限を使わない指定です。`seed` は符号付き 64 bit に収まる整数を受け付けます。合成する文、`instruct`、`reference_text` は、NUL 文字、UTF-8 で表せない文字 (対になっていないサロゲート)、制御用の token の始まりとして予約した `<|` を含められません。用意した engine に渡した不正な値は、native の合成を始める前に `ConfigurationError` になります。

設定値は `Qwen3CustomVoiceTTSEngine.validate_options(top_p=0.8, language="ja")` や `Qwen3CloneTTSEngine.validate_options(seed=42)` のように、engine の構築や model の読み込みの前に検査できます。両 class method は渡された合成の設定値を同期で検査し、有効な値には `None` を返し、不正な値には合成時と同じ `ConfigurationError` を送出します。Clone の `reference_audio` は省略できます (`None` を含む)。`model` と `voice` の model に依存する照合は合成時に行います。

両 engine の構築時には `codec_chunk_sec` を keyword argument として渡せます。正の有限数だけを受け付け、構築後に変更できません。この値は `get()` の buffered decode の chunk 幅に効き、streaming には効きません。Intel NPU を選ぶと、`get()` で一度に復元する長さは最大 8 フレーム (0.64 秒) です。sampling の引数と `codec_chunk_sec` を省くと、合成エンジンの既定値を使います。

CustomVoice と Clone の `get()` と `stream()` は、`max_new_tokens` を省略した場合 (`None` を含む)、合成の長さに `20 + 係数 × len(text)` frame の上限を設けます (1 frame = 80 ms)。ゆっくり話す指示にも対応できるよう、CustomVoice に `instruct` を渡すと、次の表の右列の係数を使います。

| `language` | `instruct` なし | `instruct` あり |
|---|---:|---:|
| `zh`、`None` または未指定 | 5 | 18 |
| `ja`、`ko` | 5 | 9 |
| その他の対応言語 | 2 | 4 |

`max_new_tokens` に整数 (1 から 2,147,483,647 まで) を渡すと、その値が上限になります。

この上限とは別に、model が一度に扱える長さは、入力 (話す文、`instruct`、参照音声とその文) と合成する frame を合わせて 4,096 位置までです。合成する音声は 1 frame ごとに 1 位置を使い、4,096 frame は約 328 秒に当たります。入力も位置を使うので、合成できる長さはこれより短くなります。入力が使う位置の数は、入力の種類で違います。超えると `InferenceError` になります。省略時の上限や `max_new_tokens` がこの限界より大きくても、扱える長さは延びません。長い文は分けて合成してください。

### 合成の終わり方

CustomVoice と Clone の `get()` と `stream()` は、文を読み終えた後に余分な声が続くのを抑えるため、モデルが示す合成終了の確率を 80 ms ごとに調べます。確率が初めて 10% 以上になると、語尾を残すために最大 2 frame (160 ms) 合成を続けます。その後に確率が下がっても、抽選の結果にかかわらずそこで止まります。抽選で先に終了が選ばれた場合は、その時点で止まります。

`do_sample=False` の場合も同じ規則が働きます。sampling の引数を変えても、終了確率の計算方法、しきい値、語尾を残す時間は変わりません。

終了の確率が低いまま合成が続くと、合成の長さの上限で止まります。この規則は、文の途中の長い無音や、文を読み始める前の余分な声には効きません。

### 長い無音と合成のやり直し

`get()` と `stream()` は、合成した音声の先頭、途中、末尾で無音が 2.5 秒を超えると、最初の 2.5 秒を残して超えた分を詰めます。合成の先頭から 20 ms ごとに音の大きさを測り、実効値が −50 dBFS 未満の区間を無音とみなします。指示した間にもこの規則が適用されます。

`seed` を省略した `get()` (`seed=None` を含む) は、次のいずれかに当たると、新しい乱数の種で最大 2 回まで合成し直します。

- 2.5 秒を超える無音があったとき
- `max_new_tokens` を省略し、無音を詰める前の音声が文の長さから決めた上限に達したとき
- 声のある区間の音量が `min_rms_dbfs` を下回るか、`max_rms_dbfs` を上回ったとき

たとえば、次の呼び出しでは −25 dBFS 以上、−16 dBFS 以下の音声を受け入れます。

```python
audio = await engine.get("こんにちは。", min_rms_dbfs=-25, max_rms_dbfs=-16)
```

下限と上限は片方だけでも指定できます。省略した側 (`None` を含む) は判定しません。両方を省くと音量では合成し直しません。`max_new_tokens` を指定しても音量は判定します。

音量は、先頭から 20 ms ごとの完全な区間のうち、無音を除いた全標本の二乗平均から求めます。該当する区間が一つもない場合は、下限を指定したときだけ音量が小さすぎるとみなします。

各値には −50 以上 0 以下の有限な実数を指定します。真偽値、下限が上限を超える指定、整数の `seed` との併用は `ConfigurationError` になります。`stream()` に音量の範囲を指定した場合も、合成前に同じ誤りを返します。

待ち時間は最大で合成 3 回分になります。3 回とも条件に当たると、最後の音声の無音を詰めて返します。`stream()` と `seed` に整数を渡した `get()` は一度だけ合成します。負の `seed` は、呼び出しごとに乱数の種を選ぶ指定です。この場合も `seed` を渡した扱いになり、`get()` は合成し直しません。長い無音の後の言葉が欠けた場合、無音を詰めても欠けた言葉は戻りません。

次の使い方で、長い無音や言葉の欠けが起きにくくなります。

- 乱れが出る文に略語の点 (「L. paracasei」の「L.」など) がある時は、点を外すか、読む言葉に書き直します
- `do_sample=False` と低い `temperature` は、無音に入る頻度を上げることがあります。乱れが出る時は、sampling の値を省いて native の既定値を使います
- 同じ engine では、同じ文、同じ設定、同じ `seed` (0 以上) の合成は同じ乱れを繰り返します。engine を作り直すと、同じ `seed` でも別の音声になることがあります。合成し直す時は、別の `seed` を渡すか、`seed` を省きます

ゆっくり話すよう `instruct` で指示し、文の途中で上限に達する場合は、`max_new_tokens` に長めの値を渡します。

`get()` / `stream()` は float32、24,000 Hz、mono の `AudioData` を返します。合成の前には `prepare()` が必要です。`async with engine` も model を用意し、終了時に閉じます。用意の前の合成は `EngineStateError`、閉じた後の合成は `EngineClosedError` になります。`prepare()` を繰り返しても読み込みは繰り返しません。用意の時間の上限は利用側が `asyncio.timeout()` などで付けます。取り消した操作は native の仕事が実際に終わるまで待つため、上限を超えて戻る場合があります。

`engine.capabilities` と `engine.health()` は同期で手元の値を返します。CustomVoice の `engine.list_voices()` も同期の読み取りで、用意の後に model の speaker を返します。用意の前と閉じた後の声の一覧は `EngineStateError` になり、一覧の取得で model を読み込みません。Clone は声の一覧を持たず、`capabilities.voice_listing` は false です。両 engine は 10 言語の自動判定に対応し、Clone は参照音声による声の作成にも対応します。

両 engine は構築時に `max_batch` を keyword argument として受け取ります。既定は `1` です。この値を native の batch サイズに設定し、`engine.capabilities.max_concurrency` として申告します。`get()` と `stream()` は同じ同時実行枠を使い、枠が埋まっている間は後から来た合成が待機します。同時に進む合成があると、同じ文と同じ `seed` でも、一件ずつ合成した時と音の長さや波形が変わることがあります。

engine の仕事をする操作は非同期です。同期の code から一連の非同期処理を呼ぶ場合は、core の `speechflow.run_sync()` を使えます。engine の失敗は共通の error 体系に従い、環境や native の部品の不足は `EnvironmentUnavailableError`、合成と資源の解放の失敗は `InferenceError`、中身のある text から音声が得られなかった時は `EmptyOutputError` になります。

## モデルと重みの一覧

0.6B の CustomVoice は、短い文で言葉が足されたり変わったりすることがあります。使う前に音声を聞いて確かめるか、1.7B を選んでください。

各行は talker と codec の組を示します。実機での確認結果は OS ごとに記載します。

| OS | Device | Architecture | Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|---|---|---|
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_86.json) |
| Linux | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_86.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--linux--sm_120a.json) |
| Linux | cuda | `sm_120a` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--linux--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--linux--sm_120a.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--linux.json) |
| Linux | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--linux.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--cpu--linux.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_86.json) |
| Windows | cuda | `sm_86` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_86.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--windows--sm_120a.json) |
| Windows | cuda | `sm_120a` | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--windows--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--windows--sm_120a.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--cpu--windows.json) |
| Windows | cpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--cpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--cpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q4_K_M--intel-gpu--windows.json) |
| Windows | intel-gpu | — | `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-base-Q8_0--intel-gpu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-0.6b-customvoice-Q8_0--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q4_K_M--intel-npu--windows.json) |
| Windows | intel-npu | — | `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/v0.20.0/qwen3-tts-1.7b-customvoice-Q8_0--intel-npu--windows.json) |

## 配布とライセンス

[PyPI](https://pypi.org/project/speechflow-qwen3/) では Linux 用の `py3-none-manylinux_2_28_x86_64` と
Windows 用の `py3-none-win_amd64` の wheel を公開します。

speechflow-qwen3 の code のライセンスは [MIT](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/LICENSE) です。
同梱する第三者の部品のライセンスは wheel と [licenses/](https://github.com/sync-dev-org/speechflow-qwen3/tree/main/licenses) で確認できます。
