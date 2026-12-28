# speechflow-qwen3

Qwen3-TTS の qwentts.cpp runtime を Python process 内で実行する SpeechFlow engine module です。配布対象は Linux x86_64、glibc 2.28 以上、CUDA 13.2 以上に対応する NVIDIA GPU です。

## インストール

Python 3.12 / 3.13 で、[PyPI](https://pypi.org/project/speechflow-qwen3/) の wheel をインストールします。

```bash
pip install speechflow-qwen3
```

## 対応環境

CPU ISA の下限は x86-64-v3 (AVX2 / FMA / F16C) です。producer 固有の CPU 命令へ最適化せず、AVX-512 は有効にしません。

NVIDIA driver は host が提供し、CUDA 13.2 以上に対応する必要があります。CUDA 13.2 の runtime は wheel の `libqwen.so` に静的に link します。cuBLAS の共有 library (`libcublas.so.13`、`libcublasLt.so.13`) は Python dependency `nvidia-cublas>=13.3,<14` が提供します。runtime host に system CUDA toolkit、compiler、CMake、Ninja、外部 build directory は必要ありません。

wheel は、compute capability 8.6、compute capability 8.9、compute capability 12.0 の real cubin を同じ wheel に含めます。

| Architecture | Compute capability | Representative GPU | Native target | Runtime evidence | Record |
|---|---:|---|---|---|---|
| `sm_86` | 8.6 | NVIDIA RTX A6000 | included | pending | — |
| `sm_89` | 8.9 | NVIDIA RTX 6000 Ada | included | pending | — |
| `sm_120a` | 12.0 | NVIDIA RTX PRO 4000 Blackwell | included | qualified | [qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json), [qwen3-tts-0.6b-base-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-base-Q8_0--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json), [qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json), [qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json), [qwen3-tts-1.7b-base-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-base-Q8_0--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json), [qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json) |

wheel は PTX を同梱しません。したがって未列挙の GPU 世代は JIT target を含めて対象外です。`included` は native target が archive contract に合格したことだけを表し、実機での成功は [qualified evidence](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-evidence.md) に pass record が採用されるまで `pending` です。

表の `qualified` は、link した記録に記載された version と wheel で動作を確かめたことを表します。記録の wheel の tag と SHA-256 は、その測定時の値を保持しています。

## Engine の使い方

weights は wheel に含まれません。`Qwen3ModelSource` には talker GGUF と同じ quantization の codec GGUF の absolute path を渡します。constructor は path の構造だけを検査します。`await engine.prepare()` は wheel 同梱 `weights-manifest-v1.json` の basename、byte size、SHA-256 と weights を照合し、model の読み込みと短い試しの推論を行います。manifest の差し替えや照合 bypass はできません。weights のファイル自体が symbolic link の場合は受理しません。別の場所にある weights を使う時は、hard link かファイルのコピーを置いてください。

`qwen3_models()` は対応する model の目録を返します。識別子が分かっている場合は `qwen3_model()` で `Qwen3ModelInfo` を取得できます。`mode`、`talker_file`、`codec_file` で mode とファイル名を確認し、`source(directory)` に配置先の絶対パスを渡すと `Qwen3ModelSource` を作れます。目録の参照と source の作成は、GPU、native library、配置済みの weights がなくても行えます。

```python
from speechflow.qwen3 import qwen3_model

info = qwen3_model("qwen3-tts-0.6b-customvoice-Q4_K_M")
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
            talker_path="/models/qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
            codec_path="/models/qwen-tokenizer-12hz-Q4_K_M.gguf",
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
            talker_path="/models/qwen-talker-0.6b-base-Q4_K_M.gguf",
            codec_path="/models/qwen-tokenizer-12hz-Q4_K_M.gguf",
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

両 engine の構築時には `codec_chunk_sec` を keyword argument として渡せます。正の有限数だけを受け付け、構築後に変更できません。この値は `get()` の buffered decode の chunk 幅に効き、streaming には効きません。sampling の引数と `codec_chunk_sec` を省いた場合、binding は `qt_tts_default_params` と `qt_init_default_params` が設定した native 既定値をそのまま渡します。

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

`seed` を省略した `get()` (`seed=None` を含む) は、次のどちらかに当たると、新しい乱数の種で最大 2 回まで合成し直します。

- 2.5 秒を超える無音があったとき
- `max_new_tokens` を省略し、無音を詰める前の音声が文の長さから決めた上限に達したとき

待ち時間は最大で合成 3 回分になります。3 回とも条件に当たると、最後の音声の無音を詰めて返します。`stream()` と `seed` に整数を渡した `get()` は一度だけ合成します。負の `seed` は、呼び出しごとに乱数の種を選ぶ指定です。この場合も `seed` を渡した扱いになり、`get()` は合成し直しません。長い無音の後の言葉が欠けた場合、無音を詰めても欠けた言葉は戻りません。

次の使い方で、長い無音や言葉の欠けが起きにくくなります。

- 乱れが出る文に略語の点 (「L. paracasei」の「L.」など) がある時は、点を外すか、読む言葉に書き直します
- `do_sample=False` と低い `temperature` は、無音に入る頻度を上げることがあります。乱れが出る時は、sampling の値を省いて native の既定値を使います
- 同じ文、同じ設定、同じ `seed` (0 以上) の合成は同じ乱れを繰り返します。合成し直す時は、別の `seed` を渡すか、`seed` を省きます

ゆっくり話すよう `instruct` で指示し、文の途中で上限に達する場合は、`max_new_tokens` に長めの値を渡します。

`get()` / `stream()` は float32、24,000 Hz、mono の `AudioData` を返します。合成の前には `prepare()` が必要です。`async with engine` も model を用意し、終了時に閉じます。用意の前の合成は `EngineStateError`、閉じた後の合成は `EngineClosedError` になります。`prepare()` を繰り返しても読み込みは繰り返しません。用意の時間の上限は利用側が `asyncio.timeout()` などで付けます。取り消した操作は native の仕事が実際に終わるまで待つため、上限を超えて戻る場合があります。

`engine.capabilities` と `engine.health()` は同期で手元の値を返します。CustomVoice の `engine.list_voices()` も同期の読み取りで、用意の後に model の speaker を返します。用意の前と閉じた後の声の一覧は `EngineStateError` になり、一覧の取得で model を読み込みません。Clone は声の一覧を持たず、`capabilities.voice_listing` は false です。両 engine は 10 言語の自動判定に対応し、Clone は参照音声による声の作成にも対応します。

両 engine は構築時に `max_batch` を keyword argument として受け取ります。既定は `1` です。この値を native の batch サイズに設定し、`engine.capabilities.max_concurrency` として申告します。`get()` と `stream()` は同じ同時実行枠を使い、枠が埋まっている間は後から来た合成が待機します。同時に進む合成があると、同じ文と同じ `seed` でも、一件ずつ合成した時と音の長さや波形が変わることがあります。

engine の仕事をする操作は非同期です。同期の code から一連の非同期処理を呼ぶ場合は、core の `speechflow.run_sync()` を使えます。engine の失敗は共通の error 体系に従い、環境や native の部品の不足は `EnvironmentUnavailableError`、合成と資源の解放の失敗は `InferenceError`、中身のある text から音声が得られなかった時は `EmptyOutputError` になります。

同梱 catalog は CustomVoice / Base、0.6B / 1.7B、Q4_K_M / Q8_0 の 8 pair を識別します。`pending` は record 未採用、`qualified` は pass record 採用、`failed` は fail record 採用です。catalog で識別できても pass record がない pair を `qualified` または `supported` とは表示しません。

| Model identifier | Mode | Talker GGUF | Codec GGUF | Qualified state | Evidence |
|---|---|---|---|---|---|
| `qwen3-tts-0.6b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-customvoice-Q4_K_M--sm_120a.json) |
| `qwen3-tts-0.6b-customvoice-Q8_0` | CustomVoice | `qwen-talker-0.6b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-customvoice-Q8_0--sm_120a.json) |
| `qwen3-tts-0.6b-base-Q4_K_M` | Base | `qwen-talker-0.6b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-base-Q4_K_M--sm_120a.json) |
| `qwen3-tts-0.6b-base-Q8_0` | Base | `qwen-talker-0.6b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-0.6b-base-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-0.6b-base-Q8_0--sm_120a.json) |
| `qwen3-tts-1.7b-customvoice-Q4_K_M` | CustomVoice | `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-customvoice-Q4_K_M--sm_120a.json) |
| `qwen3-tts-1.7b-customvoice-Q8_0` | CustomVoice | `qwen-talker-1.7b-customvoice-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-customvoice-Q8_0--sm_120a.json) |
| `qwen3-tts-1.7b-base-Q4_K_M` | Base | `qwen-talker-1.7b-base-Q4_K_M.gguf` | `qwen-tokenizer-12hz-Q4_K_M.gguf` | qualified | [qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-base-Q4_K_M--sm_120a.json) |
| `qwen3-tts-1.7b-base-Q8_0` | Base | `qwen-talker-1.7b-base-Q8_0.gguf` | `qwen-tokenizer-12hz-Q8_0.gguf` | qualified | [qwen3-tts-1.7b-base-Q8_0--sm_120a.json](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/docs/qualified-records/qwen3-tts-1.7b-base-Q8_0--sm_120a.json) |

## source からの build

開発者は、NVIDIA driver、CMake 3.31 以上、Ninja、gcc 14 の C/C++ compiler (`gcc-14` と `g++-14`) と、組織の private な recipe を読める `gh` の認証を用意します。CUDA 13.2 の build 用の部品は、Conan の consumer と lock が固定した `cuda-toolkit` から取得します。host の CUDA Toolkit は不要です。標準 wheel は開発用 repository の root の `uv build --wheel` で build します。依存の準備と native test は同 repository の `docs/development.md`、公開用の container の build は `docs/release.md` に従います。

## 配布とライセンス

distribution `speechflow-qwen3` は、一つの version に `py3-none-manylinux_2_28_x86_64` の wheel を一つ配布します。

speechflow-qwen3 の code のライセンスは [MIT](https://github.com/sync-dev-org/speechflow-qwen3/blob/main/LICENSE) です。wheel の `libqwen.so` に静的に link して同梱する CUDA runtime は、NVIDIA の End User License Agreement に従います。同梱する第三者の部品の license の全文は、wheel 内と [licenses/](https://github.com/sync-dev-org/speechflow-qwen3/tree/main/licenses) にあります。
