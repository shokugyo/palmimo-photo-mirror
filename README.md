# Palmimo ミラーカメラ（photo-mirror）

[palmimo-app-template](https://github.com/Jizai-inc/palmimo-app-template) をもとにした Palmimo DevKit 用のアプリです。

1. Palmimo に「写真撮って」と話しかけます。
2. Palmimo が「写真を撮ります。3、2、1」と言います。
3. 頭のカメラで人物の写真を撮ります。
4. 撮った人物の両手両足のポーズを、次の 2 つの形で鏡のように返します。
   - **ブラウザ**: 写真を左右反転（鏡と同じ見え方）し、両手両足の骨格線を重ねて表示します。人物の右半身はオレンジ、左半身は水色です。
   - **Palmimo の体**: 向かい合った鏡のように、人物の右手は Palmimo の左前脚、左手は右前脚でまねします。

## ポーズとまねする動き

| 人物のポーズ | Palmimo の動き |
|---|---|
| 右手を上げる（または横に出す） | 左前脚で手を振る（`wave_left`） |
| 左手を上げる（または横に出す） | 右前脚で手を振る（`wave_right`） |
| 両手を上げる | 両前脚で手を振る（`wave_both`） |
| 両手を横に広げる | 両前脚で拍手する（`clap`） |
| 片足を上げる、片足を横に出す | 体を傾ける（`body_tilt`） |
| 両足を開く | 伸びをする（`stretch`） |
| 気をつけ | うなずく（`nod`） |

Palmimo は 6 本の脚で体を支えているので、脚を人の脚と同じ角度に動かすと転倒するおそれがあります。
そのため SDK に用意された、安定性が確認されたジェスチャーだけを組み合わせています。

## 仕組み

| ファイル | 役割 |
|---|---|
| `palmimo.toml` | Portal 用のマニフェスト。`camera`・`audio`・`motor_display` を使います |
| `src/palmimo_photo_mirror/__init__.py` | メインの流れ（待ち受け → カウントダウン → 撮影 → 表示 → まね） |
| `src/palmimo_photo_mirror/listen.py` | 音量で発話を切り出し、OpenAI で文字起こしして「写真撮って」を探す |
| `src/palmimo_photo_mirror/pose.py` | MediaPipe Pose Landmarker で姿勢を推定し、両手両足を判定して鏡像を描く |
| `src/palmimo_photo_mirror/mimic.py` | 両手両足の状態を Palmimo のモーションに置き換える（左右を入れ替える） |
| `src/palmimo_photo_mirror/web.py`, `static/index.html` | 写真を見る Web ページ |

- 姿勢推定モデル（約 9 MB）は初回の起動時に `~/.cache/palmimo-photo-mirror/` にダウンロードされます。
- 音声合成（piper-plus）の英語の読み変換が使う NLTK データ（`cmudict`、`averaged_perceptron_tagger`、`averaged_perceptron_tagger_eng`）は
  `src/palmimo_photo_mirror/nltk_data/` に同梱しています。DevKit がネットにつながらなくても音声が出ます。
  出どころは [nltk_data](https://github.com/nltk/nltk_data) で、SDK が指定するものと同じファイル（SHA-256 一致）です。
- 撮った写真（元の写真と鏡像）は `~/.local/share/palmimo-photo-mirror/photos/` に保存されます。

## DevKit へのインストール

1. このディレクトリを GitHub に push します（`pyproject.toml`・`uv.lock`・`.python-version` も含めます）。
2. Portal の **アプリ** → **アプリを追加** → **GitHub URL** でリポジトリを入れます。
3. **環境変数** で `OPENAI_API_KEY` を設定します（文字起こしに使います）。
4. **起動** を押し、アプリの画面のリンク（`http://<DevKit>:8080/`）をブラウザで開きます。
5. Palmimo の前に全身が写るように立ち、「写真撮って」と話しかけます。

## パラメータ

| 名前 | 既定値 | 説明 |
|---|---|---|
| `port` | 8080 | 写真を見る Web ページのポート |
| `stt_model` | `gpt-4o-mini-transcribe` | 文字起こしのモデル |
| `vad_threshold` | 600 | 話し始めと判定する音量。反応しないときは下げ、雑音で反応するときは上げます |
| `gesture_seconds` | 3.0 | まねする動き 1 つの長さ（秒） |
| `audio_device` | `ReSpeaker` | マイク・スピーカーの名前（部分一致） |
| `camera_rotation` | 180 | カメラ画像の回転。写真が逆さまなら変えます |
| `no_mimic` | false | Palmimo の体でまねせず、写真の表示だけにします |

## 開発

```bash
uv sync
uv run pytest           # ハードウェアなしで動く部分のテスト
```
