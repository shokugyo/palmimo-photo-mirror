"""Palmimo ミラーカメラ。

1. Palmimo に「写真撮って」と話しかける
2. Palmimo が「写真を撮ります。3、2、1」と言う
3. 頭のカメラで人物の写真を撮る
4. 撮った人物の両手両足のポーズを、鏡と同じ向き（左右反転）で骨格線つきの写真にしてブラウザに出し、
   Palmimo も鏡のように前脚と体でそのポーズをまねる
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import socket
import sys
import time
from pathlib import Path

import cv2


logger = logging.getLogger("palmimo_photo_mirror")

PHOTO_DIR = Path.home() / ".local" / "share" / "palmimo-photo-mirror" / "photos"
STANCE_SETTLE_SECONDS = 0.5

#: アプリに同梱した NLTK データ（piper-plus の英語の読み変換 g2p_en が使う）。
#: SDK は初回に GitHub からダウンロードしようとするが、DevKit からネットにつながらないと失敗する。
BUNDLED_NLTK_DATA = Path(__file__).resolve().parent / "nltk_data"

#: NLTK に読ませる場所。NLTK 3.10 以降は、ほかのアカウントが書き込める（グループ書き込み可など）
#: ディレクトリやファイルからはデータを読まない。DevKit の Portal は umask 002 でアプリを clone・起動するため、
#: 同梱分も SDK のキャッシュ（~/.cache/palmimo/models/nltk_data）も 775/664 になり拒否される。
#: そこで起動時に、自分だけが読み書きできる（0700/0600）ディレクトリへ同梱分を写して使う。
PRIVATE_NLTK_DATA = Path.home() / ".cache" / "palmimo-photo-mirror" / "nltk_data"


def _make_private_copy(dest_root: Path) -> None:
    """同梱の NLTK データを *dest_root* に写し、ディレクトリ 0700・ファイル 0600 にそろえる。"""
    dest_root.mkdir(parents=True, exist_ok=True)
    os.chmod(dest_root, 0o700)
    for src in sorted(BUNDLED_NLTK_DATA.rglob("*.zip")):
        rel = src.relative_to(BUNDLED_NLTK_DATA)
        dest = dest_root / rel
        for d in reversed(dest.relative_to(dest_root).parents[:-1]):
            (dest_root / d).mkdir(exist_ok=True)
            os.chmod(dest_root / d, 0o700)
        if not (dest.is_file() and dest.stat().st_size == src.stat().st_size):
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(src.read_bytes())
            os.replace(tmp, dest)
        os.chmod(dest, 0o600)


def _nltk_cannot_read(root: Path) -> str | None:
    """NLTK のセキュリティ検査を通って *root* から必要なデータを読めるか。読めなければ理由を返す。

    NLTK は zip を開く前に「許可されたルート（nltk.data.path と NLTK_DATA）の中か」も検査する。
    そのため *root* を検索パスに登録してから呼ぶこと。
    """
    import warnings

    import nltk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for resource in (
            "taggers/averaged_perceptron_tagger.zip",  # g2p_en が import 時に探す
            "taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",  # SDK が探す
            "taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.weights.json",
            "corpora/cmudict/cmudict",
        ):
            try:
                found = nltk.data.find(resource, paths=[str(root)])
                if not resource.endswith(".zip"):  # zip の中のファイルは実際に開いて確かめる
                    found.open().close()
            except (LookupError, OSError, ValueError) as exc:
                detail = " ".join(line.strip() for line in str(exc).splitlines() if line.strip("* "))
                return f"{resource}: {detail[:500]}"
    return None


def _register_nltk_path(path: str) -> None:
    current = [p for p in os.environ.get("NLTK_DATA", "").split(os.pathsep) if p and p != path]
    os.environ["NLTK_DATA"] = os.pathsep.join([path, *current])
    import nltk

    if path in nltk.data.path:
        nltk.data.path.remove(path)
    nltk.data.path.insert(0, path)


def _unregister_nltk_path(path: str) -> None:
    rest = [p for p in os.environ.get("NLTK_DATA", "").split(os.pathsep) if p and p != path]
    if rest:
        os.environ["NLTK_DATA"] = os.pathsep.join(rest)
    else:
        os.environ.pop("NLTK_DATA", None)
    import nltk

    if path in nltk.data.path:
        nltk.data.path.remove(path)


def use_bundled_nltk_data(dest_root: Path | None = None) -> Path | None:
    """同梱の NLTK データを自分専用のディレクトリに写し、NLTK の検索パスの先頭に入れる。

    環境変数 NLTK_DATA にも入れるので、子プロセスで読み変換が走っても見つかる。
    ホームに書き込めないときは、自分専用の一時ディレクトリを使う。使った場所を返す（失敗したら None）。
    """
    import tempfile

    candidates = [dest_root] if dest_root is not None else [PRIVATE_NLTK_DATA, None]
    for candidate in candidates:
        try:
            root = candidate or Path(tempfile.mkdtemp(prefix="palmimo-nltk-")) / "nltk_data"
            _make_private_copy(root)
        except OSError as exc:
            logger.warning("NLTK データを %s に用意できませんでした: %s", candidate, exc)
            continue
        path = str(root)
        _register_nltk_path(path)  # 許可されたルートにしてから検査する
        problem = _nltk_cannot_read(root)
        if problem is not None:
            _unregister_nltk_path(path)
            logger.warning("NLTK が %s のデータを読めませんでした: %s", root, problem)
            continue
        logger.info("NLTK データ: %s", path)
        return root
    logger.error("NLTK データを用意できませんでした。音声が出ないことがあります。")
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Palmimo ミラーカメラ")
    p.add_argument("--port", type=int, default=8080, help="写真を見る Web ページのポート")
    p.add_argument("--stt-model", default="gpt-4o-mini-transcribe", help="文字起こしのモデル")
    p.add_argument("--vad-threshold", type=float, default=600.0, help="話し始めと判定する音量（RMS）")
    p.add_argument("--gesture-seconds", type=float, default=3.0, help="まねする 1 つの動きの長さ（秒）")
    p.add_argument("--audio-device", default="ReSpeaker", help="マイク・スピーカーの名前（部分一致）")
    p.add_argument("--camera-rotation", type=int, default=180, choices=[0, 90, 180, 270])
    p.add_argument("--no-mimic", action="store_true", help="Palmimo の体でまねしない（写真の表示だけ）")
    p.add_argument("--no-servo", action="store_true", help="サーボを使わない（計算のみ）")
    return p.parse_args(argv)


def lan_address() -> str:
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    return "localhost"


def build_robot(args: argparse.Namespace):  # noqa: ANN201
    from palmimo_sdk import (
        DynamixelDriver,
        FaceDisplay,
        HeadCamera,
        HeadCameraConfig,
        MicStream,
        Palmimo,
        Speaker,
        SpeakerConfig,
    )

    mic = MicStream(device_name_hint=args.audio_device)
    robot = Palmimo(
        driver=None if args.no_servo else DynamixelDriver(),
        display=FaceDisplay(),
        speaker=Speaker(SpeakerConfig(lang="ja", device_name_hint=args.audio_device)),
        camera=HeadCamera(HeadCameraConfig(rotation=args.camera_rotation)),
        mic=mic,
    )
    return robot, mic


def say_and_wait(robot, text: str, min_seconds: float = 0.0) -> None:  # noqa: ANN001
    """話し終えるまで待つ。*min_seconds* より早く終わったら、その長さになるまで待つ。"""
    logger.info("[palmimo] %s", text)
    t0 = time.monotonic()
    handle = robot.say(text)
    if handle is not None:
        handle.join()
        if handle.error is not None:
            logger.warning("発話に失敗しました: %s", handle.error)
    rest = min_seconds - (time.monotonic() - t0)
    if rest > 0:
        time.sleep(rest)


def safe_expression(robot, name: str) -> None:  # noqa: ANN001
    try:
        robot.set_expression(name)
    except Exception as exc:  # 表情名がファームウェアにない場合など
        logger.debug("表情 %s を出せませんでした: %s", name, exc)


def take_photo(robot):  # noqa: ANN001, ANN201
    """古いフレームを捨ててから 1 枚撮る。"""
    frame = None
    for _ in range(4):
        ok, f = robot.camera.read()
        if ok and f is not None:
            frame = f
    return frame


def run_motion(robot, name: str, seconds: float) -> None:  # noqa: ANN001
    """モーションを実行し、必ず止めてから立ち姿勢に戻す（SDK の agent ツールと同じ手順）。"""
    from palmimo_sdk import MotionCancelled

    if not robot.set_motion(name):
        logger.info("モーション %s は今は実行できません（首の過熱保護中など）", name)
        return
    try:
        robot.run(seconds=seconds)
    except MotionCancelled:
        robot.stop()
        with contextlib.suppress(MotionCancelled):
            robot.run(seconds=STANCE_SETTLE_SECONDS)
        raise
    finally:
        robot.stop()
    robot.run(seconds=STANCE_SETTLE_SECONDS)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    use_bundled_nltk_data()  # Speaker を開く（robot.connect）より前に

    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY が設定されていません。Portal の「環境変数」で設定してください。")
        sys.exit(2)

    from palmimo_sdk import shutdown

    from . import mimic
    from .listen import Transcriber, UtteranceSegmenter, wait_for_trigger
    from .pose import PoseDetector, draw_mirror
    from .web import ViewerState, serve

    state = ViewerState()
    server = serve(state, args.port)
    logger.info("写真はブラウザで見られます: http://%s:%d/", lan_address(), args.port)

    state.update(status="姿勢推定モデルを準備中")
    detector = PoseDetector()
    transcribe = Transcriber(model=args.stt_model)
    segmenter = UtteranceSegmenter(threshold=args.vad_threshold)
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)

    robot, mic = build_robot(args)
    stop = shutdown.StopRequest()
    try:
        with shutdown.stop_flag_on_signals(stop) as should_stop:
            state.update(status="Palmimo を起動中")
            robot.connect()
            safe_expression(robot, "happy")
            say_and_wait(robot, "写真を撮ってほしいときは、写真撮って、と言ってください。")

            while not should_stop():
                state.update(status="「写真撮って」を待っています")
                heard = wait_for_trigger(
                    mic, segmenter, transcribe,
                    on_heard=lambda t: state.update(heard=t),
                    should_stop=should_stop,
                )
                if not heard:
                    break

                # 2. カウントダウン
                state.update(status="カウントダウン中")
                safe_expression(robot, "surprised")
                say_and_wait(robot, "写真を撮ります。")
                for n, spoken in (("3", "さん"), ("2", "に"), ("1", "いち")):
                    state.update(status=f"カウントダウン {n}")
                    say_and_wait(robot, spoken, min_seconds=1.0)

                # 3. 撮影
                state.update(status="撮影中")
                frame = take_photo(robot)
                if frame is None:
                    logger.error("カメラから画像を取れませんでした")
                    say_and_wait(robot, "ごめんなさい、カメラがうまく動きませんでした。")
                    continue
                say_and_wait(robot, "カシャ。")
                stamp = time.strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(PHOTO_DIR / f"{stamp}.jpg"), frame)

                # 4. 両手両足の判定 → 鏡像の骨格つき写真をブラウザへ
                state.update(status="ポーズを調べています")
                pose = detector.detect(frame)
                mirrored = draw_mirror(frame, pose)
                cv2.imwrite(str(PHOTO_DIR / f"{stamp}-mirror.jpg"), mirrored)
                ok, jpeg = cv2.imencode(".jpg", mirrored, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    state.set_photo(jpeg.tobytes())

                if not pose.found:
                    state.update(limbs={}, speech="人が見つかりませんでした。")
                    safe_expression(robot, "sad")
                    say_and_wait(robot, "人が見つかりませんでした。もう一度、写真撮って、と言ってください。")
                    continue

                plan = mimic.plan(pose.states, gesture_seconds=args.gesture_seconds)
                logger.info("ポーズ: %s → %s", pose.states.as_dict(), [a.motion for a in plan.actions])
                state.update(limbs=mimic.describe(pose.states), speech=plan.speech, status="まねしています")
                safe_expression(robot, "happy")
                say_and_wait(robot, plan.speech)
                if not args.no_mimic:
                    for action in plan.actions:
                        if should_stop():
                            break
                        run_motion(robot, action.motion, action.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        state.update(status="停止中")
        shutdown.park(robot)
        detector.close()
        server.shutdown()


if __name__ == "__main__":
    main()
