"""ハードウェアなしで確かめられる部分のテスト。"""

from __future__ import annotations

import json
import tomllib
import urllib.request
from pathlib import Path

import numpy as np

from palmimo_photo_mirror import mimic, parse_args
from palmimo_photo_mirror.listen import UtteranceSegmenter, is_trigger
from palmimo_photo_mirror.pose import Point, classify
from palmimo_photo_mirror.web import ViewerState, serve


MANIFEST = tomllib.loads((Path(__file__).resolve().parents[1] / "palmimo.toml").read_text(encoding="utf-8"))


# ---- 「写真撮って」 -------------------------------------------------------

def test_trigger_phrases() -> None:
    for text in ("写真撮って", "写真撮って。", "しゃしん とって", "写真を撮って", "写真取ってよ", "ねえ、写真を撮影して"):
        assert is_trigger(text), text
    for text in ("こんにちは", "写真が好き", "とってもいいね"):
        assert not is_trigger(text), text


def test_segmenter_cuts_one_utterance() -> None:
    seg = UtteranceSegmenter(threshold=500)
    quiet = np.zeros(512, dtype=np.int16)
    loud = (np.ones(512) * 3000).astype(np.int16)
    out = [seg.feed(quiet) for _ in range(20)]
    out += [seg.feed(loud) for _ in range(30)]  # 約 1 秒の発話
    out += [seg.feed(quiet) for _ in range(30)]  # 無音で終わる
    got = [o for o in out if o is not None]
    assert len(got) == 1
    assert len(got[0]) >= 30 * 512


def test_segmenter_ignores_click() -> None:
    seg = UtteranceSegmenter(threshold=500)
    loud = (np.ones(512) * 3000).astype(np.int16)
    quiet = np.zeros(512, dtype=np.int16)
    out = [seg.feed(loud)] + [seg.feed(quiet) for _ in range(40)]
    assert all(o is None for o in out)


# ---- 両手両足の判定と鏡像のまね -------------------------------------------

def _person(right_wrist=(70, 160), left_wrist=(130, 160), right_ankle=(85, 300), left_ankle=(115, 300)):
    """正面を向いた人（画像の左側に人物の右半身が写る）。y は下向き。"""
    pts = {
        11: (120, 60), 12: (80, 60),  # 左肩, 右肩
        13: (130, 110), 14: (70, 110),
        15: left_wrist, 16: right_wrist,
        23: (115, 160), 24: (85, 160),  # 左腰, 右腰（胴の長さ = 100）
        25: (115, 230), 26: (85, 230),
        27: left_ankle, 28: right_ankle,
    }
    return {i: Point(x, y, True) for i, (x, y) in pts.items()}


def test_standing_still_nods() -> None:
    s = classify(_person())
    assert (s.right_arm, s.left_arm, s.right_leg, s.left_leg) == ("down", "down", "down", "down")
    assert [a.motion for a in mimic.plan(s).actions] == ["nod"]


def test_right_hand_up_is_mirrored_to_robot_left() -> None:
    s = classify(_person(right_wrist=(70, -10)))
    assert s.right_arm == "up" and s.left_arm == "down"
    assert [a.motion for a in mimic.plan(s).actions] == ["wave_left"]


def test_left_hand_up_is_mirrored_to_robot_right() -> None:
    s = classify(_person(left_wrist=(130, -10)))
    assert [a.motion for a in mimic.plan(s).actions] == ["wave_right"]


def test_both_hands_up_and_leg_lifted() -> None:
    s = classify(_person(right_wrist=(70, -10), left_wrist=(130, -10), left_ankle=(125, 240)))
    assert s.left_leg == "lifted" and s.right_leg == "down"
    assert [a.motion for a in mimic.plan(s).actions] == ["wave_both", "body_tilt"]


def test_t_pose_with_legs_apart() -> None:
    s = classify(_person(right_wrist=(-20, 65), left_wrist=(220, 65), right_ankle=(10, 300), left_ankle=(190, 300)))
    assert (s.right_arm, s.left_arm, s.right_leg, s.left_leg) == ("side", "side", "open", "open")
    assert [a.motion for a in mimic.plan(s).actions] == ["clap", "stretch"]


def test_hidden_limbs_are_unknown() -> None:
    p = _person()
    p[16] = Point(0, 0, False)
    assert classify(p).right_arm == "unknown"


# ---- マニフェスト ----------------------------------------------------------

def _argv_from_manifest() -> list[str]:
    params = MANIFEST["params"]
    argv: list[str] = []
    for part in MANIFEST["command"][1:]:
        if part.startswith("{") and part.endswith("}") and params[part[1:-1]]["type"] == "bool":
            p = params[part[1:-1]]
            if p["default"]:
                argv.append(p["flag"])
            continue
        for name, p in params.items():
            part = part.replace("{" + name + "}", str(p["default"]))
        argv.append(part)
    return argv


def test_manifest_defaults_match_cli() -> None:
    assert MANIFEST["command"][0] == "palmimo-photo-mirror"
    args = parse_args(_argv_from_manifest())
    defaults = parse_args([])
    assert vars(args) == vars(defaults)


# ---- Web 画面 --------------------------------------------------------------

def test_web_viewer_serves_state_and_photo() -> None:
    state = ViewerState()
    server = serve(state, 0)
    port = server.server_address[1]
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert "Palmimo ミラーカメラ" in html
        state.update(status="テスト中", limbs={"右手": "上げている"})
        state.set_photo(b"\xff\xd8fakejpeg")
        snap = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read())
        assert snap["status"] == "テスト中" and snap["photo_version"] == 1
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/photo.jpg").read() == b"\xff\xd8fakejpeg"
    finally:
        server.shutdown()


# ---- 同梱の NLTK データ ----------------------------------------------------

NLTK_RESOURCES = (
    "taggers/averaged_perceptron_tagger.zip",  # g2p_en が import 時に探すもの
    "taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",  # SDK が探すもの
    "taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.weights.json",
    "corpora/cmudict/cmudict",
)


def test_bundled_nltk_data_is_found(monkeypatch, tmp_path) -> None:
    import os
    import stat

    import nltk

    from palmimo_photo_mirror import use_bundled_nltk_data

    monkeypatch.setattr(nltk.data, "path", [])  # ほかの場所にあるデータは見ない
    monkeypatch.delenv("NLTK_DATA", raising=False)
    root = tmp_path / "nltk_data"
    assert use_bundled_nltk_data(root) == root
    assert nltk.data.path == [str(root)]
    assert os.environ["NLTK_DATA"] == str(root)
    for resource in NLTK_RESOURCES:
        nltk.data.find(resource)
    for p in [root, *root.rglob("*")]:
        mode = stat.S_IMODE(p.stat().st_mode)
        assert mode == (0o700 if p.is_dir() else 0o600), (p, oct(mode))


def test_nltk_data_works_even_when_umask_002(monkeypatch, tmp_path) -> None:
    """DevKit の Portal と同じ umask 002 でも、NLTK のセキュリティ検査を通る。"""
    import os

    import nltk

    from palmimo_photo_mirror import use_bundled_nltk_data

    monkeypatch.setattr(nltk.data, "path", [])
    monkeypatch.delenv("NLTK_DATA", raising=False)
    root = tmp_path / "nltk_data"
    root.mkdir(mode=0o775)
    os.chmod(root, 0o775)  # 前回 umask 002 で作られたグループ書き込み可のディレクトリが残っている
    old = os.umask(0o002)
    try:
        assert use_bundled_nltk_data(root) == root
    finally:
        os.umask(old)
    for resource in NLTK_RESOURCES:
        nltk.data.find(resource)


def test_nltk_data_works_when_system_temp_is_shared(monkeypatch) -> None:
    """DevKit と同じく /tmp が共有（1777）でも読める。

    NLTK は zip を開く前に「許可されたルートの中か」を検査し、共有の /tmp は許可しない。
    以前は検索パスに登録する前に検査していたので、DevKit でだけ失敗していた。
    """
    import shutil
    import tempfile

    import nltk

    from palmimo_photo_mirror import use_bundled_nltk_data

    shared = Path("/tmp").resolve()
    if not (shared.stat().st_mode & 0o002):
        import pytest

        pytest.skip("/tmp is not shared on this machine")
    monkeypatch.setattr(tempfile, "tempdir", str(shared))  # 一時ディレクトリを許可されたルートにしない
    monkeypatch.setattr(nltk.data, "path", [])
    monkeypatch.delenv("NLTK_DATA", raising=False)
    work = Path(tempfile.mkdtemp(prefix="palmimo-test-", dir=shared))
    try:
        root = work / "nltk_data"
        assert use_bundled_nltk_data(root) == root
        for resource in NLTK_RESOURCES:
            nltk.data.find(resource)
        raw = nltk.data.load("taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.classes.json", format="raw")
        assert raw  # 中身を実際に読める
    finally:
        shutil.rmtree(work, ignore_errors=True)
