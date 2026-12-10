"""人物の姿勢推定（MediaPipe Pose Landmarker）と、両手両足の判定・鏡像の描画。"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MODEL_PATH = Path.home() / ".cache" / "palmimo-photo-mirror" / "pose_landmarker_full.task"

# MediaPipe Pose のランドマーク番号（人物自身から見た左右）
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

VISIBILITY_MIN = 0.5

# 描画色（BGR）。人物の右半身はオレンジ、左半身は水色。
COLOR_RIGHT = (0, 140, 255)
COLOR_LEFT = (255, 180, 0)
COLOR_BODY = (200, 200, 200)


@dataclass
class Point:
    x: float  # ピクセル
    y: float  # ピクセル（下向きが正）
    visible: bool


@dataclass
class LimbStates:
    """人物自身から見た左右で、各手足の状態を持つ。"""

    right_arm: str = "unknown"  # up / side / down / unknown
    left_arm: str = "unknown"
    right_leg: str = "unknown"  # lifted / open / down / unknown
    left_leg: str = "unknown"

    def as_dict(self) -> dict[str, str]:
        return {
            "right_arm": self.right_arm,
            "left_arm": self.left_arm,
            "right_leg": self.right_leg,
            "left_leg": self.left_leg,
        }


@dataclass
class PoseResult:
    found: bool
    points: dict[int, Point] = field(default_factory=dict)
    states: LimbStates = field(default_factory=LimbStates)


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """姿勢推定モデルがなければダウンロードする（初回のみ、約 9 MB）。"""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("姿勢推定モデルをダウンロードしています: %s", MODEL_URL)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.rename(path)
    return path


class PoseDetector:
    """静止画 1 枚から 1 人分のランドマークを取り出す。"""

    def __init__(self, model_path: Path | None = None) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path or ensure_model())),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray) -> PoseResult:
        import mediapipe as mp

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return PoseResult(found=False)
        landmarks = result.pose_landmarks[0]
        points = {}
        for i, lm in enumerate(landmarks):
            vis = lm.visibility if lm.visibility is not None else 1.0
            points[i] = Point(x=lm.x * w, y=lm.y * h, visible=vis >= VISIBILITY_MIN)
        return PoseResult(found=True, points=points, states=classify(points))

    def close(self) -> None:
        self._landmarker.close()


def _arm_state(shoulder: Point, elbow: Point, wrist: Point, scale: float) -> str:
    if not (shoulder.visible and wrist.visible):
        return "unknown"
    dy = shoulder.y - wrist.y  # 正なら手首が肩より上
    dx = abs(wrist.x - shoulder.x)
    if dy > 0.25 * scale:
        return "up"
    if abs(dy) <= 0.35 * scale and dx > 0.6 * scale:
        return "side"
    return "down"


def _leg_state(hip: Point, knee: Point, ankle: Point, other_ankle: Point, scale: float) -> str:
    if not (hip.visible and ankle.visible):
        return "unknown"
    # 足首がもう一方の足首より明らかに高ければ「上げている」。
    # 膝の高さだけで決めると、踏み込み（ランジ）で曲げた脚を誤って上げていると判定する。
    if other_ankle.visible:
        if other_ankle.y - ankle.y > 0.25 * scale:
            return "lifted"
    elif knee.visible and knee.y - hip.y < 0.3 * scale:
        return "lifted"
    if abs(ankle.x - hip.x) > 0.55 * scale:
        return "open"
    return "down"


def classify(p: dict[int, Point]) -> LimbStates:
    """ランドマークから両手両足の状態を決める。基準の長さは胴の長さ（肩の中点〜腰の中点）。"""
    sh_y = (p[L_SHOULDER].y + p[R_SHOULDER].y) / 2
    hip_y = (p[L_HIP].y + p[R_HIP].y) / 2
    scale = abs(hip_y - sh_y)
    if scale < 1:
        scale = abs(p[L_SHOULDER].x - p[R_SHOULDER].x) * 1.5 or 1.0
    return LimbStates(
        right_arm=_arm_state(p[R_SHOULDER], p[R_ELBOW], p[R_WRIST], scale),
        left_arm=_arm_state(p[L_SHOULDER], p[L_ELBOW], p[L_WRIST], scale),
        right_leg=_leg_state(p[R_HIP], p[R_KNEE], p[R_ANKLE], p[L_ANKLE], scale),
        left_leg=_leg_state(p[L_HIP], p[L_KNEE], p[L_ANKLE], p[R_ANKLE], scale),
    )


def draw_mirror(frame_bgr: np.ndarray, pose: PoseResult) -> np.ndarray:
    """写真を左右反転（鏡と同じ見え方）し、両手両足の骨格線を重ねる。

    鏡像なので、人物の右手は画像の右側に写る（鏡の前に立ったときと同じ）。
    """
    h, w = frame_bgr.shape[:2]
    out = cv2.flip(frame_bgr, 1)
    if not pose.found:
        return out
    thick = max(3, round(min(w, h) / 120))

    def pt(i: int) -> tuple[int, int] | None:
        q = pose.points.get(i)
        if q is None or not q.visible:
            return None
        return (round(w - 1 - q.x), round(q.y))  # x を反転

    def line(a: int, b: int, color: tuple[int, int, int]) -> None:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            cv2.line(out, pa, pb, color, thick, cv2.LINE_AA)

    line(L_SHOULDER, R_SHOULDER, COLOR_BODY)
    line(L_HIP, R_HIP, COLOR_BODY)
    line(L_SHOULDER, L_HIP, COLOR_BODY)
    line(R_SHOULDER, R_HIP, COLOR_BODY)
    for a, b, c in (
        (R_SHOULDER, R_ELBOW, COLOR_RIGHT), (R_ELBOW, R_WRIST, COLOR_RIGHT),
        (L_SHOULDER, L_ELBOW, COLOR_LEFT), (L_ELBOW, L_WRIST, COLOR_LEFT),
        (R_HIP, R_KNEE, COLOR_RIGHT), (R_KNEE, R_ANKLE, COLOR_RIGHT),
        (L_HIP, L_KNEE, COLOR_LEFT), (L_KNEE, L_ANKLE, COLOR_LEFT),
    ):
        line(a, b, c)
    for i, c in (
        (R_SHOULDER, COLOR_RIGHT), (R_ELBOW, COLOR_RIGHT), (R_WRIST, COLOR_RIGHT),
        (R_HIP, COLOR_RIGHT), (R_KNEE, COLOR_RIGHT), (R_ANKLE, COLOR_RIGHT),
        (L_SHOULDER, COLOR_LEFT), (L_ELBOW, COLOR_LEFT), (L_WRIST, COLOR_LEFT),
        (L_HIP, COLOR_LEFT), (L_KNEE, COLOR_LEFT), (L_ANKLE, COLOR_LEFT),
    ):
        q = pt(i)
        if q:
            cv2.circle(out, q, thick + 3, c, -1, cv2.LINE_AA)
            cv2.circle(out, q, thick + 3, (255, 255, 255), 1, cv2.LINE_AA)
    return out
