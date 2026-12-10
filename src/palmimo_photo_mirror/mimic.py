"""人物の両手両足の状態を、Palmimo の動きに置き換える（鏡のように左右を入れ替える）。

Palmimo は 6 本脚で、前の 2 本（脚 3 = 左前、脚 6 = 右前）を「手」として使う。
向かい合った人が右手を上げたら、鏡に映った像と同じく Palmimo は自分の左前脚を上げる。

体を支えている脚を勝手な角度で持ち上げると転倒するおそれがあるので、
SDK に用意された、安定性が確認されたジェスチャーだけを組み合わせる。
"""

from __future__ import annotations

from dataclasses import dataclass

from .pose import LimbStates


ARM_JA = {"up": "上げている", "side": "横に広げている", "down": "下ろしている", "unknown": "見えない"}
LEG_JA = {"lifted": "上げている", "open": "開いている", "down": "下ろしている", "unknown": "見えない"}


@dataclass
class Action:
    motion: str  # Palmimo.set_motion() に渡す名前
    seconds: float


@dataclass
class MimicPlan:
    speech: str
    actions: list[Action]


def describe(states: LimbStates) -> dict[str, str]:
    """Web 画面用の日本語の説明。"""
    return {
        "右手": ARM_JA[states.right_arm],
        "左手": ARM_JA[states.left_arm],
        "右足": LEG_JA[states.right_leg],
        "左足": LEG_JA[states.left_leg],
    }


def plan(states: LimbStates, gesture_seconds: float = 3.0) -> MimicPlan:
    right_raised = states.right_arm in ("up", "side")
    left_raised = states.left_arm in ("up", "side")
    actions: list[Action] = []
    words: list[str] = []

    # 手: 鏡像なので人物の右手 → Palmimo の左前脚
    if right_raised and left_raised:
        if states.right_arm == "side" and states.left_arm == "side":
            words.append("両手を広げていますね")
            actions.append(Action("clap", gesture_seconds))
        else:
            words.append("両手を上げていますね")
            actions.append(Action("wave_both", gesture_seconds))
    elif right_raised:
        words.append("右手を上げていますね")
        actions.append(Action("wave_left", gesture_seconds))
    elif left_raised:
        words.append("左手を上げていますね")
        actions.append(Action("wave_right", gesture_seconds))

    # 足: 支えている脚は上げられないので、体全体の動きで表す
    lifted = [s for s in (states.right_leg, states.left_leg) if s == "lifted"]
    opened = [s for s in (states.right_leg, states.left_leg) if s == "open"]
    if lifted:
        words.append("片足を上げていますね" if len(lifted) == 1 else "足を上げていますね")
        actions.append(Action("body_tilt", gesture_seconds))
    elif len(opened) == 2:
        words.append("足を開いていますね")
        actions.append(Action("stretch", gesture_seconds + 1.0))
    elif opened:
        words.append("足を横に出していますね")
        actions.append(Action("body_tilt", gesture_seconds))

    if not actions:
        return MimicPlan(speech="気をつけの姿勢ですね。", actions=[Action("nod", 1.5)])
    return MimicPlan(speech="、".join(words) + "。まねします。", actions=actions)
