"""マイクから発話を切り出し（音量ベース）、OpenAI で文字起こしして「写真撮って」を探す。"""

from __future__ import annotations

import io
import logging
import re
import time
import wave
from collections import deque
from collections.abc import Callable

import numpy as np


logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# 「写真撮って」「しゃしん とって」「写真を撮影して」などを受け付ける
_TRIGGER = re.compile(r"(写真|しゃしん|シャシン).{0,4}(撮|と|取|トッ|さつえい|撮影)")


def is_trigger(text: str) -> bool:
    compact = re.sub(r"[\s、。,.!！?？「」]", "", text)
    return bool(_TRIGGER.search(compact))


def to_mono_int16(chunk: np.ndarray) -> np.ndarray:
    a = np.asarray(chunk)
    if a.ndim > 1:
        a = a[:, 0]
    return a.astype(np.int16, copy=False)


def encode_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class UtteranceSegmenter:
    """音量（RMS）が閾値を超えたところから、無音が続くところまでを 1 発話として切り出す。"""

    def __init__(
        self,
        threshold: float,
        sample_rate: int = SAMPLE_RATE,
        pre_roll_s: float = 0.3,
        silence_s: float = 0.7,
        min_speech_s: float = 0.4,
        max_speech_s: float = 6.0,
    ) -> None:
        self.threshold = threshold
        self.sr = sample_rate
        self.pre_roll_s = pre_roll_s
        self.silence_s = silence_s
        self.min_speech_s = min_speech_s
        self.max_speech_s = max_speech_s
        self.reset()

    def reset(self) -> None:
        self._pre: deque[np.ndarray] = deque()
        self._pre_len = 0
        self._buf: list[np.ndarray] = []
        self._buf_len = 0
        self._voiced_len = 0
        self._silence_len = 0
        self._active = False

    def feed(self, chunk: np.ndarray) -> np.ndarray | None:
        """チャンクを渡す。発話が 1 つ終わったら、その音声を返す。"""
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) if len(chunk) else 0.0
        loud = rms >= self.threshold
        n = len(chunk)
        if not self._active:
            self._pre.append(chunk)
            self._pre_len += n
            while self._pre and self._pre_len - len(self._pre[0]) >= self.pre_roll_s * self.sr:
                self._pre_len -= len(self._pre.popleft())
            if loud:
                self._active = True
                self._buf = list(self._pre)
                self._buf_len = self._pre_len
                self._voiced_len = n
                self._silence_len = 0
                self._pre.clear()
                self._pre_len = 0
            return None

        self._buf.append(chunk)
        self._buf_len += n
        if loud:
            self._voiced_len += n
            self._silence_len = 0
        else:
            self._silence_len += n
        ended = self._silence_len >= self.silence_s * self.sr or self._buf_len >= self.max_speech_s * self.sr
        if not ended:
            return None
        audio = np.concatenate(self._buf)
        voiced = self._voiced_len
        self.reset()
        if voiced < self.min_speech_s * self.sr:
            return None
        return audio


class Transcriber:
    def __init__(self, model: str, language: str = "ja") -> None:
        from openai import OpenAI

        self._client = OpenAI()  # OPENAI_API_KEY を環境変数から読む
        self._model = model
        self._language = language

    def __call__(self, audio: np.ndarray) -> str:
        f = io.BytesIO(encode_wav(audio))
        f.name = "utterance.wav"
        result = self._client.audio.transcriptions.create(
            model=self._model, file=f, language=self._language, prompt="写真撮って"
        )
        return result.text.strip()


def wait_for_trigger(
    mic: object,
    segmenter: UtteranceSegmenter,
    transcribe: Callable[[np.ndarray], str],
    on_heard: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> bool:
    """「写真撮って」が聞こえるまで待つ。聞こえたら True、止められたら False。"""
    segmenter.reset()
    with mic.stream() as chunks:  # type: ignore[attr-defined]
        while not should_stop():
            chunk = chunks.get(timeout=0.5)
            if chunk is None:
                continue
            audio = segmenter.feed(to_mono_int16(chunk))
            if audio is None:
                continue
            t0 = time.monotonic()
            try:
                text = transcribe(audio)
            except Exception as exc:  # ネットワークの一時的な失敗では止めない
                logger.warning("文字起こしに失敗しました: %s", exc)
                continue
            logger.info("聞こえた: %r (%.1f 秒)", text, time.monotonic() - t0)
            if on_heard:
                on_heard(text)
            if is_trigger(text):
                return True
    return False
