import os
import tempfile
import ffmpeg
from faster_whisper import WhisperModel


def extract_audio(video_path: str, output_path: str) -> str:
    """從影片檔抽取音訊，轉成 16kHz mono WAV"""
    (
        ffmpeg
        .input(video_path)
        .output(output_path, ar=16000, ac=1, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )
    return output_path


def format_timestamp(seconds: float) -> str:
    """將秒數轉成 SRT 時間格式 HH:MM:SS,mmm"""
    ms = int((seconds % 1) * 1000)
    s = int(seconds) % 60
    m = int(seconds // 60) % 60
    h = int(seconds // 3600)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list) -> str:
    """將 segments 轉成 SRT 字幕格式"""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        lines.append(f"{i}\n{start} --> {end}\n{seg['text'].strip()}\n")
    return "\n".join(lines)


def segments_to_text(segments: list) -> str:
    """將 segments 轉成純文字"""
    return "\n".join(seg["text"].strip() for seg in segments)


def transcribe(
    video_path: str,
    model_size: str = "medium",
    language: str = "zh",
    progress_callback=None,
) -> dict:
    """
    主要轉錄函式

    Returns:
        {
            "text": 純文字,
            "srt": SRT 字幕內容,
            "segments": 原始 segment 列表,
        }
    """
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio_path = tmp.name

    try:
        if progress_callback:
            progress_callback(0.1, "正在抽取音訊...")
        extract_audio(video_path, audio_path)

        if progress_callback:
            progress_callback(0.3, "正在載入模型並辨識語音...")

        segments_iter, info = model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        segments = []
        for seg in segments_iter:
            segments.append({
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            })
            if progress_callback:
                progress_callback(
                    min(0.9, 0.3 + (seg.end / max(info.duration, 1)) * 0.6),
                    f"辨識中... {seg.end:.1f}s / {info.duration:.1f}s",
                )

        if progress_callback:
            progress_callback(1.0, "完成！")

        return {
            "text": segments_to_text(segments),
            "srt": segments_to_srt(segments),
            "segments": segments,
        }

    finally:
        if os.path.exists(audio_path):
            os.unlink(audio_path)
