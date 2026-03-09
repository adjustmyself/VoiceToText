import os
import sys
import tempfile
import gradio as gr
from transcriber import transcribe

# 打包成執行檔時，把同目錄的 ffmpeg.exe 加入 PATH
if getattr(sys, "frozen", False):
    exe_dir = os.path.dirname(sys.executable)
    os.environ["PATH"] = exe_dir + os.pathsep + os.environ.get("PATH", "")

SUPPORTED_FORMATS = [".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv",
                     ".m4a", ".mp3", ".wav", ".aac", ".ogg", ".flac"]

MODEL_OPTIONS = {
    "tiny   (最快，準確率較低)": "tiny",
    "base   (快速，適合短片)": "base",
    "small  (平衡)": "small",
    "medium (推薦，中文效果佳)": "medium",
    "large-v3 (最準確，速度較慢)": "large-v3",
}

LANGUAGE_OPTIONS = {
    "中文 (自動繁簡)": "zh",
    "英文": "en",
    "日文": "ja",
    "自動偵測": None,
}


def process_video(video_file, model_label, language_label, progress=gr.Progress()):
    if video_file is None:
        raise gr.Error("請上傳影片檔案")

    ext = os.path.splitext(video_file)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise gr.Error(f"不支援的格式：{ext}，請上傳 {', '.join(SUPPORTED_FORMATS)}")

    model_size = MODEL_OPTIONS[model_label]
    language = LANGUAGE_OPTIONS[language_label]

    def on_progress(ratio, msg):
        progress(ratio, desc=msg)

    result = transcribe(
        video_path=video_file,
        model_size=model_size,
        language=language,
        progress_callback=on_progress,
    )

    # 儲存輸出檔案
    base_name = os.path.splitext(os.path.basename(video_file))[0]
    tmp_dir = tempfile.mkdtemp()

    txt_path = os.path.join(tmp_dir, f"{base_name}.txt")
    srt_path = os.path.join(tmp_dir, f"{base_name}.srt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(result["text"])

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(result["srt"])

    return result["text"], txt_path, srt_path


with gr.Blocks(title="影片轉文字", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 影片轉文字工具")
    gr.Markdown("上傳影片或錄音檔，自動辨識語音並輸出文字與字幕檔。使用 CPU 執行，AMD 顯卡也能正常使用。")

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.File(
                label="上傳影片 / 錄音檔",
                file_types=SUPPORTED_FORMATS,
            )
            model_dropdown = gr.Dropdown(
                choices=list(MODEL_OPTIONS.keys()),
                value="medium (推薦，中文效果佳)",
                label="模型大小",
            )
            language_dropdown = gr.Dropdown(
                choices=list(LANGUAGE_OPTIONS.keys()),
                value="中文 (自動繁簡)",
                label="語言",
            )
            run_btn = gr.Button("開始轉錄", variant="primary")

        with gr.Column(scale=2):
            text_output = gr.Textbox(
                label="辨識結果（純文字）",
                lines=20,
                show_copy_button=True,
            )
            with gr.Row():
                txt_download = gr.File(label="下載 .txt")
                srt_download = gr.File(label="下載 .srt 字幕")

    run_btn.click(
        fn=process_video,
        inputs=[video_input, model_dropdown, language_dropdown],
        outputs=[text_output, txt_download, srt_download],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
