"""Gradio UI for the YOLOv8 Quality Inspector. Entry point of the Hugging Face Space."""
import html
import secrets
from datetime import datetime
from pathlib import Path

import spaces  # noqa: F401  must come before torch and gradio on ZeroGPU
import gradio as gr

from src import detector
from src.db import get_history
from src.drawing import COLOURS, draw_defects
from src.errors import AppError
from src.schemas import DEFAULT_CONFIDENCE, MAX_CONFIDENCE, MIN_CONFIDENCE
from src.service import MAX_BYTES, inspect_image

PROFILE_URL = "https://github.com/asadehsan11"
REPO_URL = f"{PROFILE_URL}/yolov8-quality-inspector"
HISTORY_COLUMNS = ["Time (UTC)", "File", "Verdict", "Defects", "Top confidence", "Threshold"]
CSS_PATH = Path(__file__).parent / "assets" / "style.css"
THEME = gr.themes.Base(
    primary_hue="neutral",
    neutral_hue="slate",
    radius_size="none",
    font=[gr.themes.GoogleFont("Archivo"), "Arial", "sans-serif"],
)

INTRO = """
<div class="intro">
  <h1>Steel surface inspection</h1>
  <p>Upload a close-up of hot-rolled steel. The model marks the defects it finds and gives
  a PASS or FAIL.</p>
</div>
"""
WAITING = '<div class="waiting">The verdict will appear here.</div>'
FOOTER = f"""
<div class="footer">Built by <a href="{PROFILE_URL}" target="_blank">Asad Ehsan</a>.
<a href="{REPO_URL}" target="_blank">Source code</a>.
Trained on NEU-DET by K. Song and Y. Yan, Northeastern University.
A demo, not a certified inspection system.</div>
"""


def message(text):
    return f'<div class="notice" role="alert">{html.escape(text)}</div>'


def summarise(counts):
    return ", ".join(f"{count} {name}" for name, count in counts.items()) or "none"


def result_panel(result):
    """The verdict with the number of defects of each type."""
    total = len(result.defects)
    if total:
        reason = f"{total} defect{'s' if total > 1 else ''} at or above {result.threshold:.2f} confidence"
    else:
        reason = f"No defect at or above {result.threshold:.2f} confidence"
    rows = "".join(
        f'<tr><td><span class="key" style="background:{COLOURS[name]}"></span>{name}</td>'
        f"<td>{count}</td>"
        f"<td>{max(d.confidence for d in result.defects if d.type == name):.2f}</td></tr>"
        for name, count in result.defect_counts.items()
    )
    table = (
        "<table><thead><tr><th>Defect</th><th>Count</th><th>Top confidence</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        if rows
        else ""
    )
    return (
        f'<div class="verdict {result.verdict.lower()}"><strong>{result.verdict}</strong>'
        f"<span>{reason}</span></div>{table}"
        f'<div class="meta">{html.escape(result.filename)}, {result.duration_ms:.0f} ms</div>'
    )


def new_visitor(visitor_id):
    """Keep the random ID saved in this browser, or create one."""
    return visitor_id or secrets.token_hex(16)


def history_rows(visitor_id):
    rows = []
    for row in get_history(visitor_id):
        counts = {}
        for defect in row["defects"]:
            counts[defect["type"]] = counts.get(defect["type"], 0) + 1
        top = row["top_confidence"]
        rows.append([
            datetime.fromisoformat(row["created_at"]).strftime("%d %b %Y, %H:%M"),
            row["filename"],
            row["verdict"],
            summarise(counts),
            "-" if top is None else f"{top:.2f}",
            f"{row['threshold']:.2f}",
        ])
    return rows


def run_inspection(path, confidence, visitor_id):
    """Returns the marked image, the verdict panel and the updated history."""
    if not path:
        return None, message("Choose an image first."), history_rows(visitor_id)
    path = Path(path)
    try:
        data = path.read_bytes()
        result, image = inspect_image(data, path.name, confidence, "app", visitor_id)
    except AppError as e:
        return None, message(str(e)), history_rows(visitor_id)
    return draw_defects(image, result.defects), result_panel(result), history_rows(visitor_id)


def model_notice():
    try:
        detector.get_model()
    except AppError as e:
        return gr.update(value=message(str(e)), visible=True)
    return gr.update(visible=False)


with gr.Blocks(title="YOLOv8 Quality Inspector", analytics_enabled=False) as demo:
    # Kept in the browser's local storage. The value is only a random ID, so the "secret" just
    # has to stay the same between restarts for the history to be found again.
    visitor = gr.BrowserState("", storage_key="inspector_visitor", secret="quality-inspector")
    gr.HTML('<div class="brand">YOLOv8 Quality Inspector</div>', padding=False)
    with gr.Tab("Inspect"):
        gr.HTML(INTRO, padding=False)
        notice = gr.HTML(visible=False, padding=False)
        with gr.Row(equal_height=False):
            with gr.Column():
                # A file rather than gr.Image, so that the original bytes and name are checked.
                upload = gr.File(
                    label="Steel image (JPG, PNG, BMP or WebP)",
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".webp"],
                    type="filepath",
                    height=150,
                )
                threshold = gr.Slider(
                    MIN_CONFIDENCE,
                    MAX_CONFIDENCE,
                    value=DEFAULT_CONFIDENCE,
                    step=0.05,
                    label="Confidence threshold",
                    info="Lower finds more defects but raises more false alarms.",
                )
                button = gr.Button("Inspect", variant="primary", elem_id="inspect")
                verdict = gr.HTML(WAITING, padding=False)
            with gr.Column():
                marked = gr.Image(
                    label="Marked image", interactive=False, format="png", buttons=["download"]
                )
    with gr.Tab("History"):
        gr.HTML(
            '<div class="intro"><h1>Your past inspections</h1><p>Only inspections made from this '
            "browser are listed. They are kept on the app's server and may be cleared when it "
            "restarts. Images are not stored in the log.</p></div>",
            padding=False,
        )
        history = gr.Dataframe(
            headers=HISTORY_COLUMNS,
            column_widths=["20%", "22%", "10%", "24%", "12%", "12%"],
            interactive=False,
            wrap=True,
            show_label=False,
        )
    gr.HTML(FOOTER, padding=False)

    demo.load(new_visitor, visitor, visitor, api_visibility="private").then(
        history_rows, visitor, history, api_visibility="private"
    )
    demo.load(model_notice, None, notice, api_visibility="private")
    button.click(
        run_inspection,
        [upload, threshold, visitor],
        [marked, verdict, history],
        api_visibility="private",
    )

if __name__ == "__main__":
    demo.launch(
        theme=THEME,
        css_paths=CSS_PATH,
        max_file_size=MAX_BYTES,
        ssr_mode=False,
        run_history=False,
        footer_links=[],
    )
