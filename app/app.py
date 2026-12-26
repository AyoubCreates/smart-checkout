"""Smart Checkout demo: photograph a tray, get an itemised bill.

Run locally:  python app/app.py
Weights:      app/weights/best.pt, downloaded from the GitHub release on first run
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

from checkout import Detection, build_receipt, load_menu

WEIGHTS = Path(os.environ.get("SMART_CHECKOUT_WEIGHTS", Path(__file__).with_name("weights") / "best.pt"))
WEIGHTS_URL = os.environ.get(
    "SMART_CHECKOUT_WEIGHTS_URL",
    "https://github.com/AyoubCreates/smart-checkout/releases/download/v1.0/gfsd_yolov8s_sgd.pt",
)

if not WEIGHTS.exists():
    print(f"Downloading weights from {WEIGHTS_URL}")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS)

model = YOLO(str(WEIGHTS))
menu = load_menu()
missing = sorted(set(model.names.values()) - set(menu))
if missing:
    print(f"Warning: {len(missing)} model classes have no price: {missing[:5]}")


try:
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        """ZeroGPU Spaces need one GPU function at startup. It is never called:
        inference runs on the CPU (about 0.2 s per photo), so visitors never hit a GPU quota."""
except ImportError:
    pass

# CPU by default: about 0.2 s per photo, and no GPU quota on the hosted demo.
DEVICE = os.environ.get("SMART_CHECKOUT_DEVICE", "cpu")

def checkout(image, confidence: float, review_below: float, mode: str = "Per portion"):
    if image is None:
        return None, [], "Upload a photo of a tray or a plate."

    bgr = image[:, :, ::-1]  # Gradio gives RGB; Ultralytics expects BGR for NumPy arrays
    result = model.predict(bgr, conf=confidence, iou=0.5, imgsz=640, device=DEVICE, verbose=False)[0]
    detections = [
        Detection(label=model.names[int(c)], confidence=float(p))
        for c, p in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())
    ]
    receipt = build_receipt(detections, menu, review_below=review_below, per_piece=(mode == "Per piece"))

    annotated = result.plot(line_width=2)[:, :, ::-1]  # BGR to RGB
    rows = [
        [line.item, line.quantity, line.pieces, f"{line.unit_price:.2f}", f"{line.subtotal:.2f}",
         f"{line.lowest_confidence:.2f}", "check" if line.needs_review else ""]
        for line in receipt.lines
    ]
    speed = result.speed["inference"]
    summary = f"**Total: EUR {receipt.total:.2f}**  ·  {len(detections)} pieces detected in {speed:.0f} ms"
    if receipt.needs_review:
        summary += "\n\nSome items are uncertain. A staff member would confirm them before payment."
    if receipt.unpriced:
        summary += f"\n\nNot on the menu (not charged): {', '.join(receipt.unpriced)}"
    if not detections:
        summary = "No food recognised. Try a closer photo taken from above, or lower the confidence."
    return annotated, rows, summary


with gr.Blocks(title="Smart Checkout demo") as demo:
    gr.Markdown(
        "# Smart Checkout demo\n"
        "Photograph a tray from above. A YOLOv8s model trained on 241 food classes finds each item "
        "and builds the bill. Prices are demo values. Best on dishes like those in the training data "
        "(Central Asian and international canteen food)."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="numpy", label="Tray photo")
            confidence = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Detection confidence")
            review = gr.Slider(0.3, 0.9, value=0.5, step=0.05, label="Ask staff to check items below")
            mode = gr.Radio(["Per portion", "Per piece"], value="Per portion", label="Billing",
                            info="Per portion bills each item once per tray; per piece bills every detected piece.")
            run = gr.Button("Scan tray", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Detected items")
            bill = gr.Dataframe(
                headers=["Item", "Qty billed", "Pieces seen", "Unit EUR", "Subtotal EUR", "Confidence", "Review"],
                label="Bill", interactive=False,
            )
            summary = gr.Markdown()
    examples = [str(p) for p in sorted(Path(__file__).parent.glob("tray_*.jpg"))]
    if examples:
        gr.Examples(examples=examples, inputs=image_in, label="Try a canteen plate (Nutrition5k test photos, never seen in training)")
    run.click(checkout, [image_in, confidence, review, mode], [image_out, bill, summary])

if __name__ == "__main__":
    demo.launch()
