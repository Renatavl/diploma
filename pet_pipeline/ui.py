import gradio as gr

from .pipeline import PetPipeline


TITLE = "PET pipeline: YOLO + multi-model attribute classification"


def build_demo(pipeline: PetPipeline) -> gr.Blocks:
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(
            "## PET pipeline: YOLO detection + volume estimation + multi-model 2-attribute classification\n"
                 )

        with gr.Row():
            inp = gr.Image(type="pil", label="Upload image")
            out_img = gr.Image(type="pil", label="Result (boxes + detected edge + overlay labels)")

        with gr.Row():
            yolo_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="YOLO confidence threshold")
            yolo_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="YOLO NMS IoU threshold")
            pad_ratio = gr.Slider(0.00, 0.50, value=0.10, step=0.01, label="BBox padding ratio")

        with gr.Row():
            fov_size_mm = gr.Number(
                value=pipeline.config.fov_size_mm,
                label="Square image size (mm)",
                precision=3,
            )
            small_volume_threshold = gr.Number(
                value=pipeline.config.volume_small_threshold,
                label="Small bottle if less than",
                precision=3,
            )
            medium_volume_threshold = gr.Number(
                value=pipeline.config.volume_medium_threshold,
                label="Medium bottle if less than",
                precision=3,
            )

        gr.Markdown("### Recycling suitability rules")
        with gr.Row():
            size_filter = gr.Radio(
                choices=["Any", "Small", "Medium", "Big"],
                value="Any",
                label="Size",
            )
            transparency_filter = gr.Radio(
                choices=["Any", "Transparent", "Non-Transparent"],
                value="Transparent",
                label="Transparency",
            )
            cap_filter = gr.Radio(
                choices=["Any", "No cap", "With cap"],
                value="No cap",
                label="Cap",
            )

        run_btn = gr.Button("Run")
        out_table = gr.Dataframe(
            label="Predictions table",
            interactive=False,
            wrap=True,
        )
        volume_details = gr.Dataframe(
            label="Volume results",
            interactive=False,
            wrap=True,
        )
        suitability_table = gr.Dataframe(
            label="Recycling suitability",
            interactive=False,
            wrap=True,
        )

        run_btn.click(
            fn=pipeline.run,
            inputs=[
                inp,
                yolo_conf,
                yolo_iou,
                pad_ratio,
                fov_size_mm,
                small_volume_threshold,
                medium_volume_threshold,
                size_filter,
                transparency_filter,
                cap_filter,
            ],
            outputs=[out_img, out_table, volume_details, suitability_table],
        )

    return demo
