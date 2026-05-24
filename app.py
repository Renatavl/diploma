from pet_pipeline.config import DEFAULT_CONFIG
from pet_pipeline.pipeline import PetPipeline
from pet_pipeline.ui import build_demo


def main() -> None:
    pipeline = PetPipeline(DEFAULT_CONFIG)
    demo = build_demo(pipeline)
    demo.launch(
        server_name=DEFAULT_CONFIG.server_name,
        server_port=DEFAULT_CONFIG.server_port,
        show_error=True,
    )


if __name__ == "__main__":
    main()
