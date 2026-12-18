import sys
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DIR = PROJECT_ROOT / "models"

# Load saved pipelines
eta_pipeline = joblib.load(
    MODEL_DIR / "eta_pipeline.joblib"
)

cancel_pipeline = joblib.load(
    MODEL_DIR / "cancel_pipeline.joblib"
)


def inspect_pipeline(name, pipeline):

    print(f"\n{'=' * 50}")
    print(f"{name} PIPELINE")
    print(f"{'=' * 50}")

    def inspect_steps(current_pipeline, level=0):

        for step_name, transformer in current_pipeline.steps:

            indent = "  " * level

            print(
                f"{indent}{step_name} -> "
                f"{type(transformer).__name__}"
            )

            if hasattr(transformer, "steps"):
                inspect_steps(transformer, level + 1)

            elif hasattr(transformer, "func"):
                print(
                    f"{indent}  Function:",
                    getattr(
                        transformer.func,
                        "__name__",
                        str(transformer.func)
                    )
                )

                print(
                    f"{indent}  Arguments:",
                    transformer.kw_args
                )

    inspect_steps(pipeline)

    print(
        "\nFinal estimator:",
        type(pipeline.steps[-1][1]).__name__
    )

inspect_pipeline("ETA", eta_pipeline)

inspect_pipeline("CANCELLATION", cancel_pipeline)
