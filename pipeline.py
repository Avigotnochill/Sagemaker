import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput

session = sagemaker.session.Session()
role = sagemaker.get_execution_role()
region = session.boto_region_name
bucket = "crm-reco-poc-aradhya"

image_uri = sagemaker.image_uris.retrieve(
    framework="sklearn",
    region=region,
    version="1.2-1"
)

processor = ScriptProcessor(
    image_uri=image_uri,
    command=["python3"],
    role=role,
    instance_type="ml.t3.medium",
    instance_count=1
)

# -----------------------
# Step 1: Feature Engineering
# -----------------------

feature_step = ProcessingStep(
    name="FeatureEngineering",
    processor=processor,
    inputs=[
        ProcessingInput(
            source=f"s3://{bucket}/raw/christmas_crm.csv",
            destination="/opt/ml/processing/input"
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"s3://{bucket}/processed"
        )
    ],
    code="scripts/feature_engineering.py"
)

# -----------------------
# Step 2: Train Model
# -----------------------

train_step = ProcessingStep(
    name="TrainModel",
    processor=processor,
    inputs=[
        ProcessingInput(
            source=f"s3://{bucket}/processed/rfm.csv",
            destination="/opt/ml/processing/input"
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"s3://{bucket}/model"
        )
    ],
    code="scripts/train_model.py",
    depends_on=["FeatureEngineering"]
)

# -----------------------
# Step 3: Batch Inference
# -----------------------

inference_step = ProcessingStep(
    name="BatchInference",
    processor=processor,
    inputs=[
        ProcessingInput(
            source=f"s3://{bucket}/raw/christmas_crm.csv",
            destination="/opt/ml/processing/input/raw"
        ),
        ProcessingInput(
            source=f"s3://{bucket}/processed/rfm.csv",
            destination="/opt/ml/processing/input/features"
        ),
        ProcessingInput(
            source=f"s3://{bucket}/model/model.pkl",
            destination="/opt/ml/processing/input/model"
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"s3://{bucket}/output"
        )
    ],
    code="scripts/batch_inference.py",
    depends_on=["TrainModel"]
)

pipeline = Pipeline(
    name="crm-production-mlops-pipeline-safe",
    steps=[feature_step, train_step, inference_step],
    sagemaker_session=session
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print("Pipeline started:", execution.arn)
