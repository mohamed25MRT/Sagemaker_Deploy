import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet, Join
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.pipeline_context import PipelineSession

# ---------------------------------------------------------
# 1. Session & Configuration
# ---------------------------------------------------------
region = "us-east-2"
boto_session = boto3.Session(aws_access_key_id="AKIAQNOQ5CLG2FGE7M4E",
    aws_secret_access_key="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", region_name = region)
sm_session = PipelineSession(boto_session=boto_session)
role = "arn:aws:iam::028892271309:role/service-role/AmazonSageMaker-ExecutionRole-20261229T204380"
bucket = sm_session.default_bucket()

model_package_group_name = "incident-ownership-lr-group"
instance_type = "ml.t3.large"  

# Pipeline Parameters (override these when testing a failed gate!)
model_artifact_uri = ParameterString(
    name="ModelArtifactUri",
    default_value=f"s3://{bucket}/ownership-lr/model/model.tar.gz",
)

f1_threshold = ParameterFloat(name="F1Threshold", default_value=0.70)



# ---------------------------------------------------------
# 3. Evaluation Extraction Step (Extracts evaluation.json from model.tar.gz)
# ---------------------------------------------------------


# Lightweight inline script to extract evaluation.json from the trained model artifact
extract_script = """
import os, tarfile, shutil
model_tar = "/opt/ml/processing/model/model.tar.gz"
out_dir = "/opt/ml/processing/evaluation"
os.makedirs(out_dir, exist_ok=True)
with tarfile.open(model_tar, "r:gz") as tar:
    tar.extractall("/tmp/model")
shutil.copy("/tmp/model/evaluation.json", os.path.join(out_dir, "evaluation.json"))
print("Extracted evaluation.json successfully.")
"""
with open("extract_eval.py", "w") as f:
    f.write(extract_script)

sklearn_processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type=instance_type,
    instance_count=1,
    sagemaker_session=sm_session,
)

evaluation_report = PropertyFile(
    name="EvaluationReport",
    output_name="evaluation",
    path="evaluation.json",
)

step_eval = ProcessingStep(
    name="ExtractEvaluationMetrics",
    processor=sklearn_processor,
    inputs=[
        ProcessingInput(
            source=model_artifact_uri,
            destination="/opt/ml/processing/model",
        )
    ],
    outputs=[
        ProcessingOutput(
            output_name="evaluation",
            source="/opt/ml/processing/evaluation",
        )
    ],
    code="extract_eval.py",
    property_files=[evaluation_report],
)

# ---------------------------------------------------------
# 4. Register Model Step (Starts as PendingManualApproval)
# ---------------------------------------------------------

sklearn_model = SKLearnModel(
    model_data=model_artifact_uri,
    role=role,
    entry_point="Script.py",
    framework_version="1.2-1",
    py_version="py3",
    sagemaker_session=sm_session,
)
model_metrics = ModelMetrics(
    model_statistics=MetricsSource(
        s3_uri=Join(
            on="/",
            values=[
                step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
                "evaluation.json"
            ]
        ),
        content_type="application/json",
    )
)

step_register = ModelStep(
    name="RegisterApprovedCandidate",
    step_args=sklearn_model.register(
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=[instance_type],
        transform_instances=["ml.m5.large"],
        model_package_group_name=model_package_group_name,
        approval_status="PendingManualApproval",
        model_metrics=model_metrics,
    ),
)
    

# ---------------------------------------------------------
# 5. Failure Step (Blocks registration if F1 < threshold)
# ---------------------------------------------------------
step_fail = FailStep(
    name="ModelFailedQualityGate",
    error_message="Model weighted F1 score did not meet the required deployment threshold.",
)

# ---------------------------------------------------------
# 6. Evaluation-Based Condition Gate
# ---------------------------------------------------------
cond_pass = ConditionGreaterThanOrEqualTo(
    left=JsonGet(
        step_name=step_eval.name,
        property_file=evaluation_report,
        json_path="metrics.f1_weighted.value",
    ),
    right=f1_threshold,
)

step_condition = ConditionStep(
    name="CheckF1QualityGate",
    conditions=[cond_pass],
    if_steps=[step_register],
    else_steps=[step_fail],
)

# ---------------------------------------------------------
# 7. Create & Execute Pipeline
# ---------------------------------------------------------
pipeline = Pipeline(
    name="incident-ownership-ml-pipeline",
    parameters=[model_artifact_uri, f1_threshold],
    steps=[step_eval, step_condition],
    sagemaker_session=sm_session,
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print(f"Started SageMaker Pipeline execution: {execution.arn}")
    print("Track progress in SageMaker Studio -> Pipelines -> incident-ownership-ml-pipeline")