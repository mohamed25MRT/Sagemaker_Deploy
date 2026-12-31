import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

boto_session = boto3.Session(region_name="us-east-2")
sagemaker_session = sagemaker.Session(boto_session=boto_session)

# ---------------------------------------------------------
# 1. Session & Configuration
# ---------------------------------------------------------
sm_session = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = sm_session.default_bucket()

model_package_group_name = "incident-ownership-lr-group"
instance_type = "ml.m5.xlarge"  # Change to ml.m5.xlarge or ml.c5.large if quota requires

# Pipeline Parameters (override these when testing a failed gate!)
input_data_uri = ParameterString(
    name="InputDataUri",
    default_value=f"s3://{bucket}/ownership-lr/data/my_data.csv",
)
text_col = ParameterString(name="TextCol", default_value="Short Description")
target_col = ParameterString(name="TargetCol", default_value="Ownership")
f1_threshold = ParameterFloat(name="F1Threshold", default_value=0.70)

# ---------------------------------------------------------
# 2. Training Step (Uses your existing script.py)
# ---------------------------------------------------------
sklearn_estimator = SKLearn(
    entry_point="script.py",
    framework_version="1.2-1",
    py_version="py3",
    role=role,
    instance_type=instance_type,
    instance_count=1,
    hyperparameters={
        "C": 1.0,
        "max-iter": 1000,
        "text-col": text_col,
        "target-col": target_col,
        "output-dir": "/opt/ml/model",  # Saves evaluation.json alongside model.joblib
    },
    sagemaker_session=sm_session,
)

step_train = TrainingStep(
    name="TrainIncidentOwnershipModel",
    estimator=sklearn_estimator,
    inputs={
        "train": TrainingInput(
            s3_data=input_data_uri,
            content_type="text/csv",
        )
    },
)

# ---------------------------------------------------------
# 3. Evaluation Extraction Step (Extracts evaluation.json from model.tar.gz)
# ---------------------------------------------------------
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

step_eval = ProcessingStep(
    name="ExtractEvaluationMetrics",
    processor=sklearn_processor,
    inputs=[
        ProcessingInput(
            source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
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
model_metrics = ModelMetrics(
    model_statistics=MetricsSource(
        s3_uri=f"{step_eval.arguments['ProcessingOutputConfig']['Outputs'][0]['S3Output']['S3Uri']}/evaluation.json",
        content_type="application/json",
    )
)

step_register = RegisterModel(
    name="RegisterApprovedCandidate",
    estimator=sklearn_estimator,
    model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["application/json"],
    response_types=["application/json"],
    inference_instances=[instance_type],
    transform_instances=[instance_type],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval",
    model_metrics=model_metrics,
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
    parameters=[input_data_uri, text_col, target_col, f1_threshold],
    steps=[step_train, step_eval, step_condition],
    sagemaker_session=sm_session,
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print(f"Started SageMaker Pipeline execution: {execution.arn}")
    print("Track progress in SageMaker Studio -> Pipelines -> incident-ownership-ml-pipeline")