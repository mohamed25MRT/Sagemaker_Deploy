import os
import time
import boto3

REGION = "us-east-2" 
GROUP_NAME = "incident-ownership-lr-group"
ENDPOINT_NAME = "incident-ownership-prod-endpoint"
ROLE_ARN = role = "arn:aws:iam::028892271309:role/service-role/AmazonSageMaker-ExecutionRole-20261229T204380"
boto_session = boto3.Session(
    aws_access_key_id="AKIAQNOQ5CLG2FGE7M4E",
    aws_secret_access_key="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", 
    region_name = REGION
    )

sm = boto_session.client("sagemaker")
runtime = boto_session.client("sagemaker-runtime")

# 1. Fetch the Recent Approved model package
resp = sm.list_model_packages(
    ModelPackageGroupName=GROUP_NAME,
    ModelApprovalStatus="Approved",
    SortBy="CreationTime",
    SortOrder="Descending",
    MaxResults=1,
)

packages = resp.get("ModelPackageSummaryList", [])
if not packages:
    raise RuntimeError(f"No Approved model packages found in group '{GROUP_NAME}'.")

model_package_arn = packages[0]["ModelPackageArn"]
version = packages[0]["ModelPackageVersion"]
print(f"Found Approved model v{version}: {model_package_arn}")

ts = int(time.time())
model_name = f"incident-ownership-v{version}-{ts}"
config_name = f"incident-ownership-cfg-v{version}-{ts}"

# 2. Create SageMaker Model from the Approved Model package
sm.create_model(
    ModelName=model_name,
    PrimaryContainer={"ModelPackageName": model_package_arn},
    ExecutionRoleArn=ROLE_ARN,
)

# 3. Create Endpoint Config (Serverless Inference
sm.create_endpoint_config(
    EndpointConfigName=config_name,
    ProductionVariants=[
        {
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "ServerlessConfig": {
                "MemorySizeInMB": 2048,
                "MaxConcurrency": 2,
            },
        }
    ],
)

# 4. Update Endpoint (Serverless)
try:
    sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
    print(f"Updating existing endpoint '{ENDPOINT_NAME}' with config '{config_name}'...")
    sm.update_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=config_name)
except sm.exceptions.ClientError as e:
    if "Could not find endpoint" in str(e):
        print(f"Creating new endpoint '{ENDPOINT_NAME}'...")
        sm.create_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=config_name)
    else:
        raise

# 5. Wait until the endpoint is InService
waiter = sm.get_waiter("endpoint_in_service")
print("Waiting for endpoint to become InService (usually 2–4 minutes)...")
waiter.wait(EndpointName=ENDPOINT_NAME)
print(f"Endpoint '{ENDPOINT_NAME}' is now InService!")