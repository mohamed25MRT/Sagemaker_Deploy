import json
import boto3
region = "us-east-2"

# 1. Authenticate using your AWS credentials (same region as your endpoint)
boto_session = boto3.Session(aws_access_key_id="AKIAQNOQ5CLG2FGE7M4E",
    aws_secret_access_key="pBmbQOJwgyxeO/PiFep/mr25Igdl/SXMqrT/hDfG", region_name = region)  

region_name="us-east-2"
runtime = boto_session.client("sagemaker-runtime")

# 2. Sample payload (key MUST match the exact text_col name from script.py)
sample_payload = {
    "Short_Desc": "VPN connection keeps dropping for remote users after Windows Upgrade"
}

# 3. Invoke the endpoint
response = runtime.invoke_endpoint(
    EndpointName="incident-ownership-prod-endpoint",
    ContentType="application/json",
    Accept="application/json",
    Body=json.dumps(sample_payload),
)

# 4. Read and print the prediction
result = json.loads(response["Body"].read().decode("utf-8"))
print("Response:", json.dumps(result, indent=2))