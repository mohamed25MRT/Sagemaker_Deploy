import json
import re
import time
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, BotoCoreError

REGION = "us-east-2"
SAGEMAKER_ENDPOINT = "incident-ownership-prod-endpoint"
BEDROCK_MODEL_ID = "amazon.nova-micro-v1:0"
ALLOWED_SEVERITIES = {"Low", "Medium", "High", "Critical"}

boto_session = boto3.Session(aws_access_key_id="AKIAQNOQ5CLG2FGE7M4E",
    aws_secret_access_key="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", region_name = REGION )
role = "arn:aws:iam::028892271309:role/service-role/AmazonSageMaker-ExecutionRole-20261229T204380"

# ---------------------------------------------------------------------------
# 1. PROTECT SENSITIVE INFORMATION (Pre-invocation PII Redaction)
# ---------------------------------------------------------------------------
PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "PHONE": r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "IPV4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "CREDENTIAL": r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*\S+",
}
def redact_pii(text: str) -> tuple[str, list[str]]:
    """Masks sensitive fields before any text leaves the app for the FM."""
    sanitized = text
    redacted_types = []
    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, sanitized):
            redacted_types.append(label)
            sanitized = re.sub(pattern, f"[REDACTED_{label}]", sanitized)
    return sanitized, redacted_types

#MANAGED FM INVOCATION WITH SAFE FAILURE HANDLING
# ---------------------------------------------------------------------------
def call_foundation_model(sanitized_desc: str, predicted_owner: str) -> dict:
    """Invokes Amazon Bedrock with timeouts, retries, and graceful fallback."""
    config = Config(
        region_name=REGION,
        connect_timeout=5,
        read_timeout=10,
        retries={"max_attempts": 2, "mode": "standard"},
    )
    bedrock = boto_session.client("bedrock-runtime", config=config)

    prompt = (
        "You are an IT incident triage assistant. "
        "Respond ONLY with a valid JSON object containing exactly three keys: "
        '"summary" (1 sentence), '
        '"severity" (one of: Low, Medium, High, Critical), and '
        '"recommended_action" (1 safe, read-only diagnostic step).\n\n'
        f"Incident Description: {sanitized_desc}\n"
        f"Predicted Ownership Team: {predicted_owner}"
    )

    try:
        response = bedrock.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 200, "temperature": 0.1},
            # Optional: If you create a Bedrock Guardrail in the console, uncomment:
            # guardrailConfig={"guardrailIdentifier": "YOUR_GUARDRAIL_ID", "guardrailVersion": "1"}
        )

        # Check if Bedrock stopped generation due to a guardrail intervention
        stop_reason = response.get("stopReason")
        if stop_reason == "guardrail_intervened":
            raise ValueError("Bedrock Guardrail blocked the request or response.")

        raw_text = response["output"]["message"]["content"][0]["text"]
        validated = validate_fm_output(raw_text)
        return {"status": "ok", "source": "bedrock", "triage": validated}

    except (ClientError, BotoCoreError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        # Graceful degradation: log internally and return a safe fallback
        print(f"[FALLBACK TRIGGERED] FM unavailable or output rejected: {exc}")
        return {
            "status": "degraded",
            "source": "fallback",
            "triage": {
                "summary": "Automated triage summary unavailable; route using predicted ownership.",
                "severity": "Medium",
                "recommended_action": f"Assign manually to {predicted_owner} for standard review.",
            },
        }

#    END-TO-END WORKFLOW (SageMaker Ownership + Bedrock FM Triage)
# ---------------------------------------------------------------------------
def process_incident(short_desc: str) -> dict:
    # Step A: Redact sensitive data before sending to ANY external model
    sanitized_desc, redacted_fields = redact_pii(short_desc)

    # Step B: Get Ownership prediction from your deployed SageMaker endpoint
    try:
        sm_runtime = boto_session.client("sagemaker-runtime", region_name=REGION)
        sm_resp = sm_runtime.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT,
            ContentType="application/json",
            Body=json.dumps({"Short_Desc": sanitized_desc}),
        )
        sm_body = json.loads(sm_resp["Body"].read().decode("utf-8"))
        predicted_owner = sm_body["predictions"][0]
    except Exception as exc:
        print(f"[FALLBACK TRIGGERED] SageMaker endpoint error: {exc}")
        predicted_owner = "Service Desk (Fallback)"

    # Step C: Enrich with Amazon Bedrock Foundation Model
    fm_result = call_foundation_model(sanitized_desc, predicted_owner)

    return {
        "redacted_fields": redacted_fields,
        "sanitized_input": sanitized_desc,
        "predicted_ownership": predicted_owner,
        "fm_result": fm_result,
    }


if __name__ == "__main__":
    sample_incident = (
        "VPN keeps dropping for user jane.doe@company.com "
        "from IP 192.168.10.45 with phone 555-019-2834. "
        "Temp password=Summer2026! Please assist."
    )
    print("=== END-TO-END RUN ===")
    output = process_incident(sample_incident)
    print(json.dumps(output, indent=2))