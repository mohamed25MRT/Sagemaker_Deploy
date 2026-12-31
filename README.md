# IT Incident Ownership Routing & Safe AI Triage

An end-to-end cloud ML and Generative AI prototype built on **Amazon SageMaker AI**, **GitHub Actions**, and **Amazon Bedrock** (`us-east-2`). The solution automates IT incident triage in two stages:

1. **Custom ML Model (SageMaker AI):** Predicts the incident `Ownership` team from `Short_Desc` using a scikit-learn `Pipeline` (`TfidfVectorizer` + `LogisticRegression`) with a quality gate, Model Registry approval workflow, CI/CD deployment, and rollback strategy.
2. **Managed Foundation Model (Amazon Bedrock):** Enriches the prediction with a structured JSON triage summary (`summary`, `severity`, `recommended_action`) protected by pre-invocation PII redaction, strict output validation, unsafe-content blocking, and graceful fallback handling.

---

## Architecture Overview
```text
Incoming Incident (Short_Desc)
        │
        ▼
┌──────────────────────────────┐
│  1. PII Redaction Layer      │  Masks emails, phone numbers, SSNs,
│     (redact_pii)             │  IPv4 addresses, and credentials
└──────────────┬───────────────┘
               │ Sanitized text
               ▼
┌──────────────────────────────┐
│  2. Custom ML Inference      │  Amazon SageMaker Serverless Endpoint
│     (incident-ownership-     │  (SigV4-authenticated via boto3)
│      prod-endpoint)          │  → Returns predicted Ownership + probs
└──────────────┬───────────────┘
               │ Sanitized text + Predicted Ownership
               ▼
┌──────────────────────────────┐
│  3. Managed FM Invocation    │  Amazon Bedrock (amazon.nova-micro-v1:0)
│     (converse API)           │  With timeouts, retries & Guardrail hook
└──────────────┬───────────────┘
               │ Raw FM response
               ▼
┌──────────────────────────────┐
│  4. Schema & Safety Gate     │  Enforces JSON keys/enum, blocks unsafe
│     (validate_fm_output)     │  commands, checks for leaked PII
└──────────────┬───────────────┘
       ┌───────┴───────┐
       ▼               ▼
  Safe JSON        Degraded Fallback
  Output           (No crash / safe routing)


##Repositiory Structure:
.
├── .github/
│   └── workflows/
│       └── deploy.yml          # Separate GitHub Actions CI/CD workflow (AWS OIDC)
├── ci_cd/
│   └── deploy_endpoint.py      # Deploys latest Approved model to Serverless endpoint
├── script.py                   # Training script & SageMaker inference hooks (model_fn, input_fn, predict_fn, output_fn)
├── pipeline.py                 # SageMaker Pipeline with f1_weighted quality gate & Model Registry registration
├── fm_integration.py           # End-to-end Bedrock FM integration, PII redaction, validation & fallback
└── README.md


## Running Locally - Prerequisites
Python 3.11+ with boto3 installed

AWS CLI configured with credentials for us-east-2 and permissions for sagemaker:InvokeEndpoint and bedrock:InvokeModel

Access enabled for amazon.nova-micro-v1:0 in the Amazon Bedrock console (us-east-2)

