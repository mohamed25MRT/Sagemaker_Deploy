# Upload model.tar.gz to S3
s3_model_uri = sm_session.upload_data(
    path="model.tar.gz",
    bucket=bucket,
    key_prefix="ownership-lr/model",
)
print("Uploaded model artifact to:", s3_model_uri)