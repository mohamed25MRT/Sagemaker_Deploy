
import os, tarfile, shutil
model_tar = "/opt/ml/processing/model/model.tar.gz"
out_dir = "/opt/ml/processing/evaluation"
os.makedirs(out_dir, exist_ok=True)
with tarfile.open(model_tar, "r:gz") as tar:
    tar.extractall("/tmp/model")
shutil.copy("/tmp/model/evaluation.json", os.path.join(out_dir, "evaluation.json"))
print("Extracted evaluation.json successfully.")
