"""Runs a SageMaker training job with the custom image, then writes the parameter
file that the CloudFormation deploy stage uses to create the endpoint.

All settings come from environment variables set by the pipeline (see
cloudformation/pipeline.yml):

    IMAGE_REPO_URI          ECR repository URI, without a tag
    IMAGE_TAG               image tag to train with (the Git commit ID)
    SAGEMAKER_ROLE_ARN      execution role for the training job and the model
    MODEL_BUCKET            S3 bucket for the model artefact
    TRAINING_INSTANCE_TYPE  optional, defaults to ml.m5.large
"""
import datetime
import json
import os
import sys
import time

import boto3

image_uri = "{}:{}".format(os.environ["IMAGE_REPO_URI"], os.environ["IMAGE_TAG"])
role_arn = os.environ["SAGEMAKER_ROLE_ARN"]
bucket = os.environ["MODEL_BUCKET"]
instance_type = os.environ.get("TRAINING_INSTANCE_TYPE", "ml.m5.large")

timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
job_name = "anomaly-detection-" + timestamp

sagemaker = boto3.client("sagemaker")

print("Starting training job {} with image {}".format(job_name, image_uri))
sagemaker.create_training_job(
    TrainingJobName=job_name,
    AlgorithmSpecification={"TrainingImage": image_uri, "TrainingInputMode": "File"},
    RoleArn=role_arn,
    OutputDataConfig={"S3OutputPath": "s3://{}/training-output".format(bucket)},
    ResourceConfig={"InstanceType": instance_type, "InstanceCount": 1, "VolumeSizeInGB": 5},
    StoppingCondition={"MaxRuntimeInSeconds": 900},
)

# Poll until the job finishes, printing each status change so it shows in the build log.
last_status = None
while True:
    job = sagemaker.describe_training_job(TrainingJobName=job_name)
    status = "{} / {}".format(job["TrainingJobStatus"], job["SecondaryStatus"])
    if status != last_status:
        print(status)
        last_status = status
    if job["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
        break
    time.sleep(15)

if job["TrainingJobStatus"] != "Completed":
    print("Training did not complete: {}".format(job.get("FailureReason", "no reason given")))
    sys.exit(1)

model_data_url = job["ModelArtifacts"]["S3ModelArtifacts"]
print("Model artefact is at " + model_data_url)

# Template configuration file for the CloudFormation deploy stage.
parameter_file_data = {
    "Parameters": {
        "ImageUri": image_uri,
        "ModelDataUrl": model_data_url,
        "ExecutionRoleArn": role_arn,
    }
}
print("Using this parameter file:")
print(json.dumps(parameter_file_data, indent=2))

with open("cloudformation_parameters.json", "w") as outfile:
    json.dump(parameter_file_data, outfile)
