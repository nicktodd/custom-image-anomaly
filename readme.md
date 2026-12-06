# MLOps demo: custom SageMaker image pipeline

A demonstration pipeline for MLOps courses. It builds a custom Docker image for SageMaker, trains a model with it, and deploys the model to a serverless endpoint, using CodePipeline, CodeBuild and CloudFormation.

The algorithm is an anomaly detector adapted from this SageMaker example: https://github.com/maxbren/aws-custom-docker-model-deploy-front-end

## What the pipeline does

| Stage | Service | What happens |
|---|---|---|
| Source | CodeConnections (GitHub) | A push to the branch starts the pipeline. |
| BuildImage | CodeBuild, ECR | Builds the image from `docker/`, smoke tests it, and pushes it to ECR tagged with the commit ID. Defined in `buildspec.yml`. |
| TrainModel | CodeBuild, SageMaker | `create-model.py` runs a training job with that image and writes `cloudformation_parameters.json`. Defined in `buildspec-model.yml`. |
| Approve | CloudFormation, manual approval | Creates a change set for the endpoint stack, then waits for someone to approve it. |
| Deploy | CloudFormation | Executes the change set from `cloudformation/deploy-model.yml`. |

Things worth pointing out in a demo:

- The image is tagged with the Git commit ID, so the image, the training job and the deployed model all trace back to one commit.
- SageMaker starts the container with `docker run <image> train` for training and `docker run <image> serve` for inference. Both programs are in `docker/anomaly_model/`.
- The `train` program only writes a placeholder model file, because this algorithm does its work at inference time. SageMaker still needs a model artefact to deploy.
- The approver reviews a CloudFormation change set, so they see exactly what the deployment will replace.
- Each run creates a new Model and EndpointConfig, and SageMaker moves the endpoint over to them without downtime.

## Setting it up

You need the AWS CLI and permission to create IAM roles in the account.

1. Create a connection to GitHub. In the console, go to **Developer Tools > Settings > Connections**, create a GitHub connection, and complete the authorisation. Copy its ARN.

2. Deploy the pipeline stack in the same region as the connection:

   ```
   aws cloudformation deploy --template-file cloudformation/pipeline.yml --stack-name anomaly-mlops-demo --capabilities CAPABILITY_IAM --parameter-overrides ConnectionArn=<connection ARN>
   ```

   The stack creates the pipeline, both CodeBuild projects, the ECR repository, two S3 buckets and all the IAM roles. Other parameters (repository, branch, training instance type) have defaults; see the top of `cloudformation/pipeline.yml`.

3. The pipeline starts by itself once the stack is created. Approve the change set in the **Approve** stage to let the deployment through.

If the training job fails with a `ResourceLimitExceeded` error, the account has no quota for the training instance type. Request an increase in Service Quotas, or redeploy with a different `TrainingInstanceType`.

## Calling the endpoint

```
aws sagemaker-runtime invoke-endpoint --endpoint-name anomaly-detection --content-type application/json --body fileb://test/sample-request.json result.csv
```

`result.csv` lists the row numbers of the anomalies, counting from zero. For the sample request it contains `20`, the row with the spike. The first call after a quiet period takes longer while the serverless endpoint starts.

## Costs

The endpoint is serverless, so it costs nothing while idle. The idle pipeline, the CodeBuild projects, the stored image and the S3 objects cost very little. Each pipeline run uses a few minutes of CodeBuild time and a short training job.

## Removing it

Delete the endpoint stack first. It was created with a role that belongs to the pipeline stack, so it cannot be deleted once that role is gone.

```
aws cloudformation delete-stack --stack-name anomaly-detection-endpoint
aws cloudformation wait stack-delete-complete --stack-name anomaly-detection-endpoint
```

Then empty the two buckets (their names are in the pipeline stack's outputs) and delete the pipeline stack:

```
aws s3 rm s3://<ArtifactBucketName> --recursive
aws s3 rm s3://<ModelBucketName> --recursive
aws cloudformation delete-stack --stack-name anomaly-mlops-demo
```
