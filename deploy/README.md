# Stock Picker — AWS Deployment (v1: main scanner only)

Mirrors the Tempest pattern: containerized jobs on Fargate, writing to the
existing `tempestdata-data542` bucket under a new `stock_picker/` prefix,
served to Power BI via the same CloudFront distribution.

## 1. Build and push the image

```bash
aws ecr create-repository --repository-name stock-picker --region <REGION>

aws ecr get-login-password --region <REGION> | \
  docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com

docker build -t stock-picker .
docker tag stock-picker:latest <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/stock-picker:latest
docker push <ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com/stock-picker:latest
```

## 2. IAM

- `ecsTaskExecutionRole` — standard ECS execution role (pull image, write logs).
  Reuse if you already have one from another Fargate task; otherwise it's the
  AWS-managed `AmazonECSTaskExecutionRolePolicy`.
- `stock-picker-task-role` — new role, trust policy for `ecs-tasks.amazonaws.com`,
  attach `task-role-policy.json` (scoped to `stock_picker/*` only — it cannot
  touch Tempest's data).

## 3. Register task definitions

```bash
aws ecs register-task-definition --cli-input-json file://task-def-universe-builder.json
aws ecs register-task-definition --cli-input-json file://task-def-daily-scanner.json
```

Replace `<ACCOUNT_ID>` and `<REGION>` in both JSON files first.

## 4. Networking

Fargate tasks need a subnet with internet egress (public subnet + public IP,
or private subnet + NAT gateway) since both jobs call out to yfinance and
NASDAQ Trader over HTTPS. If Tempest's Lambdas run in a VPC already, reuse
that VPC's public subnets; otherwise the default VPC's public subnets work
for a v1.

## 5. Schedule with EventBridge Scheduler

**Universe builder — weekly, Saturday morning UTC:**
```bash
aws scheduler create-schedule \
  --name stock-picker-universe-builder \
  --schedule-expression "cron(0 15 ? * SAT *)" \
  --flexible-time-window '{"Mode": "OFF"}' \
  --target '{
    "Arn": "arn:aws:ecs:<REGION>:<ACCOUNT_ID>:cluster/<CLUSTER_NAME>",
    "RoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/stock-picker-scheduler-role",
    "EcsParameters": {
      "TaskDefinitionArn": "arn:aws:ecs:<REGION>:<ACCOUNT_ID>:task-definition/stock-picker-universe-builder",
      "LaunchType": "FARGATE",
      "NetworkConfiguration": {
        "awsvpcConfiguration": {
          "Subnets": ["<SUBNET_ID>"],
          "SecurityGroups": ["<SG_ID>"],
          "AssignPublicIp": "ENABLED"
        }
      }
    }
  }'
```

**Daily scanner — weekdays, 21:30 UTC (~1.5 hrs after close in EDT, ~2.5 hrs in EST):**
```bash
aws scheduler create-schedule \
  --name stock-picker-daily-scanner \
  --schedule-expression "cron(30 21 ? * MON-FRI *)" \
  --flexible-time-window '{"Mode": "OFF"}' \
  --target '{ ... same shape, TaskDefinitionArn pointing at stock-picker-daily-scanner ... }'
```

A dedicated `stock-picker-scheduler-role` (trusted by `scheduler.amazonaws.com`,
permitted `ecs:RunTask` + `iam:PassRole` for the two task/execution roles) is
needed for EventBridge Scheduler to launch Fargate tasks — this is the one
piece of IAM plumbing that doesn't already exist from Tempest, since Tempest
triggers Lambdas directly rather than launching containers.

## 6. Verify

- Confirm `s3://tempestdata-data542/stock_picker/control/latest_universe.txt`
  and the top500 CSV exist after the first manual universe-builder run.
- Confirm `s3://tempestdata-data542/stock_picker/scans/history/daily_long_candidates_top500atr.csv`
  grows after the first scanner run.
- CloudFront: if the existing distribution's origin is the bucket root (as it
  is for Tempest), `stock_picker/` paths are already served — no distribution
  changes needed.

## Known limitation (documented, not solved in v1)

The daily scanner's schedule is a fixed UTC cron, so its offset from actual
market close drifts by an hour across the DST boundary (~1.5 hrs after close
in EDT, ~2.5 hrs in EST). Tempest solves this class of problem with
timezone-aware logic inside the Lambda; the same fix could be ported here
later if the drift matters in practice.
