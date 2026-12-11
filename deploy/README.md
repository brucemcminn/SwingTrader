# Swing Trader: AWS deployment

Two jobs run as scheduled Fargate tasks on `swing-trader-cluster` in us-west-2. Both use one container image, `swing-trader`, and write to `s3://tempestdata-data542/swing_trader/`. CloudFront serves that prefix to Power BI, which refreshes weekdays at 5:00 PM Pacific.

| Job | Script | Schedule (UTC) | Output under `swing_trader/` |
| --- | --- | --- | --- |
| Universe builder | `atr_get_top_500.py` | Saturdays 15:00 | The 500 NASDAQ stocks with the highest ATR in `universe/raw/atr_top500_<date>.csv`, the full ranked list in `universe/raw/atr_universe_full_<date>.csv`, and `control/latest_universe.txt`, which points to the newest top 500 file |
| Daily scanner | `scan_daily_500atr_v3.py` | Weekdays 22:15 | Long setups from the current top 500, added to `scans/history/daily_long_candidates_top500atr.csv`, and the run date in `control/last_scan_date.txt` |

The symbol list comes from the NASDAQ file in the `rreichel3/US-Stock-Symbols` repo on GitHub. Prices come from yfinance.

## Files in this folder

- `task-def-universe-builder.json` and `task-def-daily-scanner.json`: the two task definitions. Replace `<ACCOUNT_ID>` before registering them.
- `task-role-policy.json`: the policy for the task role. It allows reading and writing under `swing_trader/` only.

## 1. Build and push the image

```bash
aws ecr get-login-password --region us-west-2 | \
  docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com

docker build -t swing-trader .
docker tag swing-trader:latest <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/swing-trader:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/swing-trader:latest
```

The image has no default command. Each task definition sets its own, so one image serves both jobs.

## 2. IAM roles

- `ecsTaskExecutionRole`: the standard ECS execution role. It pulls the image and writes logs.
- `swing-trader-task-role`: trusted by `ecs-tasks.amazonaws.com`, with `task-role-policy.json` attached.
- `swing-trader-scheduler-role`: trusted by `scheduler.amazonaws.com`. It needs `ecs:RunTask` on the two task definitions and `iam:PassRole` for the two roles above.

## 3. Register the task definitions

```bash
aws ecs register-task-definition --cli-input-json file://task-def-universe-builder.json
aws ecs register-task-definition --cli-input-json file://task-def-daily-scanner.json
```

## 4. Networking

Both jobs call yfinance and GitHub over HTTPS, so the tasks need a subnet with internet access: a public subnet with a public IP, or a private subnet behind a NAT gateway.

## 5. Schedules

The schedules are in EventBridge Scheduler.

| Schedule | Cron expression |
| --- | --- |
| `swing-trader-universe-builder` | `cron(0 15 ? * SAT *)` |
| `swing-trader-daily-scanner` | `cron(15 22 ? * MON-FRI *)` |

Example target for the universe builder. The scanner's is the same with its own task definition.

```json
{
  "Arn": "arn:aws:ecs:us-west-2:<ACCOUNT_ID>:cluster/swing-trader-cluster",
  "RoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/swing-trader-scheduler-role",
  "EcsParameters": {
    "TaskDefinitionArn": "arn:aws:ecs:us-west-2:<ACCOUNT_ID>:task-definition/swing-trader-universe-builder",
    "LaunchType": "FARGATE",
    "NetworkConfiguration": {
      "awsvpcConfiguration": {
        "Subnets": ["<SUBNET_ID>"],
        "SecurityGroups": ["<SG_ID>"],
        "AssignPublicIp": "ENABLED"
      }
    }
  }
}
```

The scanner's time is fixed in UTC, so it runs at 6:15 PM Eastern during daylight time and 5:15 PM Eastern during standard time. Both are after the 4:00 PM close.

## 6. Checking a run

- After the universe builder, `control/latest_universe.txt` points to a new `atr_top500` file.
- After the scanner, `control/last_scan_date.txt` shows that day's date and the history file has new rows.
- Logs are in the CloudWatch log groups `/ecs/swing-trader-universe-builder` and `/ecs/swing-trader-daily-scanner`.

## Not set up yet

- No alarm fires when either job fails.
