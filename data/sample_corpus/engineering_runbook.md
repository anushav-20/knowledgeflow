# Engineering Incident and Deployment Runbook

## Severity levels

SEV1 is a full outage affecting all customers and must be acknowledged within 5 minutes. SEV2 is a major degradation of a core feature and must be acknowledged within 15 minutes. SEV3 is a minor issue with a workaround and must be acknowledged within 4 hours.

## On-call rotation

Engineers rotate on-call duty weekly. The handoff happens every Monday at 10:00 UTC.

## Deployment windows

Production deployments are allowed Monday to Thursday between 09:00 and 16:00 UTC. Friday deployments need approval from the VP of Engineering.

## Rollback criteria

Roll back a release if the error rate stays above 2% for 5 minutes after deployment. Rollbacks do not need approval.

## Postmortems

A blameless postmortem is published within 5 business days of every SEV1 or SEV2 incident. Each postmortem lists owners and due dates for follow-up actions.

## Database migrations

Schema migrations must be backwards compatible with the previous release. Destructive migrations are split across two releases.
