# Meridian Flow API Reference

## Authentication

Requests are authenticated with bearer tokens. Access tokens expire after 60 minutes and must be refreshed with the refresh endpoint.

## Rate limits

The Standard plan allows 600 requests per minute. The Enterprise plan allows 6,000 requests per minute. Exceeding the limit returns HTTP 429 with a Retry-After header.

## Pagination

List endpoints use cursor-based pagination. The maximum page size is 200 items.

## Webhooks

Webhook payloads are signed with HMAC-SHA256 in the X-Flow-Signature header. Failed deliveries are retried up to 5 times with exponential backoff.

## Error codes

Error code FLW-4031 indicates an expired token. Error code FLW-4290 indicates that the rate limit was exceeded. Error code FLW-5003 indicates an upstream timeout.

## Idempotency

Send an Idempotency-Key header on POST requests to make retries safe. Keys are remembered for 24 hours.

## Versioning

Each API version is supported for 18 months after its deprecation is announced.
