#!/usr/bin/env bash
set -euo pipefail
IMAGE="registry.example.com/app:${TAG:?tag required}"
docker build -t "$IMAGE" .
docker push "$IMAGE"
kubectl set image deployment/app app="$IMAGE"
kubectl rollout status deployment/app --timeout=120s
