#!/usr/bin/env bash
# Google Cloud setup for the Football RAG backend. Run it in Cloud Shell, from the repo root:
#
#   bash deploy/gcp/setup.sh              set everything up (safe to run again)
#   bash deploy/gcp/setup.sh close        make the API private now: stops all traffic and spending
#   bash deploy/gcp/setup.sh open         make the API public again
#   bash deploy/gcp/setup.sh anthropic    store (or replace) the Claude API key
#   bash deploy/gcp/setup.sh test-kill-switch   pretend the budget ran out; the API should go private
#
# What "everything" is:
#   - Artifact Registry for the Docker image, keeping only the 2 newest images
#   - Secret Manager for the Qdrant (and later Claude) keys; only the server can read them
#   - A server identity that can read those secrets and nothing else
#   - GitHub deploy access without any stored key (Workload Identity Federation, main branch only)
#   - The Cloud Run service: public, at most 1 instance
#   - A $BUDGET_USD monthly budget with email alerts at 10%, 50% and 100%
#   - A kill switch: at 100% of the budget a function makes the API private automatically
set -euo pipefail

REGION="${REGION:-us-central1}"
SERVICE="football-rag-api"
REPO="football-rag"
GITHUB_REPO="${GITHUB_REPO:-Aayush0003/football-rag}"
BUDGET_USD="${BUDGET_USD:-10}"
TOPIC="budget-alerts"
FUNCTION="budget-kill-switch"

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [ -z "$PROJECT_ID" ]; then
  echo "No project selected. Run: gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi
gcloud config set project "$PROJECT_ID" >/dev/null 2>&1
gcloud config set run/region "$REGION" >/dev/null 2>&1

sa() { echo "$1@$PROJECT_ID.iam.gserviceaccount.com"; }
RUNTIME_SA=$(sa football-rag-runtime)
DEPLOY_SA=$(sa github-deployer)
KILL_SA=$(sa budget-kill-switch)
BUILD_SA=$(sa function-builder)

say() { printf '\n==> %s\n' "$*"; }

ensure_sa() {
  gcloud iam service-accounts describe "$(sa "$1")" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$1" --display-name="$2" >/dev/null
}

# Reads a value without showing it, stores it as a new secret version, deletes older versions.
put_secret() {
  local name=$1 prompt=$2 value
  read -r -s -p "$prompt (input hidden): " value
  echo
  if [ -z "$value" ]; then
    echo "Nothing entered; $name not changed."
    return 1
  fi
  if gcloud secrets describe "$name" >/dev/null 2>&1; then
    printf '%s' "$value" | gcloud secrets versions add "$name" --data-file=- >/dev/null
  else
    printf '%s' "$value" | gcloud secrets create "$name" --replication-policy=automatic --data-file=- >/dev/null
  fi
  gcloud secrets versions list "$name" --filter="state:ENABLED" --sort-by="~createTime" --format="value(name)" |
    tail -n +2 | while read -r old; do
      gcloud secrets versions destroy "$old" --secret="$name" --quiet >/dev/null
    done
  gcloud secrets add-iam-policy-binding "$name" --member="serviceAccount:$RUNTIME_SA" \
    --role=roles/secretmanager.secretAccessor >/dev/null
  echo "Saved $name."
}

set_public() {
  if [ "$1" = on ]; then
    gcloud run services add-iam-policy-binding "$SERVICE" --region="$REGION" \
      --member=allUsers --role=roles/run.invoker >/dev/null
    echo "The API is public."
  else
    gcloud run services remove-iam-policy-binding "$SERVICE" --region="$REGION" \
      --member=allUsers --role=roles/run.invoker >/dev/null 2>&1 || true
    echo "The API is private: requests are refused and cost nothing."
  fi
}

case "${1:-all}" in
  close) set_public off; exit 0 ;;
  open) set_public on; exit 0 ;;
  anthropic)
    put_secret anthropic-api-key "Claude API key"
    echo "Now set the GitHub repo variable ANTHROPIC_ENABLED=true and re-run the 'Deploy backend' workflow."
    exit 0 ;;
  test-kill-switch)
    msg=$(printf '{"costAmount": %s, "budgetAmount": %s}' "$BUDGET_USD" "$BUDGET_USD")
    gcloud pubsub topics publish "$TOPIC" --message="$msg" >/dev/null
    echo "Sent a fake 'budget used up' message. Within a minute the API should be private:"
    echo "  gcloud run services get-iam-policy $SERVICE --region $REGION   (no allUsers = private)"
    echo "Then make it public again with: bash deploy/gcp/setup.sh open"
    exit 0 ;;
  all) ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac

say "Project $PROJECT_ID, region $REGION"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
BILLING=$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingAccountName)' | sed 's#billingAccounts/##')
if [ -z "$BILLING" ]; then
  echo "This project has no billing account. Link one in the console (Billing), then run this again."
  exit 1
fi

say "Turning on the Google Cloud services this uses"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com billingbudgets.googleapis.com \
  pubsub.googleapis.com cloudfunctions.googleapis.com cloudbuild.googleapis.com eventarc.googleapis.com

say "Image registry (keeps only the 2 newest images)"
gcloud artifacts repositories describe "$REPO" --location="$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" \
    --description="Football RAG backend images" >/dev/null
policy=$(mktemp)
cat >"$policy" <<'JSON'
[
  {"name": "keep-2-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}},
  {"name": "delete-older", "action": {"type": "Delete"}, "condition": {"tagState": "any", "olderThan": "1d"}}
]
JSON
gcloud artifacts repositories set-cleanup-policies "$REPO" --location="$REGION" --policy="$policy" --no-dry-run >/dev/null
rm -f "$policy"

say "Service identities (each can only do its own job)"
ensure_sa football-rag-runtime "Football RAG API (reads its secrets only)"
ensure_sa github-deployer "GitHub Actions deploys"
ensure_sa budget-kill-switch "Makes the API private when the budget is used up"
ensure_sa function-builder "Builds the kill switch function"

say "Secrets (stored in Secret Manager; only the API can read them)"
gcloud secrets describe qdrant-url >/dev/null 2>&1 || put_secret qdrant-url "Qdrant URL"
gcloud secrets describe qdrant-api-key >/dev/null 2>&1 || put_secret qdrant-api-key "Qdrant API key (a read-only key is best)"
for s in qdrant-url qdrant-api-key; do
  gcloud secrets add-iam-policy-binding "$s" --member="serviceAccount:$RUNTIME_SA" \
    --role=roles/secretmanager.secretAccessor >/dev/null
done

say "GitHub deploy access (no stored keys; only $GITHUB_REPO, only the main branch)"
gcloud iam workload-identity-pools describe github --location=global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create github --location=global --display-name="GitHub Actions" >/dev/null
gcloud iam workload-identity-pools providers describe github-repo --location=global \
  --workload-identity-pool=github >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc github-repo --location=global \
    --workload-identity-pool=github --display-name="football-rag main" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository == '$GITHUB_REPO' && assertion.ref == 'refs/heads/main'" >/dev/null
POOL="projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_SA" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/$POOL/attribute.repository/$GITHUB_REPO" >/dev/null
gcloud artifacts repositories add-iam-policy-binding "$REPO" --location="$REGION" \
  --member="serviceAccount:$DEPLOY_SA" --role=roles/artifactregistry.writer >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$DEPLOY_SA" \
  --role=roles/run.developer --condition=None >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" --member="serviceAccount:$DEPLOY_SA" \
  --role=roles/iam.serviceAccountUser >/dev/null

say "Cloud Run service (placeholder until GitHub deploys the real image)"
if ! gcloud run services describe "$SERVICE" --region="$REGION" >/dev/null 2>&1; then
  gcloud run deploy "$SERVICE" --image=us-docker.pkg.dev/cloudrun/container/hello --region="$REGION" \
    --service-account="$RUNTIME_SA" --max-instances=1 --min-instances=0 --no-allow-unauthenticated \
    --quiet >/dev/null
fi
set_public on

say "Kill switch: at 100% of the budget the API is made private automatically"
gcloud pubsub topics describe "$TOPIC" >/dev/null 2>&1 || gcloud pubsub topics create "$TOPIC" >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$BUILD_SA" \
  --role=roles/cloudbuild.builds.builder --condition=None >/dev/null
gcloud run services add-iam-policy-binding "$SERVICE" --region="$REGION" \
  --member="serviceAccount:$KILL_SA" --role=roles/run.admin >/dev/null
gcloud functions deploy "$FUNCTION" --gen2 --region="$REGION" --runtime=python312 \
  --source="$(dirname "$0")/kill_switch" --entry-point=on_budget_alert --trigger-topic="$TOPIC" \
  --service-account="$KILL_SA" --trigger-service-account="$KILL_SA" \
  --build-service-account="projects/$PROJECT_ID/serviceAccounts/$BUILD_SA" \
  --set-env-vars="PROJECT_ID=$PROJECT_ID,REGION=$REGION,SERVICE=$SERVICE" \
  --memory=256Mi --max-instances=1 --no-allow-unauthenticated --quiet >/dev/null
gcloud functions add-invoker-policy-binding "$FUNCTION" --region="$REGION" \
  --member="serviceAccount:$KILL_SA" >/dev/null
# Keep the kill switch's own build images from piling up
gcloud artifacts repositories describe gcf-artifacts --location="$REGION" >/dev/null 2>&1 &&
  gcloud artifacts repositories set-cleanup-policies gcf-artifacts --location="$REGION" \
    --policy=<(echo '[{"name":"keep-1","action":{"type":"Keep"},"mostRecentVersions":{"keepCount":1}},{"name":"delete-older","action":{"type":"Delete"},"condition":{"tagState":"any","olderThan":"1d"}}]') \
    --no-dry-run >/dev/null || true

say "Budget: \$$BUDGET_USD a month, email alerts at 10%, 50% and 100%"
if ! gcloud billing budgets list --billing-account="$BILLING" --format='value(displayName)' | grep -qx "football-rag"; then
  gcloud billing budgets create --billing-account="$BILLING" --display-name="football-rag" \
    --budget-amount="${BUDGET_USD}USD" --filter-projects="projects/$PROJECT_ID" \
    --threshold-rule=percent=0.10 --threshold-rule=percent=0.50 --threshold-rule=percent=1.0 \
    --notifications-rule-pubsub-topic="projects/$PROJECT_ID/topics/$TOPIC" >/dev/null
else
  echo "Budget 'football-rag' already exists."
fi

say "Done. Add these as GitHub repo *variables* (Settings > Secrets and variables > Actions > Variables):"
cat <<EOF

  GCP_PROJECT       $PROJECT_ID
  GCP_REGION        $REGION
  GCP_WIF_PROVIDER  $POOL/providers/github-repo
  GCP_DEPLOY_SA     $DEPLOY_SA
  GCP_RUNTIME_SA    $RUNTIME_SA

None of these are secret. Then run the "Deploy backend" workflow (Actions tab), or push to main.
EOF
