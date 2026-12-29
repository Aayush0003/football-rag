"""Budget kill switch: when the month's cost reaches the budget, make the API private.

Google Cloud Billing posts budget updates to a Pub/Sub topic several times a day. This function
reads each one and, once cost >= budget, removes public access ("allUsers" as Cloud Run invoker)
from the API service. Requests are then refused before they reach the server, so it stops
costing money. Nothing is deleted; `bash deploy/gcp/setup.sh open` makes it public again.
"""

import base64
import json
import logging
import os

try:
    import functions_framework
except ImportError:  # only needed in Google Cloud; tests import this file without it

    class functions_framework:  # noqa: N801
        @staticmethod
        def cloud_event(f):
            return f


log = logging.getLogger("kill_switch")
logging.basicConfig(level=logging.INFO)


def over_budget(notification: dict) -> bool:
    """True when this budget update says the cost has reached the budget."""
    cost = float(notification.get("costAmount", 0))
    budget = float(notification.get("budgetAmount", 0))
    return budget > 0 and cost >= budget


def remove_public_access(client, resource: str) -> bool:
    """Drop allUsers from the run.invoker binding. Returns True if something changed."""
    policy = client.get_iam_policy(request={"resource": resource})
    changed = False
    for binding in policy.bindings:
        if binding.role == "roles/run.invoker" and "allUsers" in binding.members:
            binding.members.remove("allUsers")
            changed = True
    if changed:
        client.set_iam_policy(request={"resource": resource, "policy": policy})
    return changed


@functions_framework.cloud_event
def on_budget_alert(cloud_event, client=None) -> str:
    notification = json.loads(base64.b64decode(cloud_event.data["message"]["data"]))
    cost, budget = notification.get("costAmount"), notification.get("budgetAmount")
    if not over_budget(notification):
        log.info("budget ok: cost %s of %s", cost, budget)
        return "ok"
    resource = "projects/{}/locations/{}/services/{}".format(
        os.environ["PROJECT_ID"], os.environ["REGION"], os.environ["SERVICE"]
    )
    if client is None:
        from google.cloud import run_v2

        client = run_v2.ServicesClient()
    if remove_public_access(client, resource):
        log.warning("cost %s reached budget %s: %s is now private", cost, budget, resource)
        return "closed"
    log.info("cost %s reached budget %s: %s was already private", cost, budget, resource)
    return "already_closed"
