# Google Cloud deployment

The backend runs on **Cloud Run** (scales to zero, so it costs nothing while idle). Everything is
set up by one script, run in **Cloud Shell** (the terminal button in the Google Cloud console):

```bash
git clone https://github.com/Aayush0003/football-rag.git && cd football-rag
bash deploy/gcp/setup.sh
```

## Spending protection

| Layer | What it does |
|---|---|
| **One instance at most** | Traffic can't make Google start more servers. Worst case: one server busy all month (~$60–70). |
| **Per-visitor limits** | 10 questions a minute and 100 a day per IP, 1,000 a day in total; extra requests get "429 Too many requests" at almost no cost. |
| **Budget alerts** | Email at $1, $5 and $10 of spending this month (billing data can lag a few hours). |
| **Kill switch** | At $10 a function removes public access automatically. Nothing is deleted. |
| **Manual stop** | `bash deploy/gcp/setup.sh close` (reopen with `open`). Emergency brake: turn off billing for the project in the console. |

Test the kill switch once after setup: `bash deploy/gcp/setup.sh test-kill-switch`, check the API
answers 403, then `bash deploy/gcp/setup.sh open`.

## Security

- **No stored Google keys in GitHub.** Deploys use Workload Identity Federation, limited to this
  repo's `main` branch.
- **Least privilege.** The server's identity can read its own secrets and nothing else. The deploy
  identity can push images and update this one service. The kill switch can only change this
  service's access.
- **Secrets in Secret Manager**, never in the image, the code or the website. Use a **read-only**
  Qdrant key: the server never writes to Qdrant.
- **The API itself:** request limits, a 16 KB body limit, strict CORS (only the site may call it
  from a browser), security headers, no `/docs` in production, runs as a non-root user.
- **Dependencies** are scanned in CI (`pip-audit`, `npm audit`) and updated weekly by Dependabot.
- **No user data is stored**: no accounts, no saved questions besides the server logs.
