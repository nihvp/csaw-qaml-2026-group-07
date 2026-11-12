# Group 7: QAML black-box access

Your group access is enabled. Open [GROUP_CREDENTIALS.json](GROUP_CREDENTIALS.json)
in this private repository for your group's URL and token. Use only your group's token.

- **Team ID:** `mena-group-07`
- **Prediction URL (`QAML_PREDICT_URL`):** https://predict.qamlctf.fyi/qaml
- **Token (`QAML_QUERY_TOKEN`):** copy its value from `GROUP_CREDENTIALS.json`
  without the surrounding quotation marks.

## Use the notebook

1. Follow [setup](docs/setup.md), then open [QAML_CHALLENGE.ipynb](QAML_CHALLENGE.ipynb)
   and run the preceding cells in order.
2. In **Section 4: Black-box access**, set `RUN_BLACKBOX_REQUEST = True`.
3. Run the cell. Paste the URL into **Issued service URL** and the token into the
   hidden **Group token** prompt. If you previously set these environment variables,
   update or clear them so the notebook uses your current credentials.
4. The example prints four class probabilities and cumulative usage. It spends
   one query on one image. Use the notebook's `FAMILY`, `OBJECTIVE` and `RUN`
   settings to select your route.

Teammates share one token and the default allowance of **273 queries per image
per variant/run**. The default image-change bound is **8/255 per pixel channel**.
A batch uses one query per image. Do not automatically retry a timed-out request;
it may already have been charged. See [access details](docs/black-box-access.md).

This private repository contains your organizer-issued group credential. Keep
the repository private and limit access to your teammates and organizers. Do not
copy the token into other repositories, notebook cells, outputs, issues or Discord
messages. If it is exposed, contact the organizer privately for rotation. Rotation
does not reset your usage.

## Submit

Submit through an issue in this private repository, including the full commit
SHA and the submission metadata path. Keep organizer `walid-mk` able to access
the repository. See [submission instructions](docs/submissions.md).

**Cutoff: Friday, 13 November 2026, 6:00 PM GST (MENA).**

## Stable endpoint client update

Pull the latest changes in this repository and restart your notebook kernel to
load the updated `client/prediction.py`. Use `https://predict.qamlctf.fyi/qaml`
and keep your existing token. Resume from saved progress without repeating
completed runs; restarting a kernel does not reset query usage.

For custom HTTP requests, including policy checks, send
`User-Agent: CSAW-QAML-Student/1.0`. The provided client sets it automatically.
Python’s default user agent may receive Cloudflare HTTP 403/error 1010.
