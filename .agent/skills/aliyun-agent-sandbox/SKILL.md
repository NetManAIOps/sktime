---
name: aliyun-agent-sandbox
description: Create a LibraryTS template on Alibaba Cloud Agent Sandbox Flash Edition, run Python E2B rollouts, capture live model and tool traces, and verify sandbox cleanup. Use for the public-cloud Agent Sandbox workflow with TSAgentRuntime and LibraryTS.
---

# LibraryTS on Alibaba Cloud Agent Sandbox

`sktime` provides LibraryTS. [TSAgentRuntime](https://github.com/NetManAIOps/TSAgentRuntime) contains the container, the harness in `harness/harness.py`, the event producer in `harness/trace_runs.py`, and the Python callers in `sdk/`. Use the runtime repository for code changes to the harness or cloud lifecycle.

## Template and credentials

1. Select the intended region and Team in the Agent Sandbox Flash Edition console. The verified configuration used Hangzhou, Standard QoS (`std`), a generation-2 Linux x86-64 template, 2 vCPU, 4 GiB memory, and 15 GiB disk. To create the template from scratch, enable Agent Sandbox and Function Compute. If the build fails at `create-function` while obtaining service-linked role credentials, check for `AliyunServiceRoleForAgentSandbox` and `AliyunServiceRoleForFC`.
2. Reuse a ready template in that Team or build one from `registry.cn-hangzhou.aliyuncs.com/gymts/libraryts:v1.6`. Template builds and Key management use Alibaba Cloud OpenAPI credentials. Set `ALIBABA_CLOUD_ACCESS_KEY_ID`, `ALIBABA_CLOUD_ACCESS_KEY_SECRET`, and `ALIBABA_CLOUD_SECURITY_TOKEN` when using STS credentials.
3. Create a Team-scoped Key in **极速版 → API Keys**, or use `create-key` below with a short expiry. The E2B credential is `E2B_API_KEY` or the contents of `--key-file`. The harness uses `LLM_API_KEY` and optionally `LLM_BASE_URL` and `LLM_MODEL`. The runner generates an application trace key per sandbox and injects it at runtime. Keep credentials out of templates, build arguments, source files, and trace artifacts.

## Run from the TSAgentRuntime checkout

Use Python 3.11 or later and the [pinned SDK dependencies](https://github.com/NetManAIOps/TSAgentRuntime/blob/main/sdk/aliyun-requirements.txt).

```bash
python -m pip install -r sdk/aliyun-requirements.txt
python sdk/aliyun_template.py create-template --team-id "$SANDBOX_TEAM_ID" \
  --name libraryts-v16
```

The command prints the template ID and waits for `ready`. Use `wait-template --team-id "$SANDBOX_TEAM_ID" --template-id "$SANDBOX_TEMPLATE_ID"` with `aliyun_template.py` to resume polling. If a build reaches `error`, inspect the reported phase and reason before submitting a corrected build.

When creating a temporary Key by API, keep its ID for cleanup and use a private file outside the checkout.

```bash
python sdk/aliyun_template.py create-key --team-id "$SANDBOX_TEAM_ID" \
  --name libraryts-rollout --key-file "$SANDBOX_KEY_FILE"
```

Export `SANDBOX_TEMPLATE_ID` with the ready template ID. The example assumes the Key file was created above. With a console-issued Key, set `E2B_API_KEY` and omit `--key-file`.

```bash
python sdk/aliyun_rollout.py --template-id "$SANDBOX_TEMPLATE_ID" \
  --key-file "$SANDBOX_KEY_FILE" --concurrency 3 --ttl 300 \
  --output ./rollout-traces \
  '用 distance_euclidean 工具求 [0,0] 与 [3,4] 的距离。' \
  '用 distance_euclidean 工具求 [0,0] 与 [5,12] 的距离。' \
  '用 distance_euclidean 工具求 [0,0] 与 [8,15] 的距离。'
```

The runner creates one sandbox per prompt with authenticated ingress, starts the harness on port 9000, and reads `POST /v1/trace/runs` over sandbox loopback. It relays each event through E2B command `on_stdout`, parses fragmented callbacks, and flushes a JSONL file per rollout. The `--transport https` option tests the gateway directly. During the Hangzhou PoC, HTTPS delivered the events together at the end, even with `Accept-Encoding: identity`.

Check each JSONL file for consecutive sequences with the same `run_id`, then check the terminal reply and any required model or tool events. `summary.json` records results, first and final receive times, and remaining test sandboxes. Wait for `remaining_sandboxes: []` before disabling a temporary Key. If cleanup cannot be verified, inspect the matching experiment and sandbox IDs in the same Team and retry termination. Disable a temporary Key with `python sdk/aliyun_template.py disable-key --key-id "$SANDBOX_KEY_ID"`.

## Verified PoC

In Hangzhou on 2026-11-26, three parallel sandboxes returned distances 5, 13, and 17. Each trace had 16 events, two model calls, and one LibraryTS tool call. A fourth sandbox compared the two transports. E2B command streaming delivered its first event after 0.23 seconds and the final reply after 5.32 seconds. All four sandboxes were confirmed gone. The trace files and browser view were retained locally as test evidence.

See the official guides for [custom templates](https://help.aliyun.com/zh/agent-sandbox/build-and-manage-custom-templates-with-code), [API Keys](https://help.aliyun.com/zh/agent-sandbox/api-key-management), and [streaming command output](https://help.aliyun.com/zh/agent-sandbox/streaming-output).
