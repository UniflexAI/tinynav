# Native visual assistant

The native Operate screen contains a collapsible assistant: a desktop side dock
and a compact bottom panel. It uses the existing backend and ROS executor; no
plugin service, Pilot checkout or additional model daemon is required. The interface
uses English labels and validation messages. Model replies default to English;
users can explicitly request another language.

## Connections and data

Use the connection dialog to select OpenAI-compatible Chat Completions, OpenAI
Responses, Anthropic Messages, Gemini, or a custom JSON HTTP endpoint. Custom
connections support headers, request templates and a response extraction path.
Every assistant message requires a fresh camera image and a vision-capable endpoint.
There is no attachment toggle or text-only fallback. Missing camera frames fail
before inference without changing the current goal. Cancel target and native STOP
remain available without a camera or model request. Custom templates must include
`{{image_base64}}` or `{{image_data_url}}` in the request body. Connection tests
remain text-only health checks. A demo connection works
without credentials. Enter sends a message, Shift+Enter inserts a newline, and
IME composition does not submit prematurely.

`TINYNAV_LLM_DATA_DIR` defaults to `~/.local/share/tinynav/llm`. Profiles and text
history live there, outside the checkout, with private filesystem permissions.
GET configuration responses omit keys and credential header values. Images are
captured for the current request and are not saved to history. The remote
provider receives the requested image, observation and conversation context.
Use a trusted local network: the existing native backend does not authenticate
clients, including clients that can edit connections or issue navigation commands.

Each submitted message makes one model request. Goal polling, planner updates,
and arrival never trigger inference. The engine accepts at most two simultaneous
requests and serializes movement handoffs. An ordinary question preserves the
current goal. Connection tests never issue targets.

## Planning and navigation

The model chooses a short candidate from the current pose and obstacle grid;
it cannot supply arbitrary coordinates or velocities. Candidates use a conservative
0.5 m clearance corridor. The target is revalidated after the model response;
stale poses, changed frames, unavailable candidates and new obstacles fail closed.
These are local obstacle checks, not a guarantee of traversable terrain or an
ability to find and exit an arbitrary room in one request.

The resident `PlanningNode` owns each accepted target. There is no default
30-second target lifetime. A completed model request leaves its target active
until measured arrival (0.15 m horizontally, 0.2 m vertically, for 0.3 s), explicit
cancellation, replacement, or invalid sensor/frame/planner state. A returned path
is not arrival. A blocked target remains pending. The acknowledgement timeout
only bounds waiting for the initial planner response.

With navigation nodes disabled, paths are published only to `/llm/trajectory`,
not the controller's `/planning/trajectory_path`. The main map displays this
local plan and target. With navigation nodes enabled, an explicit movement
request clears the original waypoint queue and replaces its destination. The
old route does not resume. Arrival or cancellation disarms navigation and sends
zero velocity. The language model never runs in the planning callback.

Turning Nav ON cancels pending model requests and confirms cancellation of the
current AI goal before starting native navigation nodes. New AI requests can
then intervene in navigation. Manual goals, waypoint changes, navigation pause/cancel, map building and
recording invalidate pending model movement decisions. A late response cannot
replace a newer operator target. Cancellation acknowledgements include native
state cleanup; a cancelled ID cannot be submitted later. For a standalone test
computer, set `TINYNAV_NO_CHASSIS=1` to skip automatic chassis driver startup.

## Layout and protocol

- `api.py`, `engine.py`: native `/llm` HTTP endpoints and bounded one-shot jobs.
- `providers.py`, `store.py`: transport adapters and private profile/history storage.
- `robot.py`, `client.py`: live observations, target validation and ROS handoff.
- `planning.py`, `goals.py`: planner ownership, feedback and measured arrival.
- `app/frontend/lib/llm/`: native panel, connections and API client.

The backend exposes `/llm/config`, `/llm/history`, `/llm/observation`, `/llm/goal`,
`/llm/messages`, `/llm/connection/test`, `/llm/profiles/{save,select,delete}`,
`/llm/jobs/{id}` and `/llm/jobs/{id}/cancel`, plus `/llm/goal/cancel`.
ROS commands use `/llm/target`, feedback `/llm/status`, and local paths
`/llm/trajectory`. Ownership is `native_llm`; `navigation` explicitly selects
controller-path publication. Existing non-LLM topics and JIT kernels are retained.

## Verification

In the ROS 2 Humble environment with project dependencies:

```bash
python -m unittest discover -s tests -p 'test_llm_*.py' -v
ROS_DOMAIN_ID=131 python tests/native_llm_smoke.py
cd app/frontend
flutter test
flutter analyze lib/llm
flutter build web --wasm --release --no-web-resources-cdn
```

The smoke test uses synthetic sensors and a loopback model endpoint on a nonzero
ROS domain. It does not start a controller or chassis driver.
