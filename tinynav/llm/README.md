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
without credentials; it produces one local suggestion rather than an ongoing task.
Enter sends a message, Shift+Enter inserts a newline, and
IME composition does not submit prematurely.

`TINYNAV_LLM_DATA_DIR` defaults to `~/.local/share/tinynav/llm`. Profiles and text
history live there, outside the checkout, with private filesystem permissions.
GET configuration responses omit keys and credential header values. Images are
captured for the current request and are not saved to history. The remote
provider receives the requested image, observation and conversation context.
Use a trusted local network: the existing native backend does not authenticate
clients, including clients that can edit connections or issue navigation commands.

Ordinary questions make one model request and preserve the current goal.
Explicit requests such as "Navigate out of the room" or "Find the red cup" may
start an ongoing visual task. A compact task card reports progress and allows
cancellation; there is still one composer, with no separate task tab. A pinned
status banner above the conversation distinguishes Continuing task, Task completed,
Task failed, Task cancelled and Task paused with text, icons and color. It remains
visible with the phone keyboard open. Local arrival is labelled as continuing
while the overall task is active. Task details show the objective, full failure
reason and latest AI reply; a lost connection is shown as unknown status rather
than implying completion.

Each loop reply appears in the same conversation as a numbered round, including
what the model saw, the proposed action, a short practical reason, and the trigger
(target reached, timeout or completion confirmation). History is synchronized
without duplicating messages or invoking inference from UI polling. Late cancelled
replies are discarded. Failures are also recorded in the conversation.

A measured target arrival triggers the next fresh-image request immediately,
without a fixed delay. Otherwise the task rechecks after a default 25 seconds,
including blocked targets. The timeout cancels the old local goal before taking
a new image and deciding again. With no local target, it holds until that same
timeout. There is no separate short blocked-path timer or periodic 3-second loop.
The header's Task timing control accepts 5–120 seconds and applies to new tasks;
the value is stored privately in `task-settings.json`, independently of model
credentials. Completion confirmation still waits for a distinct fresh frame.

Tasks stop after 20 decisions, 10 minutes or three attempts without progress.
Camera loss, planner ownership changes, native manual commands (including
joystick takeover/STOP) and Nav ON cancel execution; late model replies cannot
restart it. A new explicit movement/task replaces the previous AI task. Ordinary
conversation can continue during a task; at most two model HTTP requests run at once.

A visible object or reached destination must be confirmed by two fresh camera
frames, with explicit visual evidence. The robot holds position during confirmation.
This is model-based confirmation, not an independently verified object detector.
Tasks work with Nav on or off. With Nav off, an explicit movement request starts
only the shared local motion controller, leaving map navigation off. With Nav on,
it reuses that same controller and replaces the native route. Ordinary questions
never start a controller. Paused/unavailable motion holds the task; resume and
resend it. An already-visible find task can confirm without moving.
Service restart cancels tasks; tasks are not automatically resumed.
Connection tests never issue targets.

## Planning and navigation

The model chooses a bounded candidate from the current pose and obstacle grid;
it cannot supply arbitrary coordinates or velocities. The running planner advertises
its own body dimensions and optical-camera offset, avoiding observer/SDK import-path
mismatches. Candidates check the oriented body, the initial turn about its control
center and the translation sweep on the existing inflated obstacle map, with an
additional 5 cm sampling margin. The SDK's final trajectory collision policy is
unchanged. Without advertised geometry, the previous conservative filter remains.

Forward points include 0.6 m, and optional 1.2/2 m points when the complete corridor
and fresh ray-carved depth coverage beyond the short-step horizon permit them.
`/planning/known_space` distinguishes observed rays from unobserved obstacle-map
zeros. Missing, stale or incompatible coverage withholds far points. Prefer longer
points along visible continuous corridors and short points at doors, corners or
uncertainty. These bounds do not certify terrain or object/destination visibility.

The target is revalidated after the model response;
stale poses, changed frames, unavailable candidates and new obstacles fail closed.
These are local obstacle checks, not a guarantee of traversable terrain or an
guarantee that an arbitrary destination or object can be found autonomously.

The resident `PlanningNode` owns each accepted target. There is no default
30-second target lifetime. A completed model request leaves its target active
until measured arrival (0.15 m horizontally, 0.2 m vertically, for 0.3 s), explicit
cancellation, replacement, or invalid sensor/frame/planner state. A returned path
is not arrival. A blocked target remains pending. The acknowledgement timeout
only bounds waiting for the initial planner response.

AI movement targets publish local feedback on `/llm/trajectory` and executable
paths on `/planning/trajectory_path`, independently of `map_node`. Low-level
plan-only protocol callers may still submit `navigation:false` for isolated
previews. The main map displays the target and path. With Nav enabled an explicit
movement request clears the original waypoint queue and replaces its destination;
the old route does not resume. Starting Nav cancels the old AI task but reuses an
already-running controller. Stopping Nav tears down that shared controller and
cancels old work; a new AI request can start local-only control again. An idle
controller may remain resident after completion, with `/nav/active` false; it does
not imply Nav/map navigation is enabled. Arrival or cancellation disarms navigation and sends
zero velocity. The language model never runs in the planning callback.

Turning Nav ON cancels pending model requests and confirms cancellation of the
current AI goal before starting native navigation nodes. New AI requests can
then intervene in navigation. Manual goals, waypoint changes, navigation pause/cancel, map building and
recording invalidate pending model movement decisions. A late response cannot
replace a newer operator target. Cancellation acknowledgements include native
state cleanup; a cancelled ID cannot be submitted later. For a standalone test
computer, set `TINYNAV_NO_CHASSIS=1` to skip automatic chassis driver startup.

## Layout and protocol

- `api.py`, `engine.py`: native `/llm` endpoints, conversation and task handoff.
- `missions.py`: bounded, event-driven visual navigation/find tasks.
- `providers.py`, `store.py`: transport adapters and private profile/history storage.
- `robot.py`, `client.py`: live observations, target validation and ROS handoff.
- `planning.py`, `goals.py`: planner ownership, feedback and measured arrival.
- `app/frontend/lib/llm/`: native panel, connections and API client.

The backend exposes `/llm/config`, `/llm/history`, `/llm/observation`, `/llm/goal`,
`/llm/messages`, `/llm/connection/test`, `/llm/profiles/{save,select,delete}`,
`/llm/jobs/{id}` and `/llm/jobs/{id}/cancel`, plus `/llm/goal/cancel`,
`/llm/mission` and `/llm/mission/cancel`.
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

A planner target failing specifically with `depth/odometry stopped` is recoverable
at the task layer: the target remains disarmed, the task shows **Waiting for
sensors**, and inference pauses. Within 10 seconds, two distinct fresh image and
odometry samples plus fresh grid/planner data allow a new visual decision for the
original objective. There are at most three recoveries per task. This never
resumes after operator takeover, ownership changes or an odometry frame reset;
other planner failures retain their specific reason in the transcript.

Dead-end recovery uses only short backtracks to this task's measured, completed
positions, staying close to its sampled odometry trail and rechecking the current
grid again at dispatch. The two-backtrack limit does not enable generic blind
reversing. Only these verified recovery candidates may exit a pre-existing
inflated clearance overlap, with monotonically increasing nearest-obstacle
clearance and a fully clear endpoint; unknown cells remain closed and the SDK's
trajectory collision checks are unchanged. Ordinary candidates use the
body-shaped proposal filter described above and cannot use this egress exception. Known dead-end endpoints are excluded from subsequent proposals.
If no checked ordinary/retreat path exists, the task enters `waiting_path`, shows
**Task paused**, retains its objective, and asks for repositioning followed by a
new request. It does not infer repeatedly from the same fresh wall view.


## Localization recovery

Localization faults hold translation and retain the task's original objective,
ID and stage. The runtime checks odometry continuity, physically plausible motion,
reported uncertainty and disagreement with an independent body-frame IMU. Fresh
structured estimator quality is optional and missing quality remains unknown.
A fresh pose stream is not proof of correct localization.

A bounded observation can rotate at up to 0.22 rad/s, never translate, and requires
both a level independent body IMU and fresh rotation-clearance evidence. Missing
inputs cause a hold. Observe/verify/relocalize/restore phases appear in the existing
Operate banner and conversation; no additional model process runs continuously.
The model may suggest left/right/hold once per recovery, but cannot declare tracking
healthy, choose velocities or bypass the guards.

A continuous tracking interruption does not force map relocalization. A coordinate
reset or detected drift clears the previous local goal and odometry fusion graph,
while retaining the map destination. With Nav on, restoring execution requires a
new map epoch acknowledgement and two consistent fresh map fixes paired with VIO.
A late-starting map node publishes its initial epoch; unacknowledged invalidation
is retried while recovery remains bounded. Ordinary navigation additionally needs
a fresh replanned path before it is armed again.

An AI task re-reads a fresh image and sends a new goal after recovery. A verified
map transform reprojects its anchor and spatial memory. Without that transform,
semantic search can re-anchor while discarding stale spatial coordinates; an
original left/right task pauses for assistance. Persistent tracking failure also
pauses, and operator Stop/Nav/mode changes fence late work.

Simulation-only fault injection requires both `TINYNAV_RECOVERY_SIMULATION=1` and
`TINYNAV_RECOVERY_FAULT_FILE`. `tests/office_recovery_sensors.py` provides independent
simulation IMU and collision-volume rotation clearance. Explicit oracle map fixes
are test fixtures, not evidence of successful image relocalization.
`tests/office_llm_recovery_smoke.py` uses a temporary unselected loopback model
profile and the real Office image/depth/planner flow; it must run only in the
configured simulation domain. No user API settings or images belong in Git.
Body-frame IMU and clearance adapters still need physical hardware validation;
these injections do not reproduce real low-texture VIO behavior.


The narrow-corridor/longer-goal follow-up is paired with Pilot's optional `llm_nav`
plugin and its resident-planner adapter. Pilot reads the same provider geometry
without changing the SDK submodule. Geometry changes, newly occupied/unknown cells,
and lost observed coverage reject a stale model target before dispatch. Verified
backtrack recovery keeps its existing bounded history/egress checks.
