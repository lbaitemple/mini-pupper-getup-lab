# Mini Pupper Get-up Lab

A static teaching website for *Physical AI for Everyone*. Live MuJoCo physics (WebAssembly), not prerecorded motion. Chrome or Edge on a desktop is recommended. No Python, GPU or backend is needed by the visitor. The model and calibration are bundled; network access is needed to install npm dependencies and optionally load the official actor from GitHub.

## Publish with GitHub Pages

1. Create an empty public repository (suggested name `mini-pupper-getup-lab`).
2. Extract this ZIP and commit all of its contents **including `.github/workflows/pages.yml`** at the root of the repository. Do not upload the ZIP alone. Using Terminal:

```sh
cd mini-pupper-web
git init -b main
git add .
git commit -m 'Add interactive Mini Pupper get-up lab'
git remote add origin https://github.com/YOUR-USERNAME/mini-pupper-getup-lab.git
git push -u origin main
```

3. In the repository, go to Settings → Pages → Build and deployment → Source → **GitHub Actions**. Then open Actions → Deploy lab to Pages → Run workflow (main), if it did not run successfully already.
4. GitHub will show the public site URL, normally `https://YOUR-USERNAME.github.io/mini-pupper-getup-lab/`.

## Run locally

Node.js 22 recommended. From the extracted directory:

```sh
npm install
npm test
npm run dev
```

Open the local URL shown by Vite (normally `http://localhost:5173`). `npm run build` generates `dist/`, which may also be hosted by any static web server. The HTML source alone is not a standalone page: it requires the npm dependencies and the Vite build/dev server.

## Use

- **Reset pose:** seven initial orientations; inspect tilt and pose score without advancing the simulation.
- **Run get-up:** official exported actor (experimental), the browser-trained actor, or stand-target baseline; pause, slow down or single-step.
- **Train:** actual clipped PPO with independent Gaussian actor and critic networks (selectable 64–64 or 512–256–128 hidden layers), ELU hidden layers, linear output layers, fixed standard deviation 0.45, GAE, normalized advantages, four minibatch epochs, Adam, four complete episodes per update. Rewards adjustable before training. Training is not guaranteed to converge. Save and load actor and critic weights as JSON (Adam moments reset on load).
- Pose reward `(1+cos(tilt))/2` is an explanatory score. The actual browser training reward uses integrated orientation and height progress, fallen tax, stand tracking, action change and joint velocity costs and a one-time success bonus. It omits the official torque cost, uses approximate height thresholds and stops after 8 s or 0.5 s of stable posture. No artificial success or animation is substituted.

## Model and limitations

The app bundles an adaptation of MangDang's published SKU1 MJCF and calibration with mesh and ghost geometry removed, feet replaced by spheres, and a display box and plane added. It retains the 12 actuator topology and four knee-drive tendons, adapted measured inertias and position servos. It does not reproduce the calibrated MD-300 actuator dynamics, mass randomization, complete hip envelope for browser training, GPU terrain, sensor noise, or exact hardware actuator dynamics. The official actor is loaded from the original NPZ and evaluated using its ELU layers; applying it to this different plant is experimental, not a validated recovery result. Browser PPO is a separate educational neural implementation with Adam, not the official GPU PPO trainer. This page is for simulation only.

Upstream sources: [Mini Pupper RL](https://github.com/mangdangroboticsclub/mini-pupper-4-rl), [Mini Pupper Sim](https://github.com/mangdangroboticsclub/mini-pupper-4-sim), [MuJoCo](https://github.com/google-deepmind/mujoco). The application retrieves the optional actor at runtime from its main branch; upstream changes may affect compatibility. MuJoCo is used via its official npm package. The model and policy remain subject to their original repository licenses. Three.js and fflate are npm dependencies.

Validation: JS syntax and reward/PPO unit tests were run. The development container has no network access to npm or GitHub raw downloads; the full browser build, WASM startup, and robot recovery have not been verified. GitHub Actions runs the unit tests and build during deployment; test the browser before presenting.

## Initialization repair (v2)

The reduced SKU1 collision model and stand calibration are bundled (`sku1.xml`, `sku1-stand.json`); no runtime GitHub download is needed to show the robot. The official actor remains an optional asynchronous download. MuJoCo WASM is explicitly imported as a Vite asset. The status and diagnostic panel identify the failing initialization stage. `npm install` resolves the available MuJoCo version; commit the resulting lockfile to reproduce that version. The reduced model retains the 12-joint/tendon layout but is not the exact calibrated plant. Full browser integration still requires testing on a machine with npm access.

## v3 rendering repair

The viewer now composes world body transforms (`xpos`, `xmat`) with each collision geometry's local transform (`geom_pos`, `geom_quat`). It copies WASM buffers before rendering, validates numeric transforms, and can fall back to the direct world geometry transforms. A Canvas 2D projection of the same live physics geometry is available if WebGL initialization or rendering throws an exception; it also supports dragging and zooming. No scripted recovery is used in fallback mode. The status distinguishes physics reset from drawing; the detailed error remains visible if both transform paths fail. If the robot does not appear, copy the exact error under Live physics or from Chrome's console (Command+Option+J).

`npm test` includes transform composition, 180-degree orientation and fallback tests in addition to reward/PPO tests. npm registry access is unavailable in the packaging environment, so the actual WASM/Three.js browser integration remains unverified. The official actor is optional and remains experimental on the simplified plant.

### Horizontal dashboard edition
On desktop windows at least 1050 CSS pixels wide, Live physics, Reward monitor and Train a PPO policy appear in a single row. Narrower windows use two or one column for readability. Only CSS layout changed; the V3 simulation and policy code are unchanged.

## Recovery compatibility revision

This revision retains the horizontal UI. The official exported NPZ now supplies the action scale, filter, phase duration, and decoder bounds (including the hip envelope and knee tendon coupling). On load the browser compares its actor output to the NPZ's reference input/output fixtures; a mismatch disables official inference. The model incorporates measured total mass and COM, abduction/calf limits, and recovery contact masks based on the upstream SKU1 model. The training-style start toggle adds modest random joint angles and an elevated start, rather than always putting the robot at the floor in the calibrated standing joint configuration. This is an adaptation, not the original training distribution. The position-actuator dynamics still differ from the original MD-300/BAM actuator; neither the complete browser rollout nor recovery success has been verified. If the actor passes the reference test but recovery fails, use the native CPU MD-300 plant or implement the calibrated actuator model in WASM/JavaScript before claiming official-policy compatibility.

## Selectable neural PPO architectures

The default policy is the browser actor, randomly initialized (not pretrained). Select the separately labeled official actor only to compare the original larger network. Its download cannot change the browser training decoder. Start with the easy curriculum (45° and 90°), then choose mixed poses or upside down. Stop training and click Run get-up to evaluate the deterministic actor, or save a JSON checkpoint to reuse it. The checkpoint contains both networks, fixed exploration scale and update count; the Adam optimizer state and learning curves are not saved.

Actor: 45 → 64 → 64 → 12 (7,884 parameters); critic: 45 → 64 → 64 → 1 (7,169 parameters). Both use ELU and full backpropagation. Adam defaults to 0.0003, with global gradient-norm clipping at 0.5 per network. PPO uses gamma=0.99, lambda=0.95, ratio clip=0.2, four epochs, minibatches of 64, fixed Gaussian standard deviation 0.45 and four complete episodes per update. The eight-second episode horizon is treated as terminal. Optimization is split across animation frames. Stopping during optimization keeps completed minibatch changes and discards unfinished work. Reward settings and learning rate are locked during training.

Tests verify architecture and parameter counts, numerical gradients, Adam updates to every layer, policy checkpoint round-trip, reward and geometry transforms and original actor decoder helpers. This is not a trained recovery checkpoint; actual get-up and browser performance require local testing.

### Network architecture comparison

In the training panel choose **Compact (64–64)** or **Large (512–256–128)**.

| Architecture | Actor | Critic | Total weights and biases |
|---|---|---|---:|
| Compact (default) | 45–64–64–12 (7,884) | 45–64–64–1 (7,169) | 15,053 |
| Large | 45–512–256–128–12 (189,324) | 45–512–256–128–1 (187,905) | 377,229 |

Both architectures use the same observations, action decoder, reward function, ELU, PPO and Adam settings. Both browser actors begin randomly initialized; the separately downloaded official actor is not used to initialize either trainer. The large network has approximately 25 times as many trainable parameters and may train substantially slower. Its gradient calculation yields after eight samples to keep the browser more responsive, without changing the minibatch size.

Stop training before changing architecture. Each architecture retains its own weights, Adam moments, update count and episode history in memory until the page reloads. Reset training resets only the selected architecture. Save a checkpoint to retain weights between sessions. Loading a checkpoint automatically selects its matching architecture and replaces that architecture's in-memory weights/history; the other architecture is unchanged. Old 64–64 JSON checkpoints remain compatible. Adam state and episode history are not saved.

The official actor has a matching large actor shape but different trained weights, observations preprocessing and physics assumptions. The large browser actor is newly initialized, not an official pretrained policy. Successful recovery requires training and evaluation.


### Reward monitor time axis
The cumulative reward chart begins at (0 s, 0 reward) and uses a fixed 0–8 s simulated-time axis with ticks every 2 seconds (100 policy steps). An early recovery ends the plotted line at the actual elapsed time. The monitor also displays elapsed time and step count; both reset for each new episode. The playback speed does not change the simulated-time axis.

## Parallel CPU training edition

Start the website as before (`npm install`, `npm test`, `npm run dev`). The
training panel now offers 1, 2, 4, 8 or 16 independent headless MuJoCo WebAssembly
workers and 1, 2, 4 or 8 complete episodes per worker per PPO update. The default
selects up to four workers based on the browser's reported logical CPU count and
two episodes per worker. Start with 2–4 workers, then measure throughput before
increasing the count. A worker count is not a guarantee of dedicated physical cores.

Every batch broadcasts one frozen actor/critic checkpoint. The worker pool waits
for all complete episodes and concatenates their transitions, preserving terminal
boundaries for GAE. The shared PPO optimizer then updates the actor and critic.
Rollout collection is parallel; PPO optimization is still on the main thread and
runs in short chunks. No SharedArrayBuffer, backend, or special isolation headers
are required by the application. The MuJoCo dependency is the existing WASM package.

Only worker 1 can be previewed (at up to 10 FPS); turn off live preview to reduce
rendering/communication overhead. The dashboard reports rollout-only and overall
policy steps/sec, as well as collected steps. The training chart shows the latest
500 episodes and is redrawn only when the history changes. The episode count remains
the full count. Each episode still runs for up to 400 policy steps (8 seconds).

The warm-up curriculum starts from 15°, 30°, or 45° tilts. The original easy,
mixed and upside-down modes remain available. If randomized starts make initial
learning difficult, turn off Training-style start for the warm-up. After success
improves, move to harder poses. This is a teaching strategy, not a validated
convergence guarantee. Rewards, neural networks and checkpoint format are unchanged.

Stop training to change the architecture, number of workers, reward weights or
curriculum. Stopping discards an incomplete rollout batch and keeps completed Adam
minibatch updates. Saved checkpoints from the dual-architecture edition still load.
The first successful load of a worker requires browser support for module workers
and the MuJoCo WASM assets. Tests cover the PPO math and mock-worker orchestration;
real WASM/browser integration and speedup require testing on the target computer.

## Fast training and classroom presets

The Fast preset starts with one complete episode per worker, two PPO epochs, a minibatch size of 128, and live previews disabled. The Classroom preset restores two episodes per worker, four PPO epochs, minibatches of 64, and up to four schematic previews at 5 FPS. Both are adjustable. The 8-second / 400-step horizon, physics timestep, reward function, action decoder, and architectures remain unchanged. Fewer PPO epochs can reduce optimization time, but may change sample efficiency and convergence; compare using equal collected steps and success rate rather than just update count.

The worker reuses its network allocation across batches, sends less frequent headless progress messages, and transfers reward histories only from worker 1, independently of visual previews. The dashboard displays separate wall-clock durations for the last completed rollout batch and PPO optimization, as well as throughput. Headless mode leaves the last displayed pose on screen while workers continue; the middle reward chart and all its metrics follow worker 1 independently, at most every 500 ms plus episode endings. The last received episode stays visible during PPO optimization. Preview cards are schematic, not separate full 3D renderers.

The browser optimizer still runs sequentially on the main thread, in short chunks. Test performance with 1, 2, 4 and 8 workers on the target computer, with previews off and the same epochs/minibatch settings. No real-browser performance or training convergence guarantee.

## WebGPU edition (Apple M3 Max and other supported GPUs)

The **Neural-network compute backend** selector offers Auto (try WebGPU, otherwise CPU), GPU — WebGPU (try GPU, otherwise CPU), and CPU — JavaScript. On Chrome/macOS use `chrome://gpu` to check WebGPU hardware acceleration. WebGPU requires a secure origin (GitHub Pages HTTPS or localhost). The TensorFlow.js packages are pinned to 4.22.0; they are loaded lazily when GPU training or benchmarking is requested. No CUDA, Python, or server is necessary.

The MuJoCo WASM physics and single-sample rollout actor/critic inference still run on independent CPU workers. PPO optimizer now also supports batched TensorFlow.js float32 matrix operations for forward and backward passes, clipped PPO gradients, separate global gradient-norm clipping at 0.5, and Adam on the WebGPU backend. Each synchronized batch keeps weights fixed during rollouts. GPU weight readback happens at the end of the optimization batch; no intermediate GPU minibatches are applied to the CPU policy. Stop discards an unfinished GPU batch. If GPU initialization/optimization fails, the UI reports the reason and the original JavaScript optimizer takes over; a failed GPU batch is retried from the last committed CPU policy. CPU optimization still keeps completed minibatch changes on stop. GPU Adam moments are retained within a running GPU training session, but reset when restarting/switching backends. Checkpoint weights and architecture remain compatible; checkpoints do not include optimizer moments.

For the 40-core M3 Max, try 8 CPU workers, then 12; 2 episodes/worker, 2–4 PPO epochs, minibatch 256 for the larger network (try 512), LR 0.0003, previews off when benchmarking. For compact networks, CPU may be faster than GPU. Compare at identical batch settings using overall policy steps/s, rollout seconds, and PPO optimization seconds. The **Benchmark CPU vs GPU** button warms both backends and measures the same synthetic 256-sample, one-epoch optimization workload on cloned weights; it does not measure MuJoCo or alter your policy. It includes GPU result readback, but excludes backend startup and model construction. Actual rollout and end-to-end speed depend on the browser, GPU driver, network size and physics workload.

Run `npm test` for the original dependency-free unit tests; after `npm install`, optionally run `npm run test:gpu-math` to compare the tensor implementation against the JavaScript reference on TensorFlow's CPU backend for both network architectures. This does not test the actual GPU driver. Test WebGPU on the Mac using the benchmark, then a short training session, and confirm the GPU status and increasing PPO update count. No live GPU speedup or learning convergence is guaranteed. The reward function and physics are unchanged from Fast Training Edition.
