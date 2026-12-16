# Mini Pupper — Two-edition training lab

One Vite project and one GitHub Pages deployment, with two independent in-page tabs.

- **WebGPU · Latest**: the WebGPU reward-monitor edition, including parallel MuJoCo workers, CPU/GPU PPO, schematic previews and live headless reward telemetry.
- **Classic · Dual Networks**: the earlier single-environment browser CPU edition, with selectable 64–64 or 512–256–128 actor/critic hidden layers and the fixed 0–8 s chart. It is sourced from the time-axis edition (the dual-architecture release plus the chart fix).

Both retain their original training behavior, physics, reward functions and architectures. They run in isolated, same-origin frames and the second lab loads only when first selected. Switching pauses the previous lab; in-progress rollouts are discarded and committed training changes are kept. Unfinished GPU updates are discarded, as in the original latest edition. A running benchmark must finish before switching. Training does not automatically resume. A hidden lab skips the animation/render loop; it retains its own weights and history for the current page session. Reloading or closing the page resets in-memory sessions, so save before leaving.

## Run

```sh
npm install
npm test
npm run dev
```

Open the Vite URL (usually http://localhost:5173). WebGPU requires localhost or HTTPS. `npm run build` builds all three HTML entry points; `npm run preview` serves the result. Deploy the whole project as one repo through the supplied `.github/workflows/pages.yml`. Set Pages source to GitHub Actions and authorize the deployment branch in the github-pages environment (if using a non-main branch, run the workflow manually from that branch).

## Checkpoints

Use Save/Load inside each tab after stopping training. Filenames include edition, architecture, and completed update count, e.g. `mini-pupper-webgpu-small-u120-checkpoint.json` and `mini-pupper-classic-large-u40-checkpoint.json`. New files carry a `labEdition` tag; the other tab rejects them. Untagged checkpoints exported before the tabbed edition are still accepted by either tab if the network shape is compatible. Choose the correct tab when importing such files. Each architecture also maintains separate in-session weights and history. Checkpoints save actor/critic parameters and update count, not Adam moments, histories, or incomplete rollouts. Checkpoint load selects the architecture as in the original labs. See `classic/README.md` and `webgpu/README.md` for the upstream edition details.

## Tests

`npm test` runs both original test suites and the new edition isolation tests. `npm run test:gpu-math` (after installing dependencies) checks TensorFlow.js math on its CPU backend; WebGPU still needs actual browser verification on the target Mac.
