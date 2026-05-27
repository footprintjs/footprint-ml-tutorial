# footprint-ml-tutorials

Visual ML algorithm tutorials built with [footprint.js](https://github.com/footprintjs/footPrint).

Each algorithm is a footprint.js flowchart with fine-grained stages, so every
algorithmic step becomes a **scrubbable time-travel frame** in
[footprint-explainable-ui](https://github.com/footprintjs/explainable-ui).

Scrub the slider through gradient descent and watch `w`, `b`, and `loss`
change at every iteration. Scrub through k-means and watch centroids
settle. Scrub through KNN and see exactly which neighbours decided each
classification.

## Tutorials

| # | Algorithm | What you watch evolve |
|---|-----------|----------------------|
| 1 | Linear regression (batch GD) | `w`, `b`, `loss`, `lossHistory` per iteration |
| 2 | Logistic regression (sigmoid + cross-entropy) | `(w1, w2, b)` rotating the decision boundary |
| 3 | K-means clustering (k=3) | `centroids`, `assignments`, `shift` per iteration |
| 4 | K-nearest neighbours (k=3) | `distances`, `kNearest`, `voteCounts` per test point |
| 5 | Decision tree (single split) | `splitEvaluations` ranked by info gain, then routed via `decide()` |
| 6 | Gaussian naive Bayes | `classPriors`, `featureMeans/Vars`, `logPosteriors` per test point |

## Quick start

Requires Node 22+.

```bash
npm install
npm run dev          # browser app at http://localhost:5173
npm run tutorial -- linear-regression   # CLI runner (no UI)
npm run typecheck
npm run build
```

The browser app:
- Sidebar to pick a tutorial
- `ExplainableShell` mounts the live trace, narrative, scope inspector,
  and time-travel slider
- Every algorithmic step is a scrubbable frame

## Project layout

```
src/
├── tutorials/
│   ├── index.ts             — registry exported as `tutorials[]`
│   ├── linearRegression.ts  — each tutorial exports a TutorialDefinition
│   ├── logisticRegression.ts
│   ├── kmeans.ts
│   ├── knn.ts
│   ├── decisionTree.ts
│   └── naiveBayes.ts
├── runTutorial.ts           — shared runner: builds + executes + collects logs
├── types.ts                 — TutorialDefinition / TutorialRun
├── App.tsx                  — sidebar + ExplainableShell mount
├── main.tsx                 — React root
└── styles.css

scripts/
└── runTutorial.ts           — CLI: `npm run tutorial -- <id>`
```

## How a tutorial is structured

Each tutorial exports a `TutorialDefinition` with a `buildChart(rec)` factory
that wires the build-time structure recorder into the parent `flowChart()`.
Iterative algorithms put the training loop in a subflow (because `loopTo()`
is terminal — stages after it overwrite the back-edge):

```
Init -> [ TrainLoop subflow:
            Predict -> Loss -> Gradients -> Update -> CheckConvergence ↺
        ] -> PredictTest -> Evaluate
```

The shared runner:

1. Creates a `createTraceBundle()` from `footprint-explainable-ui/flowchart`
2. Passes `trace.structure.recorder` to the parent `flowChart()` via the
   `structureRecorders` option (the mount event carries the subflow's full
   structure, so inner subflows don't need their own recorder)
3. Calls `trace.attachTo(executor)` to wire the runtime recorders
4. Runs the chart
5. Returns `traceGraph`, `runtimeOverlay`, `runtimeSnapshot`, and
   `narrativeEntries` — everything `ExplainableShell` needs

## Pitfalls (so you don't hit them again)

- **`loopTo()` is terminal.** Adding stages after `.loopTo()` overwrites the
  back-edge. Iterative algorithms live in a subflow; the parent chart adds
  init + post-training stages around the subflow mount.
- **`maxDepth: 5000`** on `executor.run()`. The default 500 only allows
  ~99 iterations through a 5-stage loop body, not enough for a real
  training run.
- **Single nested `args` key** in `inputMapper` — avoids readonly-input
  collisions where the subflow needs to *write* the same key it *read*.
- **Snapshot proxy arrays before any writes.** `const prev = scope.centroids`
  aliases the proxy view; if you then write `scope.centroids = next`, reading
  `prev` reflects the new value. Fix: `prev = scope.centroids.map(c => [...c])`.

## Origin

This project was scaffolded by Claude in response to a request for an
ML-tutorials repo separate from the main footprint.js library. The library
itself lives at [footprintjs/footPrint](https://github.com/footprintjs/footPrint).

## License

MIT
