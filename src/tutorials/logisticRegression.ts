/**
 * Logistic Regression — binary classifier trained with batch GD on
 * cross-entropy loss. Toy data is linearly separable, so expect the
 * training loop to hit max iterations (separable data has no minimum
 * without L2 regularisation) while still achieving 100% test accuracy.
 */
import { flowChart, FlowChartBuilder, type TypedScope } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface TrainInputs {
  X: number[][]; y: number[];
  lr: number; maxIterations: number; tol: number;
}
interface TrainState {
  args: TrainInputs;
  w1: number; w2: number; b: number;
  iteration: number;
  logits: number[]; probs: number[];
  loss: number; prevLoss: number;
  dw1: number; dw2: number; db: number;
  lossHistory: number[];
  converged: boolean; stopReason: string;
}
interface LogRegState {
  X: number[][]; y: number[];
  testX: number[][]; testY: number[];
  lr: number; maxIterations: number; tol: number;
  w1: number; w2: number; b: number;
  iteration: number;
  lossHistory: number[];
  converged: boolean; stopReason: string;
  testProbs: number[]; testPredictions: number[]; testAccuracy: number;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const safeLog = (p: number) => Math.log(Math.max(p, 1e-12));

const train = {
  X: [
    [-1.2, -0.9], [-0.8, -1.1], [-1.5, -0.7], [-1.1, -1.3], [-0.9, -0.6],
    [-0.7, -1.2], [-1.3, -1.0], [-1.0, -0.8],
    [1.1, 0.9], [0.8, 1.2], [1.4, 1.1], [0.9, 0.7],
    [1.2, 1.3], [0.6, 1.0], [1.3, 0.8], [1.0, 1.1],
  ],
  y: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
};
const test = {
  X: [[-1.0, -1.0], [1.0, 1.0], [-0.5, -0.4], [0.5, 0.6]],
  y: [0, 1, 0, 1],
};

export const logisticRegressionTutorial: TutorialDefinition<{ train: typeof train; test: typeof test }> = {
  id: 'logistic-regression',
  name: 'Logistic Regression',
  description:
    'Train σ(w·x + b) to separate two 2-D clusters via cross-entropy. ' +
    'Watch the decision boundary rotate as iterations proceed.',
  input: { train, test },
  buildChart: (rec: StructureRecorder) => {
    const trainLoop = new FlowChartBuilder<any, TypedScope<TrainState>>()
      .start('SeedParams', async (scope) => {
        scope.w1 = 0; scope.w2 = 0; scope.b = 0;
        scope.iteration = 0;
        scope.prevLoss = Infinity; scope.loss = Infinity;
        scope.lossHistory = [];
        scope.converged = false; scope.stopReason = '';
      }, 'seed-params', 'Initialise weights and bias to 0')
      .addFunction('Logits', async (scope) => {
        const X = scope.args.X, w1 = scope.w1, w2 = scope.w2, b = scope.b;
        scope.logits = X.map((row) => w1 * row[0] + w2 * row[1] + b);
      }, 'logits', 'z_i = w1·x1 + w2·x2 + b for every training point')
      .addFunction('Sigmoid', async (scope) => {
        scope.probs = scope.logits.map(sigmoid);
      }, 'sigmoid', 'Squash logits to probabilities via σ(z)')
      .addFunction('CrossEntropy', async (scope) => {
        const y = scope.args.y, p = scope.probs, n = y.length;
        let sum = 0;
        for (let i = 0; i < n; i++) sum += y[i] * safeLog(p[i]) + (1 - y[i]) * safeLog(1 - p[i]);
        scope.prevLoss = scope.loss;
        scope.loss = -sum / n;
        scope.lossHistory.push(scope.loss);
      }, 'cross-entropy', 'Binary cross-entropy averaged over samples')
      .addFunction('ComputeGradients', async (scope) => {
        const X = scope.args.X, y = scope.args.y, p = scope.probs, n = y.length;
        let g1 = 0, g2 = 0, gb = 0;
        for (let i = 0; i < n; i++) {
          const err = p[i] - y[i];
          g1 += err * X[i][0]; g2 += err * X[i][1]; gb += err;
        }
        scope.dw1 = g1 / n; scope.dw2 = g2 / n; scope.db = gb / n;
      }, 'compute-gradients', 'Chain rule through sigmoid simplifies to (p − y)·x')
      .addFunction('UpdateWeights', async (scope) => {
        const lr = scope.args.lr;
        scope.w1 = scope.w1 - lr * scope.dw1;
        scope.w2 = scope.w2 - lr * scope.dw2;
        scope.b = scope.b - lr * scope.db;
        scope.iteration = scope.iteration + 1;
      }, 'update-weights', 'One gradient step on (w1, w2, b)')
      .addFunction('CheckConvergence', async (scope) => {
        const tol = scope.args.tol, maxIter = scope.args.maxIterations;
        const improvement = Math.abs(scope.prevLoss - scope.loss);
        if (improvement < tol) {
          scope.converged = true;
          scope.stopReason = `loss change ${improvement.toExponential(2)} < tol ${tol}`;
          scope.$break(scope.stopReason); return;
        }
        if (scope.iteration >= maxIter) {
          scope.converged = false;
          scope.stopReason = `hit max iterations (${maxIter})`;
          scope.$break(scope.stopReason); return;
        }
      }, 'check-convergence', '$break when loss flattens or iteration cap is hit')
      .loopTo('logits')
      .build();

    return flowChart<LogRegState>('Init', async (scope) => {
      const { train: tr, test: te } = scope.$getArgs<{ train: typeof train; test: typeof test }>();
      scope.X = tr.X; scope.y = tr.y;
      scope.testX = te.X; scope.testY = te.y;
      scope.lr = 0.5; scope.maxIterations = 500; scope.tol = 1e-6;
    }, 'init', {
      description: 'Load 2-D points + binary labels, choose hyperparameters',
      structureRecorders: [rec],
    })
      .addSubFlowChartNext('train', trainLoop, 'Train', {
        inputMapper: (parent: TypedScope<LogRegState>) => ({
          args: {
            X: parent.X, y: parent.y,
            lr: parent.lr, maxIterations: parent.maxIterations, tol: parent.tol,
          },
        }),
        outputMapper: (sub: TrainState) => ({
          w1: sub.w1, w2: sub.w2, b: sub.b,
          iteration: sub.iteration,
          lossHistory: sub.lossHistory,
          converged: sub.converged,
          stopReason: sub.stopReason,
        }),
      })
      .addFunction('PredictTest', async (scope) => {
        const w1 = scope.w1, w2 = scope.w2, b = scope.b;
        scope.testProbs = scope.testX.map((row) => sigmoid(w1 * row[0] + w2 * row[1] + b));
        scope.testPredictions = scope.testProbs.map((p) => (p >= 0.5 ? 1 : 0));
      }, 'predict-test', 'Apply learned σ(w·x + b), threshold at 0.5')
      .addFunction('Evaluate', async (scope) => {
        const n = scope.testY.length;
        let correct = 0;
        for (let i = 0; i < n; i++) if (scope.testPredictions[i] === scope.testY[i]) correct++;
        scope.testAccuracy = correct / n;
        console.log(
          `Learned w=(${scope.w1.toFixed(3)}, ${scope.w2.toFixed(3)}), b=${scope.b.toFixed(3)} ` +
          `after ${scope.iteration} iters (${scope.stopReason})`,
        );
        console.log(`Test accuracy: ${(scope.testAccuracy * 100).toFixed(1)}% (${correct}/${n})`);
      }, 'evaluate', 'Report parameters + classification accuracy')
      .build();
  },
};
