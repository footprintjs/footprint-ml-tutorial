/**
 * Linear Regression with Batch Gradient Descent.
 *
 * Each iteration of the training subflow produces a scrubbable frame for
 * Predict → Loss → Gradients → Update → CheckConvergence. Watch `w`, `b`,
 * `loss`, and `lossHistory` evolve in the explainable-ui slider.
 */
import { flowChart, FlowChartBuilder, type TypedScope } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface TrainInputs {
  X: number[]; y: number[];
  lr: number; maxIterations: number; tol: number;
}
interface TrainState {
  args: TrainInputs;
  w: number; b: number;
  iteration: number;
  predictions: number[]; residuals: number[];
  loss: number; prevLoss: number;
  dw: number; db: number;
  lossHistory: number[];
  converged: boolean; stopReason: string;
}
interface LinRegState {
  X: number[]; y: number[];
  testX: number[]; testY: number[];
  lr: number; maxIterations: number; tol: number;
  w: number; b: number;
  iteration: number;
  lossHistory: number[];
  converged: boolean; stopReason: string;
  testPredictions: number[]; testMSE: number;
}

const train = {
  X: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  y: [1.1, 3.0, 4.9, 7.2, 8.8, 11.1, 13.2, 14.7, 17.2, 18.9],
};
const test = { X: [10, 11], y: [20.8, 23.1] };

export const linearRegressionTutorial: TutorialDefinition<{ train: typeof train; test: typeof test }> = {
  id: 'linear-regression',
  name: 'Linear Regression',
  description:
    'Fit y = w·x + b on noisy data with batch gradient descent. ' +
    'Scrub the slider to watch the line settle onto the data.',
  input: { train, test },
  buildChart: (rec: StructureRecorder) => {
    // Inner subflow does NOT attach the recorder — the parent's mount event
    // carries the subflow's full structure via `subflowSpec`.
    const trainLoop = new FlowChartBuilder<any, TypedScope<TrainState>>()
      .start('SeedParams', async (scope) => {
        scope.w = 0; scope.b = 0;
        scope.iteration = 0;
        scope.prevLoss = Infinity; scope.loss = Infinity;
        scope.lossHistory = [];
        scope.converged = false; scope.stopReason = '';
      }, 'seed-params', 'Initialise w=0, b=0, empty loss history')
      .addFunction('Predict', async (scope) => {
        const w = scope.w, b = scope.b;
        scope.predictions = scope.args.X.map((x) => w * x + b);
      }, 'predict', 'Forward pass: y_hat = w·x + b for every training point')
      .addFunction('ComputeLoss', async (scope) => {
        const X = scope.args.X, y = scope.args.y, n = X.length;
        const residuals = scope.predictions.map((p, i) => p - y[i]);
        scope.residuals = residuals;
        scope.prevLoss = scope.loss;
        scope.loss = residuals.reduce((s, r) => s + r * r, 0) / n;
        scope.lossHistory.push(scope.loss);
      }, 'compute-loss', 'Mean squared error of current predictions')
      .addFunction('ComputeGradients', async (scope) => {
        const X = scope.args.X, n = X.length, r = scope.residuals;
        scope.dw = (2 / n) * r.reduce((s, ri, i) => s + ri * X[i], 0);
        scope.db = (2 / n) * r.reduce((s, ri) => s + ri, 0);
      }, 'compute-gradients', 'Partial derivatives of MSE w.r.t. w and b')
      .addFunction('UpdateWeights', async (scope) => {
        const lr = scope.args.lr;
        scope.w = scope.w - lr * scope.dw;
        scope.b = scope.b - lr * scope.db;
        scope.iteration = scope.iteration + 1;
      }, 'update-weights', 'Take one gradient-descent step on w and b')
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
      }, 'check-convergence', '$break when loss has converged or iteration cap is hit')
      .loopTo('predict')
      .build();

    return flowChart<LinRegState>('Init', async (scope) => {
      const { train: tr, test: te } = scope.$getArgs<{ train: typeof train; test: typeof test }>();
      scope.X = tr.X; scope.y = tr.y;
      scope.testX = te.X; scope.testY = te.y;
      scope.lr = 0.02;
      scope.maxIterations = 500;
      scope.tol = 1e-6;
    }, 'init', {
      description: 'Load data and choose learning rate / stopping criteria',
      structureRecorders: [rec],
    })
      .addSubFlowChartNext('train', trainLoop, 'Train', {
        inputMapper: (parent: TypedScope<LinRegState>) => ({
          args: {
            X: parent.X, y: parent.y,
            lr: parent.lr, maxIterations: parent.maxIterations, tol: parent.tol,
          },
        }),
        outputMapper: (sub: TrainState) => ({
          w: sub.w, b: sub.b,
          iteration: sub.iteration,
          lossHistory: sub.lossHistory,
          converged: sub.converged,
          stopReason: sub.stopReason,
        }),
      })
      .addFunction('PredictTest', async (scope) => {
        const w = scope.w, b = scope.b;
        scope.testPredictions = scope.testX.map((x) => w * x + b);
      }, 'predict-test', 'Apply the trained model to held-out points')
      .addFunction('Evaluate', async (scope) => {
        const n = scope.testY.length;
        const sqErr = scope.testPredictions.reduce((s, p, i) => s + (p - scope.testY[i]) ** 2, 0);
        scope.testMSE = sqErr / n;
        console.log(
          `Learned w=${scope.w.toFixed(4)}, b=${scope.b.toFixed(4)} ` +
          `after ${scope.iteration} iters (${scope.stopReason})`,
        );
        console.log(`Test MSE: ${scope.testMSE.toFixed(6)}`);
      }, 'evaluate', 'Report final parameters and test-set MSE')
      .build();
  },
};
