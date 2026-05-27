/**
 * Gaussian Naive Bayes — combine class priors with per-feature Gaussian
 * likelihoods (assuming feature independence given the class) for
 * argmax-class classification.
 */
import { flowChart, FlowChartBuilder, type TypedScope } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface PerPointInputs {
  XTest: number[][]; yTest: number[];
  classPriors: number[];
  featureMeans: number[][];
  featureVars: number[][];
}
interface PerPointState {
  args: PerPointInputs;
  testIdx: number;
  currentPoint: number[];
  logPosteriors: number[];
  prediction: number;
  predictions: number[];
  predictionReasons: string[];
  done: boolean;
}
interface NBState {
  X: number[][]; y: number[];
  testX: number[][]; testY: number[];
  numClasses: number; numFeatures: number;
  classCounts: number[]; classPriors: number[];
  featureMeans: number[][]; featureVars: number[][];
  predictions: number[]; predictionReasons: string[];
  accuracy: number;
}

const logGaussian = (x: number, mean: number, variance: number): number => {
  const v = Math.max(variance, 1e-9);
  return -0.5 * Math.log(2 * Math.PI * v) - ((x - mean) ** 2) / (2 * v);
};

const train = {
  X: [
    [0, 0], [0.2, 0.1], [-0.1, 0.2], [0.05, -0.05],
    [3, 3], [3.1, 2.9], [2.8, 3.1], [3.05, 2.95],
    [-3, 3], [-2.9, 2.8], [-3.1, 3.2], [-3.05, 3.05],
  ],
  y: [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
};
const test = {
  X: [[0.1, 0.0], [3.0, 3.0], [-3.0, 3.0], [0.5, 0.4]],
  y: [0, 1, 2, 0],
};

export const naiveBayesTutorial: TutorialDefinition<{ train: typeof train; test: typeof test }> = {
  id: 'naive-bayes',
  name: 'Gaussian Naive Bayes',
  description:
    'Compute class priors + per-feature per-class mean/variance once, ' +
    'then score each test point as log-prior + Σ log-Gaussian-likelihood.',
  input: { train, test },
  buildChart: (rec: StructureRecorder) => {
    const perPointLoop = new FlowChartBuilder<any, TypedScope<PerPointState>>()
      .start('PickTestPoint', async (scope) => {
        if (scope.testIdx === undefined) {
          scope.testIdx = 0;
          scope.predictions = [];
          scope.predictionReasons = [];
        }
        scope.currentPoint = scope.args.XTest[scope.testIdx];
      }, 'pick-test-point', 'Advance to the next test point in the queue')
      .addFunction('LogPriors', async (scope) => {
        scope.logPosteriors = scope.args.classPriors.map((p) => Math.log(Math.max(p, 1e-12)));
      }, 'log-priors', 'Initialise log-posterior with log P(class)')
      .addFunction('AddLogLikelihoods', async (scope) => {
        const x = scope.currentPoint;
        const means = scope.args.featureMeans, vars_ = scope.args.featureVars;
        const numClasses = means.length, numFeatures = x.length;
        const updated = scope.logPosteriors.slice();
        for (let c = 0; c < numClasses; c++) {
          for (let f = 0; f < numFeatures; f++) {
            updated[c] += logGaussian(x[f], means[c][f], vars_[c][f]);
          }
        }
        scope.logPosteriors = updated;
      }, 'add-log-likelihoods', 'Accumulate Σ_f log N(x_f; μ_{c,f}, σ²_{c,f}) per class')
      .addFunction('ArgmaxClass', async (scope) => {
        let best = 0, bestScore = scope.logPosteriors[0];
        for (let c = 1; c < scope.logPosteriors.length; c++) {
          if (scope.logPosteriors[c] > bestScore) {
            bestScore = scope.logPosteriors[c]; best = c;
          }
        }
        scope.prediction = best;
        scope.predictions.push(best);
        const scores = scope.logPosteriors.map((v) => v.toFixed(2)).join(', ');
        scope.predictionReasons.push(`logPosteriors=[${scores}] → class ${best}`);
      }, 'argmax-class', 'Pick the class with the highest log-posterior')
      .addFunction('NextOrDone', async (scope) => {
        if (scope.testIdx >= scope.args.XTest.length - 1) {
          scope.done = true;
          scope.$break('all test points classified'); return;
        }
        scope.testIdx = scope.testIdx + 1;
      }, 'next-or-done', '$break when no more test points remain')
      .loopTo('pick-test-point')
      .build();

    return flowChart<NBState>('Init', async (scope) => {
      const { train: tr, test: te } = scope.$getArgs<{ train: typeof train; test: typeof test }>();
      scope.X = tr.X; scope.y = tr.y;
      scope.testX = te.X; scope.testY = te.y;
      scope.numClasses = Math.max(...tr.y) + 1;
      scope.numFeatures = tr.X[0].length;
    }, 'init', {
      description: 'Load training set, test set, derive class + feature counts',
      structureRecorders: [rec],
    })
      .addFunction('ComputeClassPriors', async (scope) => {
        const n = scope.y.length;
        const counts = new Array(scope.numClasses).fill(0);
        for (const yi of scope.y) counts[yi]++;
        scope.classCounts = counts;
        scope.classPriors = counts.map((c) => c / n);
      }, 'compute-class-priors', 'prior(c) = (samples in class c) / (total samples)')
      .addFunction('ComputeFeatureStats', async (scope) => {
        const numClasses = scope.numClasses, numFeatures = scope.numFeatures;
        const X = scope.X, y = scope.y;
        const means: number[][] = Array.from({ length: numClasses }, () =>
          new Array(numFeatures).fill(0),
        );
        const vars_: number[][] = Array.from({ length: numClasses }, () =>
          new Array(numFeatures).fill(0),
        );
        for (let c = 0; c < numClasses; c++) {
          const rows = X.filter((_, i) => y[i] === c);
          for (let f = 0; f < numFeatures; f++) {
            const col = rows.map((r) => r[f]);
            const m = col.reduce((s, v) => s + v, 0) / col.length;
            const v = col.reduce((s, x) => s + (x - m) ** 2, 0) / col.length;
            means[c][f] = m; vars_[c][f] = v;
          }
        }
        scope.featureMeans = means;
        scope.featureVars = vars_;
      }, 'compute-feature-stats', 'Per-class per-feature mean and variance (MLE)')
      .addSubFlowChartNext('classify', perPointLoop, 'ClassifyAll', {
        inputMapper: (parent: TypedScope<NBState>) => ({
          args: {
            XTest: parent.testX, yTest: parent.testY,
            classPriors: parent.classPriors,
            featureMeans: parent.featureMeans,
            featureVars: parent.featureVars,
          },
        }),
        outputMapper: (sub: PerPointState) => ({
          predictions: sub.predictions,
          predictionReasons: sub.predictionReasons,
        }),
      })
      .addFunction('Evaluate', async (scope) => {
        let correct = 0;
        for (let i = 0; i < scope.testY.length; i++) {
          if (scope.predictions[i] === scope.testY[i]) correct++;
        }
        scope.accuracy = correct / scope.testY.length;
        console.log('Class priors: ' + scope.classPriors.map((p) => p.toFixed(3)).join(', '));
        scope.predictions.forEach((p, i) => {
          const mark = p === scope.testY[i] ? 'OK ' : 'XX ';
          console.log(`${mark}point ${i}: pred=${p} true=${scope.testY[i]}  ${scope.predictionReasons[i]}`);
        });
        console.log(`Accuracy: ${(scope.accuracy * 100).toFixed(1)}% (${correct}/${scope.testY.length})`);
      }, 'evaluate', 'Report priors, per-point predictions and accuracy')
      .build();
  },
};
