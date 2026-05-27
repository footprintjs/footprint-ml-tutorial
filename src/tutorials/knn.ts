/**
 * K-Nearest Neighbours — for each test point, find the k closest training
 * points and vote. Lazy learning: no training phase.
 */
import { flowChart, FlowChartBuilder, type TypedScope } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface PerPointInputs {
  XTrain: number[][]; yTrain: number[];
  XTest: number[][]; yTest: number[];
  k: number;
}
interface PerPointState {
  args: PerPointInputs;
  testIdx: number;
  currentPoint: number[];
  distances: { idx: number; dist: number; label: number }[];
  sorted: { idx: number; dist: number; label: number }[];
  kNearest: { idx: number; dist: number; label: number }[];
  voteCounts: number[];
  prediction: number;
  predictions: number[];
  predictionReasons: string[];
  done: boolean;
}
interface KNNState {
  XTrain: number[][]; yTrain: number[];
  XTest: number[][]; yTest: number[];
  k: number; numClasses: number;
  predictions: number[];
  predictionReasons: string[];
  accuracy: number;
  correctCount: number;
}

const euclid = (a: number[], b: number[]) =>
  Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2);

const train = {
  X: [
    [0, 0], [0.2, 0.1], [-0.1, 0.2],
    [3, 3], [3.1, 2.9], [2.8, 3.1],
    [-3, 3], [-2.9, 2.8], [-3.1, 3.2],
  ],
  y: [0, 0, 0, 1, 1, 1, 2, 2, 2],
};
const test = {
  X: [[0.1, 0.0], [3.0, 3.0], [-3.0, 3.0], [1.5, 1.5]],
  y: [0, 1, 2, 1], // last point is ambiguous on purpose
};

export const knnTutorial: TutorialDefinition<{ dataset: { train: typeof train; test: typeof test; k: number } }> = {
  id: 'knn',
  name: 'K-Nearest Neighbours',
  description:
    'For each test point: compute distances → sort → take top k → vote. ' +
    'Scrub between test points to see exactly which neighbours drove each call.',
  input: { dataset: { train, test, k: 3 } },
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
      .addFunction('ComputeDistances', async (scope) => {
        const X = scope.args.XTrain, y = scope.args.yTrain, p = scope.currentPoint;
        scope.distances = X.map((row, idx) => ({
          idx, dist: euclid(row, p), label: y[idx],
        }));
      }, 'compute-distances', 'Euclidean distance from test point to every training point')
      .addFunction('SortByDistance', async (scope) => {
        scope.sorted = [...scope.distances].sort((a, b) => a.dist - b.dist);
      }, 'sort-by-distance', 'Sort training points by distance (nearest first)')
      .addFunction('SelectKNearest', async (scope) => {
        scope.kNearest = scope.sorted.slice(0, scope.args.k);
      }, 'select-k-nearest', 'Take the k closest training points')
      .addFunction('VoteMajority', async (scope) => {
        const numClasses = Math.max(...scope.args.yTrain) + 1;
        const counts = new Array(numClasses).fill(0);
        for (const n of scope.kNearest) counts[n.label]++;
        scope.voteCounts = counts;
        let argmax = 0, best = counts[0];
        for (let c = 1; c < counts.length; c++) {
          if (counts[c] > best) { best = counts[c]; argmax = c; }
        }
        scope.prediction = argmax;
        scope.predictions.push(argmax);
        scope.predictionReasons.push(
          `votes=[${counts.join(',')}] → class ${argmax} ` +
          `(neighbours: ${scope.kNearest.map((n) => `#${n.idx}/c${n.label}`).join(', ')})`,
        );
      }, 'vote-majority', 'Argmax of class vote tally among the k nearest neighbours')
      .addFunction('NextOrDone', async (scope) => {
        if (scope.testIdx >= scope.args.XTest.length - 1) {
          scope.done = true;
          scope.$break('all test points classified'); return;
        }
        scope.testIdx = scope.testIdx + 1;
      }, 'next-or-done', '$break when no more test points remain')
      .loopTo('pick-test-point')
      .build();

    return flowChart<KNNState>('Init', async (scope) => {
      const { dataset } = scope.$getArgs<{ dataset: { train: typeof train; test: typeof test; k: number } }>();
      scope.XTrain = dataset.train.X; scope.yTrain = dataset.train.y;
      scope.XTest = dataset.test.X; scope.yTest = dataset.test.y;
      scope.k = dataset.k;
      scope.numClasses = Math.max(...dataset.train.y) + 1;
    }, 'init', {
      description: 'Load training set, test set, and k',
      structureRecorders: [rec],
    })
      .addSubFlowChartNext('classify', perPointLoop, 'ClassifyAll', {
        inputMapper: (parent: TypedScope<KNNState>) => ({
          args: {
            XTrain: parent.XTrain, yTrain: parent.yTrain,
            XTest: parent.XTest, yTest: parent.yTest,
            k: parent.k,
          },
        }),
        outputMapper: (sub: PerPointState) => ({
          predictions: sub.predictions,
          predictionReasons: sub.predictionReasons,
        }),
      })
      .addFunction('Evaluate', async (scope) => {
        let correct = 0;
        for (let i = 0; i < scope.yTest.length; i++) {
          if (scope.predictions[i] === scope.yTest[i]) correct++;
        }
        scope.correctCount = correct;
        scope.accuracy = correct / scope.yTest.length;
        console.log(`Classified ${scope.yTest.length} test points with k=${scope.k}`);
        scope.predictions.forEach((p, i) => {
          const mark = p === scope.yTest[i] ? 'OK ' : 'XX ';
          console.log(`${mark}point ${i}: pred=${p} true=${scope.yTest[i]}  ${scope.predictionReasons[i]}`);
        });
        console.log(`Accuracy: ${(scope.accuracy * 100).toFixed(1)}% (${correct}/${scope.yTest.length})`);
      }, 'evaluate', 'Compare predictions to ground truth and report accuracy')
      .build();
  },
};
