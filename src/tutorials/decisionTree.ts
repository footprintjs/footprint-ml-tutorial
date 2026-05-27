/**
 * Decision Tree (single split / stump) — pick the (feature, threshold)
 * with the highest information gain, then route test points through it
 * via decide() so the narrative captures the evidence.
 */
import { flowChart, decide } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface SplitEval {
  feature: number; threshold: number;
  leftLabel: number; rightLabel: number;
  leftCount: number; rightCount: number;
  gain: number;
}
interface DTState {
  X: number[][]; y: number[];
  testX: number[][]; testY: number[];
  classCount0: number; classCount1: number;
  baseEntropy: number;
  candidateFeatures: number[];
  candidateThresholds: number[][];
  splitEvaluations: SplitEval[];
  bestSplit: SplitEval;
  leftLabel: number; rightLabel: number;
  testFeatureValue: number;
  testPrediction: number;
  testPredictions: number[];
  testReasons: string[];
  accuracy: number;
}

const entropy = (p: number) => {
  if (p <= 0 || p >= 1) return 0;
  return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
};
const majorityClass = (labels: number[]): number => {
  if (labels.length === 0) return 0;
  let n0 = 0, n1 = 0;
  for (const l of labels) (l === 0 ? n0++ : n1++);
  return n1 > n0 ? 1 : 0;
};
const midpoints = (values: number[]): number[] => {
  const sorted = [...new Set(values)].sort((a, b) => a - b);
  const mids: number[] = [];
  for (let i = 0; i < sorted.length - 1; i++) mids.push((sorted[i] + sorted[i + 1]) / 2);
  return mids;
};

const train = {
  X: [
    [1.0, 0.5], [1.2, 1.0], [0.8, 1.3], [1.5, 0.7], [2.0, 1.1], [1.8, 0.4],
    [3.0, 2.5], [3.5, 2.8], [4.0, 3.0], [3.2, 2.6], [3.8, 3.1], [4.2, 2.9],
  ],
  y: [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
};
const test = {
  X: [[1.5, 1.0], [3.5, 2.5], [2.4, 1.4], [3.0, 1.5]],
  y: [0, 1, 0, 1],
};

export const decisionTreeTutorial: TutorialDefinition<{ train: typeof train; test: typeof test }> = {
  id: 'decision-tree',
  name: 'Decision Tree (Stump)',
  description:
    'Pick the best (feature, threshold) split by information gain, ' +
    'then route every test point through it using decide()-captured evidence.',
  input: { train, test },
  buildChart: (rec: StructureRecorder) =>
    flowChart<DTState>('Init', async (scope) => {
      const { train: tr, test: te } = scope.$getArgs<{ train: typeof train; test: typeof test }>();
      scope.X = tr.X; scope.y = tr.y;
      scope.testX = te.X; scope.testY = te.y;
      scope.testPredictions = [];
      scope.testReasons = [];
    }, 'init', {
      description: 'Load training and test data',
      structureRecorders: [rec],
    })
      .addFunction('ComputeBaseEntropy', async (scope) => {
        const y = scope.y, n = y.length;
        let n1 = 0; for (const yi of y) if (yi === 1) n1++;
        scope.classCount0 = n - n1;
        scope.classCount1 = n1;
        scope.baseEntropy = entropy(n1 / n);
      }, 'compute-base-entropy', 'Entropy of the root node before any split')
      .addFunction('EnumerateCandidates', async (scope) => {
        const X = scope.X;
        const numFeatures = X[0].length;
        scope.candidateFeatures = Array.from({ length: numFeatures }, (_, i) => i);
        scope.candidateThresholds = scope.candidateFeatures.map((f) =>
          midpoints(X.map((row) => row[f])),
        );
      }, 'enumerate-candidates', 'For each feature, pick threshold midpoints between sorted values')
      .addFunction('EvaluateAllSplits', async (scope) => {
        const X = scope.X, y = scope.y, n = y.length;
        const base = scope.baseEntropy;
        const evals: SplitEval[] = [];
        for (const f of scope.candidateFeatures) {
          for (const t of scope.candidateThresholds[f]) {
            const leftLabels: number[] = [], rightLabels: number[] = [];
            for (let i = 0; i < n; i++) {
              (X[i][f] <= t ? leftLabels : rightLabels).push(y[i]);
            }
            if (leftLabels.length === 0 || rightLabels.length === 0) continue;
            const pL = leftLabels.filter((l) => l === 1).length / leftLabels.length;
            const pR = rightLabels.filter((l) => l === 1).length / rightLabels.length;
            const childEntropy =
              (leftLabels.length / n) * entropy(pL) +
              (rightLabels.length / n) * entropy(pR);
            evals.push({
              feature: f, threshold: t,
              leftLabel: majorityClass(leftLabels),
              rightLabel: majorityClass(rightLabels),
              leftCount: leftLabels.length,
              rightCount: rightLabels.length,
              gain: base - childEntropy,
            });
          }
        }
        scope.splitEvaluations = evals;
      }, 'evaluate-all-splits', 'Compute info gain for every (feature, threshold) candidate')
      .addFunction('PickBestSplit', async (scope) => {
        const evals = scope.splitEvaluations;
        let best = evals[0];
        for (const e of evals) if (e.gain > best.gain) best = e;
        scope.bestSplit = best;
        scope.leftLabel = best.leftLabel;
        scope.rightLabel = best.rightLabel;
      }, 'pick-best-split', 'Argmax over candidates by information gain')
      .addFunction('ApplySplit', async (scope) => {
        const { feature, threshold, leftLabel, rightLabel, gain, leftCount, rightCount } = scope.bestSplit;
        console.log(
          `Best split: x[${feature}] <= ${threshold.toFixed(3)} ` +
          `(gain=${gain.toFixed(4)}, left=${leftCount}/c${leftLabel}, right=${rightCount}/c${rightLabel})`,
        );
        for (let i = 0; i < scope.testX.length; i++) {
          const val = scope.testX[i][feature];
          const pred = val <= threshold ? leftLabel : rightLabel;
          scope.testPredictions.push(pred);
          scope.testReasons.push(
            `x[${feature}]=${val} ${val <= threshold ? '<=' : '>'} ${threshold.toFixed(3)} → class ${pred}`,
          );
        }
      }, 'apply-split', 'Route every test point through the learned split')
      .addDeciderFunction('ClassifyFirstTestPoint', (scope) => {
        const sp = scope.bestSplit;
        scope.testFeatureValue = scope.testX[0][sp.feature];
        return decide(scope, [
          {
            when: (s) => s.testFeatureValue <= sp.threshold,
            then: 'left',
            label: `x[${sp.feature}] <= ${sp.threshold.toFixed(3)} → class ${sp.leftLabel}`,
          },
          {
            when: (s) => s.testFeatureValue > sp.threshold,
            then: 'right',
            label: `x[${sp.feature}] > ${sp.threshold.toFixed(3)} → class ${sp.rightLabel}`,
          },
        ], 'left');
      }, 'classify-first-test-point', 'Demo: route test[0] through the split with decide()-captured evidence')
        .addFunctionBranch('left', 'PredictLeft', async (scope) => {
          scope.testPrediction = scope.leftLabel;
        }, 'Output left-bucket majority class')
        .addFunctionBranch('right', 'PredictRight', async (scope) => {
          scope.testPrediction = scope.rightLabel;
        }, 'Output right-bucket majority class')
        .setDefault('left')
        .end()
      .addFunction('ReportResults', async (scope) => {
        let correct = 0;
        for (let i = 0; i < scope.testY.length; i++) {
          if (scope.testPredictions[i] === scope.testY[i]) correct++;
        }
        scope.accuracy = correct / scope.testY.length;
        scope.testPredictions.forEach((p, i) => {
          const mark = p === scope.testY[i] ? 'OK ' : 'XX ';
          console.log(`${mark}test[${i}]: ${scope.testReasons[i]} (true=${scope.testY[i]})`);
        });
        console.log(`Accuracy: ${(scope.accuracy * 100).toFixed(1)}% (${correct}/${scope.testY.length})`);
      }, 'report-results', 'Compare predictions to ground truth and report accuracy')
      .build(),
};
