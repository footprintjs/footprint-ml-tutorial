/**
 * K-Means Clustering — alternate assignment ↔ update until centroids stop
 * moving. We seed centroids deliberately suboptimally so the explainable-ui
 * shows a few iterations of movement.
 */
import { flowChart, FlowChartBuilder, type TypedScope } from 'footprintjs';

import type { StructureRecorder, TutorialDefinition } from '../types.ts';

interface ClusterInputs {
  X: number[][]; k: number;
  maxIterations: number; tol: number;
  initialCentroids: number[][];
}
interface ClusterState {
  args: ClusterInputs;
  iteration: number;
  centroids: number[][]; prevCentroids: number[][];
  assignments: number[];
  shift: number; shiftHistory: number[];
  converged: boolean; stopReason: string;
}
interface KMeansState {
  X: number[][]; k: number;
  maxIterations: number; tol: number;
  initialCentroids: number[][];
  centroids: number[][]; assignments: number[];
  iteration: number; shiftHistory: number[];
  converged: boolean; stopReason: string;
  inertia: number; clusterSizes: number[];
}

const sqDist = (a: number[], b: number[]) =>
  (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

const X = [
  [0.0, 0.1], [0.2, -0.1], [-0.1, 0.0], [0.1, 0.2], [-0.2, 0.1],
  [5.0, 5.1], [5.2, 4.9], [4.9, 5.0], [5.1, 5.2], [4.8, 5.1],
  [5.0, 0.0], [5.1, -0.1], [4.9, 0.2], [5.2, 0.1], [4.8, -0.2],
];
const initialCentroids = [[0, 3], [3, 0], [3, 3]];

export const kmeansTutorial: TutorialDefinition<{ dataset: { X: number[][]; k: number; initialCentroids: number[][] } }> = {
  id: 'kmeans',
  name: 'K-Means Clustering',
  description:
    'Partition points into k clusters by alternating assignment and centroid update. ' +
    'Initial centroids are intentionally bad so iterations are visible in the slider.',
  input: { dataset: { X, k: 3, initialCentroids } },
  buildChart: (rec: StructureRecorder) => {
    const clusterLoop = new FlowChartBuilder<any, TypedScope<ClusterState>>()
      .start('SeedCentroids', async (scope) => {
        scope.iteration = 0;
        scope.centroids = scope.args.initialCentroids.map((c) => [...c]);
        scope.prevCentroids = scope.centroids.map((c) => [...c]);
        scope.assignments = new Array(scope.args.X.length).fill(-1);
        scope.shift = Infinity;
        scope.shiftHistory = [];
        scope.converged = false; scope.stopReason = '';
      }, 'seed-centroids', 'Copy initial centroids into mutable state')
      .addFunction('AssignClusters', async (scope) => {
        const X = scope.args.X, centroids = scope.centroids;
        scope.assignments = X.map((x) => {
          let best = 0, bestDist = sqDist(x, centroids[0]);
          for (let j = 1; j < centroids.length; j++) {
            const d = sqDist(x, centroids[j]);
            if (d < bestDist) { bestDist = d; best = j; }
          }
          return best;
        });
      }, 'assign-clusters', 'Each point gets the index of its nearest centroid')
      .addFunction('UpdateCentroids', async (scope) => {
        const X = scope.args.X, k = scope.args.k;
        const assignments = scope.assignments;
        // Snapshot prev as plain arrays BEFORE any writes — `scope.centroids`
        // is a proxy view and would otherwise read the new value back.
        const prev: number[][] = scope.centroids.map((c) => [c[0], c[1]]);
        const sums: number[][] = Array.from({ length: k }, () => [0, 0]);
        const counts = new Array(k).fill(0);
        for (let i = 0; i < X.length; i++) {
          const c = assignments[i];
          sums[c][0] += X[i][0]; sums[c][1] += X[i][1]; counts[c]++;
        }
        const next = sums.map((s, j) => counts[j] > 0
          ? [s[0] / counts[j], s[1] / counts[j]]
          : [...prev[j]],
        );
        let maxShift = 0;
        for (let j = 0; j < k; j++) {
          const d = Math.sqrt(sqDist(prev[j], next[j]));
          if (d > maxShift) maxShift = d;
        }
        scope.prevCentroids = prev;
        scope.centroids = next;
        scope.shift = maxShift;
        scope.shiftHistory.push(maxShift);
        scope.iteration = scope.iteration + 1;
      }, 'update-centroids', 'Each centroid moves to the mean of its assigned points')
      .addFunction('CheckConvergence', async (scope) => {
        const tol = scope.args.tol, maxIter = scope.args.maxIterations;
        if (scope.shift < tol) {
          scope.converged = true;
          scope.stopReason = `max centroid shift ${scope.shift.toExponential(2)} < tol ${tol}`;
          scope.$break(scope.stopReason); return;
        }
        if (scope.iteration >= maxIter) {
          scope.converged = false;
          scope.stopReason = `hit max iterations (${maxIter})`;
          scope.$break(scope.stopReason); return;
        }
      }, 'check-convergence', '$break when centroids stop moving or iteration cap is hit')
      .loopTo('assign-clusters')
      .build();

    return flowChart<KMeansState>('Init', async (scope) => {
      const { dataset } = scope.$getArgs<{ dataset: { X: number[][]; k: number; initialCentroids: number[][] } }>();
      scope.X = dataset.X;
      scope.k = dataset.k;
      scope.initialCentroids = dataset.initialCentroids;
      scope.maxIterations = 50;
      scope.tol = 1e-6;
    }, 'init', {
      description: 'Load points and choose k + stopping criteria',
      structureRecorders: [rec],
    })
      .addSubFlowChartNext('cluster', clusterLoop, 'Cluster', {
        inputMapper: (parent: TypedScope<KMeansState>) => ({
          args: {
            X: parent.X, k: parent.k,
            initialCentroids: parent.initialCentroids,
            maxIterations: parent.maxIterations, tol: parent.tol,
          },
        }),
        outputMapper: (sub: ClusterState) => ({
          centroids: sub.centroids,
          assignments: sub.assignments,
          iteration: sub.iteration,
          shiftHistory: sub.shiftHistory,
          converged: sub.converged,
          stopReason: sub.stopReason,
        }),
      })
      .addFunction('ReportClusters', async (scope) => {
        const k = scope.k;
        const sizes = new Array(k).fill(0);
        for (const a of scope.assignments) sizes[a]++;
        scope.clusterSizes = sizes;
        let inertia = 0;
        for (let i = 0; i < scope.X.length; i++) {
          inertia += sqDist(scope.X[i], scope.centroids[scope.assignments[i]]);
        }
        scope.inertia = inertia;
        console.log(`Converged in ${scope.iteration} iters (${scope.stopReason})`);
        scope.centroids.forEach((c, j) => {
          console.log(`Cluster ${j}: centroid=(${c[0].toFixed(3)}, ${c[1].toFixed(3)}) size=${sizes[j]}`);
        });
        console.log(`Inertia: ${inertia.toFixed(4)}`);
      }, 'report-clusters', 'Summarise final centroids, sizes, and inertia')
      .build();
  },
};
