import { linearRegressionTutorial } from './linearRegression.ts';
import { logisticRegressionTutorial } from './logisticRegression.ts';
import { kmeansTutorial } from './kmeans.ts';
import { knnTutorial } from './knn.ts';
import { decisionTreeTutorial } from './decisionTree.ts';
import { naiveBayesTutorial } from './naiveBayes.ts';

import type { TutorialDefinition } from '../types.ts';

export const tutorials: TutorialDefinition[] = [
  linearRegressionTutorial,
  logisticRegressionTutorial,
  kmeansTutorial,
  knnTutorial,
  decisionTreeTutorial,
  naiveBayesTutorial,
];

export const tutorialsById: Record<string, TutorialDefinition> = Object.fromEntries(
  tutorials.map((t) => [t.id, t]),
);
