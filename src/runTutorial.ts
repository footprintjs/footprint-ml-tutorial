import { FlowChartExecutor } from 'footprintjs';
import { createTraceBundle } from 'footprint-explainable-ui/flowchart';

import type { TutorialDefinition, TutorialRun } from './types.ts';

export async function runTutorial(tutorial: TutorialDefinition): Promise<TutorialRun> {
  const trace = createTraceBundle();
  const chart = tutorial.buildChart(trace.structure.recorder);
  const executor = new FlowChartExecutor(chart);
  trace.attachTo(executor);
  executor.enableNarrative();

  const logs: string[] = [];
  const originalConsoleLog = console.log;
  console.log = (...args: unknown[]) => {
    logs.push(args.map((a) => (typeof a === 'string' ? a : JSON.stringify(a))).join(' '));
    originalConsoleLog.apply(console, args);
  };

  try {
    await executor.run({
      input: tutorial.input,
      maxDepth: tutorial.maxDepth ?? 5000,
    });
  } finally {
    console.log = originalConsoleLog;
  }

  return {
    id: tutorial.id,
    name: tutorial.name,
    description: tutorial.description,
    trace,
    executor,
    spec: chart.buildTimeStructure,
    runtimeSnapshot: executor.getSnapshot(),
    narrativeEntries: executor.getNarrativeEntries(),
    logs,
  };
}
