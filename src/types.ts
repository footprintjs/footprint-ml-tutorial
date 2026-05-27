import type { FlowChart, FlowChartExecutor } from 'footprintjs';
import type { TraceBundle } from 'footprint-explainable-ui/flowchart';

/** Build-time recorder consumed by tutorial flowChart() calls. */
export type StructureRecorder = TraceBundle['structure']['recorder'];

export interface TutorialDefinition<TInput = unknown> {
  /** URL-safe id, used for routing and CLI lookup. */
  id: string;
  /** Display name in the sidebar. */
  name: string;
  /** One-line description shown above the chart. */
  description: string;
  /** Builds the chart with the structure recorder wired into the parent (and any subflow) builder. */
  buildChart: (structureRecorder: StructureRecorder) => FlowChart<any, any>;
  /** Input passed to executor.run({ input }). */
  input: TInput;
  /** Override traversal depth cap. Default 5000. */
  maxDepth?: number;
}

export interface TutorialRun {
  id: string;
  name: string;
  description: string;
  trace: TraceBundle;
  executor: FlowChartExecutor<any, any>;
  spec: unknown;
  runtimeSnapshot: unknown;
  narrativeEntries: ReturnType<FlowChartExecutor<any, any>['getNarrativeEntries']>;
  logs: string[];
}
