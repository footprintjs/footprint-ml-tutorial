import { useEffect, useState } from 'react';
import { ExplainableShell } from 'footprint-explainable-ui';

import { tutorials } from './tutorials/index.ts';
import { runTutorial } from './runTutorial.ts';
import type { TutorialRun } from './types.ts';

export function App() {
  const [selectedId, setSelectedId] = useState<string>(tutorials[0].id);
  const [run, setRun] = useState<TutorialRun | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setRun(null);
    setError(null);
    const tutorial = tutorials.find((t) => t.id === selectedId);
    if (!tutorial) return;

    runTutorial(tutorial)
      .then((result) => {
        if (!cancelled) setRun(result);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      });
    return () => { cancelled = true; };
  }, [selectedId]);

  const tutorial = tutorials.find((t) => t.id === selectedId);

  return (
    <div className="app">
      <nav className="sidebar">
        <h1>Tutorials</h1>
        {tutorials.map((t) => (
          <button
            key={t.id}
            className={t.id === selectedId ? 'active' : ''}
            onClick={() => setSelectedId(t.id)}
          >
            {t.name}
          </button>
        ))}
      </nav>
      <main className="main">
        {tutorial && (
          <header className="tutorial-header">
            <h2>{tutorial.name}</h2>
            <p>{tutorial.description}</p>
          </header>
        )}
        <div className="shell-host">
          {error && <div className="error">Tutorial failed: {error}</div>}
          {!error && !run && <div className="loading">Running tutorial…</div>}
          {!error && run && (
            <ExplainableShell
              traceGraph={run.trace.structure.getGraph()}
              runtimeOverlay={run.trace.runtimeOverlay.getOverlay()}
              runtimeSnapshot={run.runtimeSnapshot as any}
              narrativeEntries={run.narrativeEntries}
              logs={run.logs}
              title={run.name}
              size="default"
            />
          )}
        </div>
      </main>
    </div>
  );
}
