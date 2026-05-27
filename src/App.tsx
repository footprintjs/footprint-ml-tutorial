import { useEffect, useState } from 'react';
import { ExplainableShell, FootprintTheme, coolDark, coolLight } from 'footprint-explainable-ui';

import { tutorials } from './tutorials/index.ts';
import { runTutorial } from './runTutorial.ts';
import type { TutorialRun } from './types.ts';

type ThemeMode = 'dark' | 'light';

export function App() {
  const [selectedId, setSelectedId] = useState<string>(tutorials[0].id);
  const [run, setRun] = useState<TutorialRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => {
    const stored = typeof localStorage !== 'undefined' ? localStorage.getItem('fp-theme') : null;
    return stored === 'light' ? 'light' : 'dark';
  });

  useEffect(() => {
    document.documentElement.dataset.theme = themeMode;
    if (typeof localStorage !== 'undefined') localStorage.setItem('fp-theme', themeMode);
  }, [themeMode]);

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
  const tokens = themeMode === 'dark' ? coolDark : coolLight;

  return (
    <FootprintTheme tokens={tokens}>
      <div className="app">
        <nav className="sidebar">
          <div className="sidebar-header">
            <h1>Tutorials</h1>
            <button
              type="button"
              className="theme-toggle"
              onClick={() => setThemeMode((m) => (m === 'dark' ? 'light' : 'dark'))}
              aria-label={`Switch to ${themeMode === 'dark' ? 'light' : 'dark'} mode`}
              title={`Switch to ${themeMode === 'dark' ? 'light' : 'dark'} mode`}
            >
              {themeMode === 'dark' ? 'Light' : 'Dark'}
            </button>
          </div>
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
                spec={run.spec as any}
                traceGraph={run.trace.structure.getGraph()}
                runtimeOverlay={run.trace.runtimeOverlay.getOverlay()}
                runtimeSnapshot={run.runtimeSnapshot as any}
                narrativeEntries={run.narrativeEntries}
                logs={run.logs}
                title={run.name}
                size="default"
                defaultExpanded={{ topology: true, details: true, timeline: true }}
              />
            )}
          </div>
        </main>
      </div>
    </FootprintTheme>
  );
}
