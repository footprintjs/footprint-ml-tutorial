/**
 * CLI runner: `npm run tutorial -- <id>` (default: all)
 *
 * Runs the tutorial without the UI so you can see the narrative in your
 * terminal. The browser app does the same thing + renders ExplainableShell.
 */
import { tutorials, tutorialsById } from '../src/tutorials/index.ts';
import { runTutorial } from '../src/runTutorial.ts';

const arg = process.argv[2];
const selected = arg ? [tutorialsById[arg]] : tutorials;

if (arg && !tutorialsById[arg]) {
  console.error(`Unknown tutorial id: ${arg}`);
  console.error(`Available: ${tutorials.map((t) => t.id).join(', ')}`);
  process.exit(1);
}

for (const tutorial of selected) {
  console.log(`\n=== ${tutorial.name} (${tutorial.id}) ===`);
  console.log(tutorial.description);
  console.log();
  const run = await runTutorial(tutorial);
  console.log('\n--- Narrative ---');
  for (const entry of run.narrativeEntries) {
    console.log(`  ${entry.text}`);
  }
}
