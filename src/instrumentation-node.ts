/**
 * Node.js-only runtime crash handlers isolated from Edge instrumentation analysis.
 */
let registered = false;

export function registerNodeCrashHandlers(): void {
  if (registered) return;
  registered = true;

  process.on("uncaughtException", (err: Error) => {
    console.error("UNCAUGHT:", err);
  });

  process.on("unhandledRejection", (err: unknown) => {
    console.error("UNHANDLED:", err);
  });
}
