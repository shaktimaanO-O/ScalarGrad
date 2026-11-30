import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let ready;

async function loadEngine() {
  const [runtime, packageResponse, trainingResponse] = await Promise.all([
    loadPyodide(),
    fetch(new URL("./scalargrad.zip", import.meta.url)),
    fetch(new URL("./train.py", import.meta.url)),
  ]);

  if (!packageResponse.ok || !trainingResponse.ok) {
    throw new Error("ScalarGrad training files are unavailable.");
  }
  runtime.unpackArchive(await packageResponse.arrayBuffer(), "zip");
  runtime.runPython(await trainingResponse.text());
  return runtime;
}

self.addEventListener("message", async event => {
  const { learningRate, steps } = event.data;
  try {
    ready ??= loadEngine();
    const runtime = await ready;
    runtime.globals.set("learning_rate", learningRate);
    runtime.globals.set("steps", steps);
    const result = runtime.runPython("json.dumps(train(learning_rate, steps), allow_nan=False)");
    self.postMessage(JSON.parse(result));
  } catch {
    ready = undefined;
    self.postMessage({ error: true });
  }
});
