const form = document.querySelector("#training-form");
const rate = document.querySelector("#learning-rate");
const steps = document.querySelector("#steps");
const rateValue = document.querySelector("#rate-value");
const run = form.querySelector("button");
const status = document.querySelector("#training-status");
const chart = document.querySelector("#loss-chart");
const context = chart.getContext("2d");
let worker;
let result;

function display(number) {
  if (number === 0) return "0";
  return Math.abs(number) < 0.001 || Math.abs(number) >= 10000
    ? number.toExponential(2)
    : new Intl.NumberFormat("en", { maximumSignificantDigits: 4 }).format(number);
}

function draw() {
  if (!context || !result) return;

  const width = chart.clientWidth;
  const height = chart.clientHeight;
  if (!width || !height) return;
  const density = window.devicePixelRatio || 1;
  chart.width = Math.round(width * density);
  chart.height = Math.round(height * density);
  context.scale(density, density);

  const left = 46;
  const right = width - 14;
  const top = 20;
  const bottom = height - 30;
  const values = result.losses.map(loss => Math.log10(Math.max(loss, 1e-12)));
  const min = Math.floor(Math.min(0, ...values));
  const max = Math.ceil(Math.max(1, ...values));
  const x = index => left + (right - left) * index / (values.length - 1);
  const y = value => bottom - (bottom - top) * (value - min) / (max - min);

  context.font = "12px system-ui";
  context.textBaseline = "middle";
  context.fillStyle = "#b1c9ba";
  context.strokeStyle = "#426054";
  const tickStep = Math.ceil((max - min) / 4);
  for (let exponent = max; exponent >= min; exponent -= tickStep) {
    const at = y(exponent);
    context.beginPath();
    context.moveTo(left, at);
    context.lineTo(right, at);
    context.stroke();
    context.fillText("1e" + exponent, 0, at);
  }
  context.fillText("0", left, height - 11);
  const lastStep = String(values.length - 1);
  context.fillText(lastStep, right - context.measureText(lastStep).width, height - 11);

  const area = context.createLinearGradient(0, top, 0, bottom);
  area.addColorStop(0, "#b1edaa50");
  area.addColorStop(1, "#b1edaa00");
  context.beginPath();
  values.forEach((value, index) => context.lineTo(x(index), y(value)));
  context.lineTo(right, bottom);
  context.lineTo(left, bottom);
  context.closePath();
  context.fillStyle = area;
  context.fill();

  context.beginPath();
  values.forEach((value, index) => context.lineTo(x(index), y(value)));
  context.strokeStyle = "#b6ef9b";
  context.lineWidth = 2.5;
  context.lineJoin = "round";
  context.stroke();
}

function train() {
  const requestedRate = Number(rate.value);
  const requestedSteps = Number(steps.value);
  run.disabled = true;
  status.textContent = result ? "Running training…" : "Starting the Python runtime…";
  try {
    worker ??= createWorker();
    worker.postMessage({ learningRate: requestedRate, steps: requestedSteps });
  } catch {
    fail();
  }
}

function fail() {
  run.disabled = false;
  status.textContent = "The Python runtime could not finish. Try running again or reload the page.";
}

function createWorker() {
  const instance = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
  instance.addEventListener("error", () => {
    instance.terminate();
    worker = undefined;
    fail();
  });
  instance.addEventListener("message", showResult);
  return instance;
}

function showResult(event) {
  if (event.data.error) {
    fail();
    return;
  }

  result = event.data;
  const initial = result.losses[0];
  const final = result.losses.at(-1);
  document.querySelector("#initial-loss").textContent = display(initial);
  document.querySelector("#final-loss").textContent = display(final);
  document.querySelector("#final-weight").textContent = display(result.weight);
  chart.setAttribute("aria-label", "Loss over " + (result.losses.length - 1) +
    " training steps, from " + display(initial) + " to " + display(final) + ".");
  status.textContent = final < initial ? "Loss decreased." :
    final > initial ? "Loss increased. Try a smaller learning rate." : "Loss stayed the same.";
  run.disabled = false;
  draw();
}

rate.addEventListener("input", () => { rateValue.value = Number(rate.value).toFixed(2); });
form.addEventListener("submit", event => {
  event.preventDefault();
  train();
});

new ResizeObserver(draw).observe(chart);
train();
