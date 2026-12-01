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
  const firstZero = result.losses.indexOf(0);
  const bottom = height - (firstZero < 0 ? 30 : 56);
  const values = result.losses
    .slice(0, firstZero < 0 ? result.losses.length : firstZero)
    .map(loss => Math.log10(loss));
  const min = Math.floor(Math.min(0, ...values));
  const max = Math.ceil(Math.max(1, ...values));
  const tickStep = Math.ceil((max - min) / 4);
  const lower = max - Math.ceil((max - min) / tickStep) * tickStep;
  const steps = result.losses.length - 1;
  const x = index => left + (right - left) * index / steps;
  const y = value => bottom - (bottom - top) * (value - lower) / (max - lower);

  context.font = "12px system-ui";
  context.textBaseline = "middle";
  context.fillStyle = "#b1c9ba";
  context.strokeStyle = "#426054";
  for (let exponent = max; exponent >= lower; exponent -= tickStep) {
    const at = y(exponent);
    context.beginPath();
    context.moveTo(left, at);
    context.lineTo(right, at);
    context.stroke();
    context.fillText("1e" + exponent, 0, at);
  }
  context.fillText("0", left, height - 11);
  const lastStep = String(steps);
  context.fillText(lastStep, right - context.measureText(lastStep).width, height - 11);

  const area = context.createLinearGradient(0, top, 0, bottom);
  area.addColorStop(0, "#b1edaa50");
  area.addColorStop(1, "#b1edaa00");
  context.beginPath();
  values.forEach((value, index) => context.lineTo(x(index), y(value)));
  context.lineTo(x(values.length - 1), bottom);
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

  context.fillStyle = "#b6ef9b";
  context.beginPath();
  context.arc(left, y(values[0]), 3, 0, Math.PI * 2);
  context.fill();

  if (firstZero >= 0) {
    const zeroY = bottom + 24;
    context.strokeStyle = "#426054";
    context.lineWidth = 1;
    context.setLineDash([3, 4]);
    context.beginPath();
    context.moveTo(left, zeroY);
    context.lineTo(right, zeroY);
    context.stroke();
    context.setLineDash([]);
    context.fillStyle = "#b1c9ba";
    context.fillText("0", 0, zeroY);

    const zeroX = x(firstZero);
    context.strokeStyle = "#b6ef9b";
    context.lineWidth = 2.5;
    context.beginPath();
    context.moveTo(zeroX, zeroY);
    context.lineTo(right, zeroY);
    context.stroke();
    context.fillStyle = "#b6ef9b";
    context.beginPath();
    context.arc(zeroX, zeroY, 3, 0, Math.PI * 2);
    context.fill();
  }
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
  const finalWeight = display(result.weight);
  document.querySelector("#final-weight").textContent =
    result.weight !== 3 && finalWeight === "3" ? "≈ 3" : finalWeight;
  const firstZero = result.losses.indexOf(0);
  document.querySelector("#scale-caption").textContent =
    firstZero < 0 ? "Log scale" : "Log scale · zero shown separately";
  const zeroNote = firstZero < 0 ? "" : " Loss first reaches zero at step " + firstZero + ".";
  chart.setAttribute("aria-label", "Loss over " + (result.losses.length - 1) +
    " training steps, from " + display(initial) + " to " + display(final) + "." + zeroNote);
  status.textContent = firstZero >= 0 ? "Reached the target at step " + firstZero + "." :
    final < initial ? "Loss decreased." :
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
