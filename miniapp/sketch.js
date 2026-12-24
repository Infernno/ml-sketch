const app = window.Telegram?.WebApp;
const inTelegram = app && app.platform !== "unknown";
const canvas = document.querySelector("canvas");
const ink = canvas.getContext("2d");
const undo = document.querySelector("#undo");
const clear = document.querySelector("#clear");
const submit = document.querySelector("#submit");
const strokes = [];

if (inTelegram) {
  app.ready();
  app.expand();
  if (app.isVersionAtLeast("7.7")) app.disableVerticalSwipes();
} else {
  submit.querySelector("span").textContent = "Скачать PNG";
  document.querySelector("#instructions").textContent =
    "Для распознавания открой холст кнопкой «Нарисовать» в чате с ботом.";
}

document.querySelector("#help").onclick = () =>
  document.querySelector("dialog").showModal();
ink.strokeStyle = "#182d29";
ink.lineWidth = 19;
ink.lineCap = ink.lineJoin = "round";

function redraw() {
  ink.clearRect(0, 0, canvas.width, canvas.height);
  for (const stroke of strokes) ink.stroke(stroke);
  document.querySelector("#hint").hidden = strokes.length > 0;
  undo.disabled = clear.disabled = submit.disabled = strokes.length === 0;
}

function point(event) {
  const rect = canvas.getBoundingClientRect();
  const scale = canvas.width / rect.width;
  return [
    (event.clientX - rect.left) * scale,
    (event.clientY - rect.top) * scale,
  ];
}

canvas.onpointerdown = (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  canvas.setPointerCapture(event.pointerId);
  const stroke = new Path2D();
  const [startX, startY] = point(event);
  stroke.moveTo(startX, startY);
  // A zero-length path can disappear on a single tap.
  stroke.lineTo(startX + 0.1, startY);
  strokes.push(stroke);
  redraw();
};

canvas.onpointermove = (event) => {
  if (
    !strokes.length ||
    !event.isPrimary ||
    !canvas.hasPointerCapture(event.pointerId)
  )
    return;
  strokes.at(-1).lineTo(...point(event));
  redraw();
};

undo.onclick = () => {
  strokes.pop();
  redraw();
};

clear.onclick = () => {
  strokes.length = 0;
  redraw();
};

// Only the ink's opacity enters the model. The paper and the grid are CSS.
function encodeDrawing() {
  const size = canvas.width;
  const rgba = ink.getImageData(0, 0, size, size).data;
  let left = size,
    top = size,
    right = 0,
    bottom = 0;
  for (let index = 0; index < size * size; index++) {
    if (rgba[index * 4 + 3] <= 16) continue;
    const column = index % size;
    const row = Math.floor(index / size);
    left = Math.min(left, column);
    right = Math.max(right, column);
    top = Math.min(top, row);
    bottom = Math.max(bottom, row);
  }

  // Match the CLI's centered 28 × 28 input with a one-pixel margin.
  const image = document.createElement("canvas");
  image.width = image.height = 28;
  const context = image.getContext("2d");
  context.imageSmoothingQuality = "high";
  const width = right - left + 1;
  const height = bottom - top + 1;
  const scale = 26 / Math.max(width, height);
  const resizedWidth = Math.max(1, Math.round(width * scale));
  const resizedHeight = Math.max(1, Math.round(height * scale));
  context.drawImage(
    canvas,
    left,
    top,
    width,
    height,
    Math.floor((28 - resizedWidth) / 2),
    Math.floor((28 - resizedHeight) / 2),
    resizedWidth,
    resizedHeight,
  );
  const rgbaSmall = context.getImageData(0, 0, 28, 28).data;
  const pixels = rgbaSmall.filter((_, index) => index % 4 === 3);
  return btoa(String.fromCharCode(...pixels));
}

submit.onclick = () => {
  if (inTelegram) {
    app.sendData(encodeDrawing());
    return;
  }
  const link = document.createElement("a");
  link.download = "sketch.png";
  link.href = canvas.toDataURL();
  link.click();
};
