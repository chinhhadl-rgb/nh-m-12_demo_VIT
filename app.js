const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const heatmap = document.getElementById("heatmap");
const emptyPreview = document.getElementById("emptyPreview");
const label = document.getElementById("label");
const confidence = document.getElementById("confidence");
const scores = document.getElementById("scores");
const message = document.getElementById("message");
const startCamera = document.getElementById("startCamera");
const capturePhoto = document.getElementById("capturePhoto");
const camera = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const showOriginal = document.getElementById("showOriginal");
const showHeatmap = document.getElementById("showHeatmap");
const historyChart = document.getElementById("historyChart");
const lossChart = document.getElementById("lossChart");
const metricsChart = document.getElementById("metricsChart");

let stream = null;
let originalSrc = "";

function showPreview(src) {
  originalSrc = src;
  preview.src = src;
  preview.hidden = false;
  heatmap.hidden = true;
  emptyPreview.hidden = true;
  showOriginal.classList.add("active");
  showHeatmap.classList.remove("active");
  showHeatmap.disabled = true;
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

let currentPredictions = null;

function renderPrediction(data) {
  currentPredictions = data.predictions;
  
  const activeModelSelect = document.getElementById("activeModel");
  if (activeModelSelect) {
    const previousValue = activeModelSelect.value;
    activeModelSelect.innerHTML = Object.keys(currentPredictions)
      .map(name => `<option value="${name}">${currentPredictions[name].label_display}</option>`)
      .join("");
    
    if (currentPredictions[previousValue]) {
      activeModelSelect.value = previousValue;
    } else {
      activeModelSelect.value = data.primary_model;
    }
  }
  
  updateActiveModelView();
  renderComparisonSummary();
}

function updateActiveModelView() {
  const activeModelSelect = document.getElementById("activeModel");
  if (!activeModelSelect || !currentPredictions) return;
  
  const modelName = activeModelSelect.value;
  const modelData = currentPredictions[modelName];
  if (!modelData) return;
  
  label.textContent = modelData.label;
  confidence.textContent = `Do tin cay: ${(modelData.confidence * 100).toFixed(2)}%`;
  heatmap.src = modelData.heatmap;
  showHeatmap.disabled = false;
  
  scores.innerHTML = modelData.scores
    .map(
      (item) => `
        <div class="score-row">
          <span>${item.label}</span>
          <div class="bar"><i style="width:${item.probability * 100}%"></i></div>
          <b>${(item.probability * 100).toFixed(1)}%</b>
        </div>
      `
    )
    .join("");
}

function renderComparisonSummary() {
  const comparisonList = document.getElementById("comparisonList");
  if (!comparisonList || !currentPredictions) return;
  
  comparisonList.innerHTML = Object.keys(currentPredictions)
    .map(name => {
      const modelData = currentPredictions[name];
      const isViT = name === "vit_b_16";
      const highlightBg = isViT ? '#f0fdf4' : '#f8fafc';
      const highlightBorder = isViT ? '#bbf7d0' : '#e2e8f0';
      const nameColor = isViT ? '#16a34a' : '#2563eb';
      
      return `
        <div class="comparison-row" style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; padding: 8px; border-radius: 6px; background: ${highlightBg}; border: 1px solid ${highlightBorder};">
          <div style="flex: 1;">
            <strong style="font-size: 14px; color: #1e293b;">${modelData.label_display}</strong>
            <div style="font-size: 12px; color: #64748b;">Dự đoán: <b style="color: #0f766e;">${modelData.label}</b></div>
          </div>
          <div style="text-align: right; width: 120px;">
            <div style="font-size: 13px; font-weight: 700; color: #0f766e;">${(modelData.confidence * 100).toFixed(1)}%</div>
            <div style="height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden; margin-top: 4px; position: relative;">
              <i style="display: block; height: 100%; background: ${nameColor}; width: ${modelData.confidence * 100}%; position: absolute; left: 0; top: 0;"></i>
            </div>
          </div>
        </div>
      `;
    })
    .join("");
}

// Add event listener for activeModel change
document.getElementById("activeModel").addEventListener("change", () => {
  updateActiveModelView();
  if (showHeatmap.classList.contains("active")) {
    preview.hidden = true;
    heatmap.hidden = false;
  } else {
    preview.hidden = false;
    heatmap.hidden = true;
  }
});

async function predictForm(file) {
  const formData = new FormData();
  formData.append("image", file);
  await sendPrediction(formData);
}

async function predictDataUrl(dataUrl) {
  await sendPrediction(JSON.stringify({ image: dataUrl }), {
    "Content-Type": "application/json",
  });
}

async function sendPrediction(body, headers = {}) {
  setMessage("Dang du doan...");
  const response = await fetch("/predict", {
    method: "POST",
    headers,
    body,
  });
  const data = await response.json();
  if (!response.ok) {
    setMessage(data.error || "Khong the du doan anh nay.", true);
    return;
  }
  renderPrediction(data);
  setMessage("");
}

imageInput.addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  showPreview(URL.createObjectURL(file));
  await predictForm(file);
});

startCamera.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    camera.srcObject = stream;
    camera.hidden = false;
    capturePhoto.disabled = false;
    setMessage("");
  } catch (error) {
    setMessage("Trinh duyet khong mo duoc camera.", true);
  }
});

capturePhoto.addEventListener("click", async () => {
  if (!stream) return;
  canvas.width = camera.videoWidth;
  canvas.height = camera.videoHeight;
  canvas.getContext("2d").drawImage(camera, 0, 0);
  const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
  showPreview(dataUrl);
  await predictDataUrl(dataUrl);
});

showOriginal.addEventListener("click", () => {
  if (!originalSrc) return;
  preview.hidden = false;
  heatmap.hidden = true;
  showOriginal.classList.add("active");
  showHeatmap.classList.remove("active");
});

showHeatmap.addEventListener("click", () => {
  if (!heatmap.src) return;
  preview.hidden = true;
  heatmap.hidden = false;
  showHeatmap.classList.add("active");
  showOriginal.classList.remove("active");
});

function setupCanvas(canvasElement) {
  const ctx = canvasElement.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvasElement.clientWidth || canvasElement.width;
  const height = canvasElement.clientHeight || canvasElement.height;
  canvasElement.width = width * ratio;
  canvasElement.height = height * ratio;
  ctx.scale(ratio, ratio);
  return { ctx, width, height };
}

function drawLineChart() {
  if (!historyChart || !window.APP_HISTORY?.length) return;
  const { ctx, width, height } = setupCanvas(historyChart);
  const pad = 36;
  const rows = window.APP_HISTORY;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d8dee6";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, height - pad);
  ctx.lineTo(width - pad, height - pad);
  ctx.stroke();

  function drawSeries(key, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    rows.forEach((row, index) => {
      const x = pad + (index / Math.max(rows.length - 1, 1)) * (width - pad * 2);
      const y = height - pad - row[key] * (height - pad * 2);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  drawSeries("train_accuracy", "#0f766e");
  drawSeries("valid_accuracy", "#2563eb");
  ctx.fillStyle = "#1d2733";
  ctx.font = "13px Arial";
  ctx.fillText("Train Accuracy", pad, 18);
  ctx.fillStyle = "#2563eb";
  ctx.fillText("Valid Accuracy", pad + 120, 18);
}

function drawLossChart() {
  if (!lossChart || !window.APP_HISTORY?.length) return;
  const { ctx, width, height } = setupCanvas(lossChart);
  const pad = 36;
  const rows = window.APP_HISTORY;
  const maxLoss = Math.max(...rows.flatMap((row) => [row.train_loss, row.valid_loss]), 1);
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#d8dee6";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, height - pad);
  ctx.lineTo(width - pad, height - pad);
  ctx.stroke();

  function drawSeries(key, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    rows.forEach((row, index) => {
      const x = pad + (index / Math.max(rows.length - 1, 1)) * (width - pad * 2);
      const y = height - pad - (row[key] / maxLoss) * (height - pad * 2);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  drawSeries("train_loss", "#b42318");
  drawSeries("valid_loss", "#f59e0b");
  ctx.fillStyle = "#b42318";
  ctx.font = "13px Arial";
  ctx.fillText("Train Loss", pad, 18);
  ctx.fillStyle = "#a16207";
  ctx.fillText("Valid Loss", pad + 98, 18);
}

function drawMetricsChart() {
  if (!metricsChart || !window.APP_METRICS) return;
  const { ctx, width, height } = setupCanvas(metricsChart);
  const rows = [
    ["Accuracy", window.APP_METRICS.accuracy || 0],
    ["Precision", window.APP_METRICS.precision || 0],
    ["Recall", window.APP_METRICS.recall || 0],
    ["F1-score", window.APP_METRICS.f1_score || 0],
  ];
  ctx.clearRect(0, 0, width, height);
  ctx.font = "14px Arial";
  rows.forEach(([name, value], index) => {
    const y = 34 + index * 52;
    ctx.fillStyle = "#667085";
    ctx.fillText(name, 16, y);
    ctx.fillStyle = "#e7ebf0";
    ctx.fillRect(120, y - 14, width - 190, 18);
    ctx.fillStyle = index % 2 ? "#2563eb" : "#0f766e";
    ctx.fillRect(120, y - 14, (width - 190) * value, 18);
    ctx.fillStyle = "#1d2733";
    ctx.fillText(`${(value * 100).toFixed(2)}%`, width - 62, y);
  });
}

function drawProbabilityChart(scoreRows) {
  if (!metricsChart || !scoreRows?.length) return;
}

drawLineChart();
drawLossChart();
drawMetricsChart();
window.addEventListener("resize", () => {
  drawLineChart();
  drawLossChart();
  drawMetricsChart();
});
