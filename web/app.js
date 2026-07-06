const i18n = {
  zh: {
    offline: "装好AI 本地离线抠图", upload: "上传图片", dropHint: "或将图片拖到这里", history: "历史记录",
    viewResult: "结果", viewSource: "原图", viewMask: "蒙版", viewCompare: "对比", viewReview: "审查",
    ready: "准备就绪", export: "导出", download: "下载透明 PNG", delete: "删除记录",
    emptyTitle: "上传图片开始抠像", emptyDesc: "本地处理，不上传云端。", processing: "正在抠像...",
    processingTitle: "正在智能处理", processingDesc: "图片已加载，正在生成精细边缘。",
    model: "抠像模型", modelMissing: "未安装", modelHint: "RMBG-2.0 需要把 rmbg2_fp32.onnx 放入本地 models 目录。",
    quality: "精修质量", qualityHair: "毛发优先", qualityStandard: "标准", reviewBg: "审查背景",
    releaseStatus: "运行状态", clearHistory: "清空", clearHistoryConfirm: "确定清空全部历史记录吗？",
    statusDevice: "设备", statusModels: "模型", statusHistory: "历史", statusOffline: "离线",
    statusData: "数据目录"
  },
  en: {
    offline: "Zhuanghao AI local cutout", upload: "Upload image", dropHint: "or drop an image here", history: "History",
    viewResult: "Result", viewSource: "Original", viewMask: "Mask", viewCompare: "Compare", viewReview: "Review",
    ready: "Ready", export: "Export", download: "Download PNG", delete: "Delete",
    emptyTitle: "Upload an image to start", emptyDesc: "Processed locally. No cloud upload.", processing: "Processing...",
    processingTitle: "Processing", processingDesc: "Image loaded. Refining detailed edges.",
    model: "Matting model", modelMissing: "not installed", modelHint: "RMBG-2.0 requires rmbg2_fp32.onnx under the local models folder.",
    quality: "Refine quality", qualityHair: "Hair priority", qualityStandard: "Standard", reviewBg: "Review background",
    releaseStatus: "Runtime", clearHistory: "Clear", clearHistoryConfirm: "Clear all history?",
    statusDevice: "Device", statusModels: "Models", statusHistory: "History", statusOffline: "Offline",
    statusData: "Data dir"
  },
  ja: {
    offline: "オフライン切り抜き作業台", upload: "画像をアップロード", dropHint: "または画像をここにドラッグ", history: "履歴",
    viewResult: "結果", viewSource: "元画像", viewMask: "マスク", viewCompare: "比較", viewReview: "確認",
    ready: "準備完了", export: "書き出し", download: "透明 PNG を保存", delete: "削除",
    emptyTitle: "画像をアップロードして開始", emptyDesc: "ローカル処理。クラウド送信なし。", processing: "処理中...",
    processingTitle: "処理中", processingDesc: "画像を読み込み、細部の境界を生成しています。",
    model: "切り抜きモデル", modelMissing: "未インストール", modelHint: "RMBG-2.0 は rmbg2_fp32.onnx を models フォルダーに配置する必要があります。",
    quality: "精修品質", qualityHair: "髪優先", qualityStandard: "標準", reviewBg: "確認背景",
    releaseStatus: "実行状態", clearHistory: "クリア", clearHistoryConfirm: "履歴をすべて削除しますか？",
    statusDevice: "デバイス", statusModels: "モデル", statusHistory: "履歴", statusOffline: "オフライン",
    statusData: "データ"
  },
  ko: {
    offline: "오프라인 매팅 작업대", upload: "이미지 업로드", dropHint: "또는 이미지를 여기로 드래그", history: "기록",
    viewResult: "결과", viewSource: "원본", viewMask: "마스크", viewCompare: "비교", viewReview: "검토",
    ready: "준비됨", export: "내보내기", download: "투명 PNG 다운로드", delete: "삭제",
    emptyTitle: "이미지를 업로드해 시작", emptyDesc: "로컬 처리, 클라우드 업로드 없음.", processing: "처리 중...",
    processingTitle: "처리 중", processingDesc: "이미지를 불러왔고 섬세한 가장자리를 생성 중입니다.",
    model: "매팅 모델", modelMissing: "설치 안 됨", modelHint: "RMBG-2.0은 rmbg2_fp32.onnx 파일을 models 폴더에 배치해야 합니다.",
    quality: "정밀 품질", qualityHair: "머리카락 우선", qualityStandard: "표준", reviewBg: "검토 배경",
    releaseStatus: "실행 상태", clearHistory: "비우기", clearHistoryConfirm: "전체 기록을 삭제할까요?",
    statusDevice: "장치", statusModels: "모델", statusHistory: "기록", statusOffline: "오프라인",
    statusData: "데이터"
  }
};

const $ = (selector) => document.querySelector(selector);
let lang = localStorage.getItem("matting-lang") || "zh";
let current = null;
let sourceImg = null;
let resultImg = null;
let maskImg = null;
let viewMode = "result";
let availableModels = [];
let reviewColor = "#22c55e";
let compareRatio = 0.5;
let draggingCompare = false;

const canvas = $("#previewCanvas");
const ctx = canvas.getContext("2d");
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

function t(key) { return (i18n[lang] || i18n.zh)[key] || key; }

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "\"": "&quot;",
    "'": "&#39;",
  })[char]);
}

function applyLanguage() {
  document.documentElement.lang = lang;
  $("#langSelect").value = lang;
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });
  renderModelOptions();
}

async function requestJson(url, options = {}) {
  const resp = await fetch(url, options);
  const text = await resp.text();
  const body = text ? JSON.parse(text) : {};
  if (!resp.ok) throw new Error(body.detail || resp.statusText);
  return body;
}

function renderModelOptions(primaryModel = null) {
  const select = $("#modelSelect");
  if (!select) return;
  const previous = select.value || localStorage.getItem("matting-model") || primaryModel || "birefnet";
  select.innerHTML = "";
  availableModels.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.disabled = !model.available;
    option.textContent = model.available ? model.name : `${model.name}（${t("modelMissing")}）`;
    select.appendChild(option);
  });
  const usable = availableModels.find((model) => model.id === previous && model.available)
    || availableModels.find((model) => model.available);
  if (usable) select.value = usable.id;
}

async function loadState() {
  const state = await requestJson("/api/state");
  availableModels = state.models || [];
  renderModelOptions(state.primaryModel);
  $("#stateText").textContent = `${state.device.toUpperCase()} · ${state.gpuMemoryMode} · ${state.network}`;
}

async function loadHistory() {
  const body = await requestJson("/api/history");
  const list = $("#historyList");
  list.innerHTML = "";
  body.items.forEach((item) => {
    const button = document.createElement("button");
    button.className = `history-item ${current?.id === item.id ? "active" : ""}`;
    button.innerHTML = `<img src="${item.resultUrl}?v=${Date.now()}" alt=""><div><strong>${item.name}</strong><span>${item.createdAt}</span></div>`;
    button.addEventListener("click", () => selectItem(item));
    list.appendChild(button);
  });
}

async function loadReleaseCheck() {
  const check = await requestJson("/api/release-check");
  const models = (check.models || []).map((model) => `${model.name}${model.available ? "" : `（${t("modelMissing")}）`}`).join(" / ");
  const mb = Math.round((check.history?.bytes || 0) / 1024 / 1024);
  const rows = [
    [t("statusOffline"), check.runtime?.offline ? "OK" : "WARN", check.runtime?.offline ? "" : "warn"],
    [t("statusDevice"), `${(check.runtime?.device || "").toUpperCase()} · ${check.runtime?.gpuMemoryMode || ""}`, ""],
    [t("statusModels"), models, ""],
    [t("statusHistory"), `${check.history?.count || 0} / ${mb} MB`, ""],
    [t("statusData"), check.paths?.dataDir || "", ""],
  ];
  $("#releaseCheckList").innerHTML = rows.map(([label, value, level]) => (
    `<div><dt>${escapeHtml(label)}</dt><dd><span class="status-pill ${level}">${escapeHtml(value)}</span></dd></div>`
  )).join("");
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url.includes("?") ? url : `${url}?v=${Date.now()}`;
  });
}

function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = reject;
    img.src = url;
  });
}

async function selectItem(item) {
  current = item;
  sourceImg = await loadImage(item.sourceUrl);
  resultImg = await loadImage(item.resultUrl);
  maskImg = await loadImage(item.maskUrl);
  maskCanvas.width = maskImg.naturalWidth;
  maskCanvas.height = maskImg.naturalHeight;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCtx.drawImage(maskImg, 0, 0);
  $("#emptyState").style.display = "none";
  $("#processingOverlay").hidden = true;
  $("#downloadBtn").href = item.resultUrl;
  render();
  loadHistory();
}

function fitCanvas() {
  if (!sourceImg) return;
  const stage = $("#canvasStage").getBoundingClientRect();
  const scale = Math.min(stage.width / sourceImg.naturalWidth, stage.height / sourceImg.naturalHeight, 1);
  canvas.width = Math.max(1, Math.round(sourceImg.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(sourceImg.naturalHeight * scale));
  updateCompareHandle();
}

function drawSource() {
  ctx.drawImage(sourceImg, 0, 0, canvas.width, canvas.height);
}

function drawResult() {
  if (resultImg) ctx.drawImage(resultImg, 0, 0, canvas.width, canvas.height);
  else drawSource();
}

function drawMask() {
  if (maskCanvas.width) ctx.drawImage(maskCanvas, 0, 0, canvas.width, canvas.height);
  else drawSource();
}

function drawReview() {
  ctx.fillStyle = reviewColor;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  drawResult();
}

function drawCompare() {
  if (!resultImg) return drawSource();
  const split = Math.round(canvas.width * compareRatio);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, split, canvas.height);
  ctx.clip();
  drawSource();
  ctx.restore();
  ctx.save();
  ctx.beginPath();
  ctx.rect(split, 0, canvas.width - split, canvas.height);
  ctx.clip();
  ctx.drawImage(resultImg, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}

function render() {
  if (!sourceImg) return;
  fitCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (viewMode === "source") drawSource();
  else if (viewMode === "mask") drawMask();
  else if (viewMode === "compare") drawCompare();
  else if (viewMode === "review") drawReview();
  else drawResult();
  updateCompareHandle();
}

function updateCompareHandle() {
  const handle = $("#compareHandle");
  if (!handle) return;
  const show = viewMode === "compare" && !!sourceImg && !!resultImg;
  handle.hidden = !show;
  if (!show) return;
  const rect = canvas.getBoundingClientRect();
  const stageRect = $("#canvasStage").getBoundingClientRect();
  handle.style.left = `${rect.left - stageRect.left + rect.width * compareRatio}px`;
  handle.style.height = `${rect.height}px`;
  handle.style.top = `${rect.top - stageRect.top + rect.height / 2}px`;
}

function setCompareFromEvent(event) {
  const rect = canvas.getBoundingClientRect();
  compareRatio = Math.min(0.96, Math.max(0.04, (event.clientX - rect.left) / rect.width));
  render();
}

async function uploadFile(file) {
  sourceImg = await loadImageFromFile(file);
  resultImg = null;
  maskImg = null;
  current = null;
  maskCanvas.width = sourceImg.naturalWidth;
  maskCanvas.height = sourceImg.naturalHeight;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  $("#emptyState").style.display = "none";
  $("#processingOverlay").hidden = false;
  $("#toolStatus").textContent = t("processing");
  viewMode = "source";
  activateViewButton("source");
  render();

  const data = new FormData();
  data.append("file", file);
  data.append("model", $("#modelSelect")?.value || "birefnet");
  data.append("quality", $("#qualitySelect")?.value || "hair");
  try {
    const item = await requestJson("/api/matting", { method: "POST", body: data });
    localStorage.setItem("matting-model", $("#modelSelect")?.value || "birefnet");
    localStorage.setItem("matting-quality", $("#qualitySelect")?.value || "hair");
    viewMode = "result";
    activateViewButton("result");
    await selectItem(item);
    $("#toolStatus").textContent = t("ready");
  } catch (error) {
    $("#processingOverlay").hidden = true;
    $("#toolStatus").textContent = error.message;
  }
}

function activateViewButton(mode) {
  document.querySelectorAll("[data-view]").forEach((node) => node.classList.toggle("active", node.dataset.view === mode));
}

function bindEvents() {
  $("#langSelect").addEventListener("change", (e) => {
    lang = e.target.value;
    localStorage.setItem("matting-lang", lang);
    applyLanguage();
  });
  $("#modelSelect").addEventListener("change", (e) => localStorage.setItem("matting-model", e.target.value));
  $("#qualitySelect").value = localStorage.getItem("matting-quality") || "hair";
  $("#qualitySelect").addEventListener("change", (e) => localStorage.setItem("matting-quality", e.target.value));
  $("#uploadButton").addEventListener("click", () => $("#fileInput").click());
  $("#fileInput").addEventListener("change", (e) => e.target.files[0] && uploadFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((name) => $("#dropZone").addEventListener(name, (e) => {
    e.preventDefault(); $("#dropZone").classList.add("dragover");
  }));
  ["dragleave", "drop"].forEach((name) => $("#dropZone").addEventListener(name, (e) => {
    e.preventDefault(); $("#dropZone").classList.remove("dragover");
  }));
  $("#dropZone").addEventListener("drop", (e) => e.dataTransfer.files[0] && uploadFile(e.dataTransfer.files[0]));
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => {
    viewMode = button.dataset.view;
    activateViewButton(viewMode);
    render();
  }));
  $("#compareHandle").addEventListener("pointerdown", (event) => {
    draggingCompare = true;
    $("#compareHandle").setPointerCapture(event.pointerId);
  });
  $("#compareHandle").addEventListener("pointermove", (event) => {
    if (draggingCompare) setCompareFromEvent(event);
  });
  $("#compareHandle").addEventListener("pointerup", () => { draggingCompare = false; });
  canvas.addEventListener("pointerdown", (event) => {
    if (viewMode !== "compare" || !resultImg) return;
    draggingCompare = true;
    setCompareFromEvent(event);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (draggingCompare && viewMode === "compare") setCompareFromEvent(event);
  });
  window.addEventListener("pointerup", () => { draggingCompare = false; });
  $("#refreshHistory").addEventListener("click", loadHistory);
  $("#refreshReleaseCheck").addEventListener("click", loadReleaseCheck);
  $("#clearHistoryBtn").addEventListener("click", async () => {
    if (!confirm(t("clearHistoryConfirm"))) return;
    await requestJson("/api/history", { method: "DELETE" });
    current = null; sourceImg = null; resultImg = null; maskImg = null;
    $("#emptyState").style.display = "grid";
    $("#compareHandle").hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    await loadHistory();
    await loadReleaseCheck();
  });
  $("#deleteBtn").addEventListener("click", async () => {
    if (!current) return;
    await requestJson(`/api/history/${current.id}`, { method: "DELETE" });
    current = null; sourceImg = null; resultImg = null; maskImg = null;
    $("#emptyState").style.display = "grid";
    $("#compareHandle").hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    await loadHistory();
  });
  $("#reviewColor").addEventListener("input", (e) => {
    reviewColor = e.target.value;
    document.querySelectorAll("#reviewSwatches button").forEach((node) => node.classList.remove("active"));
    render();
  });
  document.querySelectorAll("#reviewSwatches button").forEach((button) => button.addEventListener("click", () => {
    reviewColor = button.dataset.color;
    $("#reviewColor").value = reviewColor;
    document.querySelectorAll("#reviewSwatches button").forEach((node) => node.classList.remove("active"));
    button.classList.add("active");
    viewMode = "review";
    activateViewButton("review");
    render();
  }));
  window.addEventListener("resize", render);
}

applyLanguage();
bindEvents();
loadState().catch(() => {});
loadReleaseCheck().catch(() => {});
loadHistory().catch(() => {});
