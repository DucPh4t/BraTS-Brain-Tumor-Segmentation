"use strict";

const el = (id) => document.getElementById(id);
const controls = {
  cases: el("case"), slider: el("slice"), opacity: el("opacity"),
  previous: el("previous"), next: el("next"), panels: el("panels"), status: el("status"),
};
const caseInputs = [controls.cases, el("case-files")];
const importStatus = el("import-status");
const layers = [
  { name: "WT", color: [94, 223, 194] },
  { name: "TC", color: [255, 189, 105] },
  { name: "ET", color: [255, 120, 157] },
];
const state = {
  modality: "flair", mode: "overlay", frame: null, request: null, scheduled: null,
};
const checkboxes = [...document.querySelectorAll("[data-region]")];
const scratch = document.createElement("canvas");
scratch.width = scratch.height = 240;
const scratchContext = scratch.getContext("2d", { willReadFrequently: true });
const scoreFormat = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 });

async function getJSON(url, signal) {
  const response = await fetch(url, { signal });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Yêu cầu thất bại.");
  return data;
}

async function decodeImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

async function decodeMask(url) {
  const image = await decodeImage(url);
  scratchContext.clearRect(0, 0, 240, 240);
  scratchContext.drawImage(image, 0, 0);
  return scratchContext.getImageData(0, 0, 240, 240).data;
}

const browser = globalThis.bratsBrowser;

function setStatus(message, kind) {
  controls.status.textContent = message;
  controls.status.dataset.state = kind;
  controls.panels.setAttribute("aria-busy", String(kind === "loading"));
  importStatus.hidden = false;
  importStatus.textContent = message;
  importStatus.dataset.state = kind;
}

function updateNavigator(index) {
  el("slice-number").textContent = String(index).padStart(3, "0");
  controls.previous.disabled = index === 0;
  controls.next.disabled = index === Number(controls.slider.max);
}

function paint(canvas, frame, mask) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.fillStyle = "#070d11";
  ctx.fillRect(0, 0, width, height);
  if (!mask) return;
  if (state.mode !== "mask") ctx.drawImage(frame.images[state.modality], 0, 0);
  if (state.mode === "image") return;

  const displayed = checkboxes.map((checkbox) => checkbox.checked);
  const target = ctx.getImageData(0, 0, width, height);
  const alpha = state.mode === "mask" ? 1 : Number(controls.opacity.value) / 100;
  const layerAt = (offset) => {
    for (let i = layers.length - 1; i >= 0; i -= 1) {
      if (displayed[i] && mask[offset + i]) return i;
    }
    return -1;
  };
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = (y * width + x) * 4;
      const layer = layerAt(offset);
      if (layer < 0) continue;
      const edge = x === 0 || y === 0 || x === width - 1 || y === height - 1
        || layerAt(offset - 4) !== layer || layerAt(offset + 4) !== layer
        || layerAt(offset - width * 4) !== layer || layerAt(offset + width * 4) !== layer;
      const opacity = edge ? 1 : alpha;
      for (let channel = 0; channel < 3; channel += 1) {
        target.data[offset + channel] = target.data[offset + channel] * (1 - opacity)
          + layers[layer].color[channel] * opacity;
      }
    }
  }
  ctx.putImageData(target, 0, 0);
}

function draw() {
  controls.opacity.disabled = state.mode !== "overlay";
  if (!state.frame) return;
  for (const key of ["prediction", "reference"]) paint(el(key), state.frame, state.frame.masks[key]);
}

async function loadSlice(index) {
  clearTimeout(state.scheduled);
  state.request?.abort();
  const request = new AbortController();
  state.request = request;
  const { token, name: caseId } = state.case;
  const query = new URLSearchParams({ case: token });
  if (index !== undefined) {
    query.set("z", index);
    controls.slider.value = index;
    updateNavigator(index);
  }
  setStatus("Đang chạy suy luận…", "loading");
  if (index === undefined) {
    controls.slider.disabled = controls.previous.disabled = controls.next.disabled = true;
    el("slice-number").textContent = "—";
    el("slice-total").textContent = "";
    el("case-caption").textContent = caseId;
  }
  for (const layer of layers) el(`dice-${layer.name}`).textContent = "—";
  try {
    const frame = browser
      ? await browser.frame(state.case, index, request.signal, message => {
        if (!request.signal.aborted) setStatus(message, "loading");
      })
      : await getJSON(`/api/slice?${query}`, request.signal);
    if (!browser) {
      const images = await Promise.all(Object.entries(frame.images).map(async ([name, url]) => [name, await decodeImage(url)]));
      const masks = await Promise.all(Object.entries(frame.masks).map(async ([name, url]) => [name, await decodeMask(url)]));
      frame.images = Object.fromEntries(images);
      frame.masks = Object.fromEntries(masks);
    }
    if (request.signal.aborted) return;
    state.frame = frame;
    controls.slider.max = frame.depth - 1;
    controls.slider.value = frame.index;
    controls.slider.disabled = false;
    updateNavigator(frame.index);
    el("slice-total").textContent = `0–${frame.depth - 1} · ${frame.depth} lát`;
    el("case-caption").textContent = `${caseId} · 240 × 240 px`;
    for (const [name, value] of Object.entries(frame.dice)) {
      const score = el(`dice-${name}`);
      score.textContent = value === null ? "—" : scoreFormat.format(value);
      score.title = value === null ? "Cả hai mặt nạ rỗng trên lát này" : "Dice trên lát đang hiển thị";
    }
    el("reference-empty").hidden = Boolean(frame.masks.reference);
    draw();
    setStatus(`Đã hiển thị lát ${frame.index}.`, "ready");
  } catch (error) {
    if (request.signal.aborted) return;
    state.frame = null;
    for (const key of ["prediction", "reference"]) {
      const canvas = el(key);
      canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    }
    setStatus(error.message, "error");
  }
}

function wireSegments(container, key, dataAttribute) {
  const buttons = [...container.querySelectorAll("button")];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      state[key] = button.dataset[dataAttribute];
      for (const choice of buttons) choice.setAttribute("aria-pressed", String(choice === button));
      draw();
    });
  }
}


controls.slider.addEventListener("input", () => {
  state.request?.abort();
  const index = Number(controls.slider.value);
  setStatus("Đang chọn lát cắt…", "loading");
  updateNavigator(index);
  for (const layer of layers) el(`dice-${layer.name}`).textContent = "—";
  clearTimeout(state.scheduled);
  state.scheduled = setTimeout(() => loadSlice(index), 155);
});
controls.previous.addEventListener("click", () => loadSlice(Number(controls.slider.value) - 1));
controls.next.addEventListener("click", () => loadSlice(Number(controls.slider.value) + 1));
controls.opacity.addEventListener("input", () => {
  el("opacity-value").textContent = `${controls.opacity.value}%`;
  draw();
});
for (const checkbox of checkboxes) checkbox.addEventListener("change", draw);
wireSegments(el("modalities"), "modality", "mod");
wireSegments(el("modes"), "mode", "mode");

async function importSelectedCase(files) {
  if (!files.length) {
    setStatus("Chưa có tệp MRI .nii hoặc .nii.gz.", "error");
    return;
  }
  clearTimeout(state.scheduled);
  state.request?.abort();
  for (const input of [...caseInputs, el("open-import")]) input.disabled = true;
  controls.slider.disabled = controls.previous.disabled = controls.next.disabled = true;
  setStatus(`Đang đọc ${files.length} tệp MRI…`, "loading");
  try {
    if (browser) {
      state.case = await browser.importCase(files, message => setStatus(message, "loading"));
    } else {
      const data = new FormData();
      for (const file of files) data.append("files", file, file.name);
      const response = await fetch("/api/import", { method: "POST", body: data });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      state.case = result;
    }
    await loadSlice();
  } catch (error) {
    if (state.case && state.frame) {
      controls.slider.disabled = false;
      updateNavigator(Number(controls.slider.value));
    }
    setStatus(error.message, "error");
  } finally {
    for (const input of [...caseInputs, el("open-import")]) input.disabled = false;
  }
}

function selectedNifti(files) {
  return [...files].filter(file => /\.nii(?:\.gz)?$/i.test(file.name));
}

function wireImportDialog() {
  const dialog = el("import-dialog");
  const open = el("open-import");
  const folder = el("pick-folder");
  const picker = el("pick-files");
  const confirm = el("confirm-import");
  const error = el("import-dialog-error");
  const roles = new Map([["flair", "FLAIR"], ["t1", "T1"], ["t1ce", "T1ce"],
    ["t2", "T2"], ["seg", "Nhãn (tùy chọn)"]]);
  let pending = [];
  let selection = 0;

  function showFiles(files) {
    pending = files;
    const found = new Map();
    const cases = new Set();
    let message = "";
    for (const file of files) {
      const match = browser.matchMRIFile(file.name);
      if (!match) { message = "Tên tệp cần có hậu tố _flair, _t1, _t1ce, _t2 hoặc _seg."; continue; }
      const role = match[2].toLowerCase();
      if (found.has(role)) message = "Mỗi chuỗi MRI chỉ được chọn một lần.";
      found.set(role, file.name);
      cases.add(match[1]);
    }
    if (cases.size > 1) message = "Các tệp phải thuộc cùng một ca MRI.";
    el("import-file-list").replaceChildren(...[...roles].map(([role, label]) => {
      const row = document.createElement("li");
      const name = document.createElement("strong");
      const filename = document.createElement("span");
      name.textContent = label;
      filename.textContent = found.get(role) ?? (role === "seg" ? "Có thể bỏ qua" : "Chưa chọn");
      filename.title = filename.textContent;
      row.classList.toggle("selected", found.has(role));
      row.append(name, filename);
      return row;
    }));
    error.hidden = !message;
    error.textContent = message;
    confirm.disabled = Boolean(message) || !["flair", "t1", "t1ce", "t2"].every(role => found.has(role));
  }

  document.body.classList.add("browser-import");
  open.hidden = false;
  folder.hidden = typeof window.showDirectoryPicker !== "function";
  open.addEventListener("click", () => { showFiles([]); dialog.showModal(); });
  el("cancel-import").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { selection += 1; pending = []; });
  picker.addEventListener("click", () => el("case-files").click());
  el("case-files").addEventListener("change", event => {
    selection += 1;
    showFiles(selectedNifti(event.currentTarget.files));
    event.currentTarget.value = "";
  });
  folder.addEventListener("click", async () => {
    const request = ++selection;
    try {
      const directory = await window.showDirectoryPicker({ mode: "read" });
      const files = [];
      for await (const entry of directory.values()) {
        if (entry.kind === "file" && /\.nii(?:\.gz)?$/i.test(entry.name)) files.push(await entry.getFile());
      }
      if (request === selection && dialog.open) showFiles(files);
    } catch (exception) {
      if (exception.name === "AbortError" || request !== selection || !dialog.open) return;
      error.hidden = false;
      error.textContent = "Không mở được thư mục. Hãy dùng nút Chọn tệp MRI.";
    }
  });
  confirm.addEventListener("click", () => {
    const files = pending;
    dialog.close();
    importSelectedCase(files);
  });
}

if (browser) {
  wireImportDialog();
} else {
  for (const input of caseInputs) input.addEventListener("change", event => {
    const files = selectedNifti(event.currentTarget.files);
    event.currentTarget.value = "";
    importSelectedCase(files);
  });
}
