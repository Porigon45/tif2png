const channels = ["dic", "red", "green"];
const panels = [...channels, "merge"];
const labels = {dic: "DIC", red: "V", green: "R", merge: "Merge"};
const defaultTone = [0, 100];
const roiFields = ["x", "y", "width", "height"];
const byId = id => document.getElementById(id);
const number = id => byId(id).valueAsNumber;

let serverMode = true;
let groupFiles = {};
let selectedIndices = {dic: 0, red: 0, green: 0};
let sources = null;
const adjusted = new Map();
let imageRequest = 0;
let candidate = null;
let drag = null;
const view = {zoom: 1, x: 0, y: 0};

function referenceSource() {
  return sources && (sources.dic || sources.red || sources.green);
}

function renderTabs(group) {
  for (const c of channels) {
    const files = groupFiles[group]?.[c] || [];
    const container = byId(c + "Tabs");
    container.replaceChildren();
    if (files.length <= 1) continue;
    files.forEach((path, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "tab" + (index === (selectedIndices[c] || 0) ? " active" : "");
      button.textContent = path.split("/").pop();
      button.title = path;
      button.addEventListener("click", () => {
        if (selectedIndices[c] === index) return;
        selectedIndices[c] = index;
        if (c !== "dic") clearCandidate();
        renderTabs(group);
        refresh();
      });
      container.append(button);
    });
  }
}

function updateSuggestButton(group) {
  byId("suggest").disabled = !Boolean(groupFiles[group]?.red?.length && groupFiles[group]?.green?.length);
}

for (const channel of channels) {
  const controls = document.createElement("span");
  controls.innerHTML = `${labels[channel]}
    <label>Black <input id="${channel}Low" type="number" min="0" max="999" value="0"></label>
    <label>White <input id="${channel}High" type="number" min="1" max="1000" value="1000"></label>`;
  byId("levels").append(controls);
}

for (const panel of panels) {
  const name = document.createElement("span");
  name.textContent = labels[panel];
  byId("tones").append(name);
  for (const [field, label, min, max, value] of [
    ["Brightness", "明るさ", -100, 100, 0],
    ["Contrast", "コントラスト", 0, 200, 100],
  ]) {
    const control = document.createElement("label");
    control.innerHTML = `<input type="range" id="${panel + field}" aria-label="${labels[panel]} ${label}"
      min="${min}" max="${max}" value="${value}"><output id="${panel + field}Value">${value}</output>`;
    byId("tones").append(control);
  }
}

function settings() {
  return {
    group: byId("group").value,
    name: byId("panelName").value.trim(),
    selected: {...selectedIndices},
    roi: roiFields.map(number),
    offsets: {red: [number("redX"), number("redY")], green: [number("greenX"), number("greenY")]},
    levels: Object.fromEntries(channels.map(c => [c, [number(c + "Low"), number(c + "High")]])),
    tones: Object.fromEntries(panels.map(c => [c, [number(c + "Brightness"), number(c + "Contrast")]])),
    scale_bar: {enabled: byId("scaleBar").checked, px: number("scaleBarPx")},
  };
}

function scaleBarRect(width, height, barPx) {
  if (!Number.isInteger(barPx) || barPx < 1) return null;
  const barWidth = Math.min(barPx, Math.max(1, width - 2));
  const barHeight = Math.max(2, Math.round(height * 0.025));
  const rawMargin = Math.max(4, Math.round(Math.min(width, height) * 0.06));
  const marginX = Math.min(rawMargin, Math.floor((width - barWidth) / 2));
  const marginY = Math.min(rawMargin, Math.floor((height - barHeight) / 2));
  const x = Math.max(0, width - Math.max(0, marginX) - barWidth);
  const y = Math.max(0, height - Math.max(0, marginY) - barHeight);
  return [x, y, barWidth, barHeight];
}

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

async function request(url, options) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  if (!response.ok) {
    if (contentType.includes("application/json")) {
      throw new Error((await response.json()).error);
    }
    throw new Error(`HTTP ${response.status}`);
  }
  return response;
}

async function loadSource(group, channel, index, [low, high]) {
  if (serverMode) {
    const params = new URLSearchParams({group, channel, index, low, high});
    const response = await request("/image?" + params);
    const headerPx = Number(response.headers.get("x-scale-bar-10um-px") || 0);
    const bitmap = await createImageBitmap(await response.blob());
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext("2d");
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
    if (Number.isInteger(headerPx) && headerPx > 0) imageData.scaleBar10umPx = headerPx;
    return imageData;
  }
  return loadLocalSourceImageData(groupFiles, group, channel, index, [low, high]);
}

function toneValue(value, [brightness, contrast]) {
  return Math.max(0, Math.min(255, Math.floor(
    ((2 * value - 255) * contrast + 25500 + 200 * brightness + 100) / 200
  )));
}

function tonedSource(name, tones, merge) {
  const key = merge ? "merge-" + name : name;
  const signature = merge ? [...tones[name], ...tones.merge].join(",") : tones[name].join(",");
  const cached = adjusted.get(key);
  if (cached?.signature === signature) return cached.canvas;
  const source = sources[name];
  const lut = Uint8Array.from({length: 256}, (_, value) => {
    const toned = toneValue(value, tones[name]);
    return merge ? toneValue(toned, tones.merge) : toned;
  });
  const canvas = cached?.canvas || document.createElement("canvas");
  canvas.width = source.width;
  canvas.height = source.height;
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(source.width, source.height);
  const input = source.data;
  const output = pixels.data;
  const red = name !== "green";
  const green = name !== "red";
  const blue = name === "dic";
  for (let i = 0; i < input.length; i += 4) {
    const value = lut[input[i]];
    output[i] = red ? value : 0;
    output[i + 1] = green ? value : 0;
    output[i + 2] = blue ? value : 0;
    output[i + 3] = 255;
  }
  context.putImageData(pixels, 0, 0);
  adjusted.set(key, {signature, canvas});
  return canvas;
}

async function refresh({center = false, focus = center, autoScaleBar = center} = {}) {
  const token = ++imageRequest;
  const config = settings();
  const present = channels.filter(c => (groupFiles[config.group]?.[c]?.length || 0) > 0);
  sources = null;
  for (const panel of panels) {
    byId(panel).hidden = true;
    byId(panel + "Empty").hidden = true;
  }
  byId("preview").hidden = true;
  byId("export").disabled = true;
  if (!present.length) {
    for (const panel of panels) byId(panel + "Empty").hidden = false;
    status("表示できる画像がありません。", true);
    return;
  }
  status("TIFF を読み込み中…");
  try {
    const entries = await Promise.all(present.map(async c => [
      c, await loadSource(config.group, c, selectedIndices[c] || 0, config.levels[c]),
    ]));
    if (token !== imageRequest) return;
    sources = Object.fromEntries(entries);
    adjusted.clear();
    if (autoScaleBar) {
      const detectedPx = present.map(c => sources[c]?.scaleBar10umPx).find(v => Number.isInteger(v) && v > 0);
      if (detectedPx) byId("scaleBarPx").value = detectedPx;
    }
    if (center) {
      const maxWidth = Math.min(...present.map(c => sources[c].width));
      const maxHeight = Math.min(...present.map(c => sources[c].height));
      byId("width").value = Math.min(number("width") || 160, maxWidth);
      byId("height").value = Math.min(number("height") || 160, maxHeight);
      byId("x").value = Math.floor((maxWidth - number("width")) / 2);
      byId("y").value = Math.floor((maxHeight - number("height")) / 2);
    }
    if (focus) centerViewOnRoi();
    else setViewOrigin(view.x, view.y);
    draw();
  } catch (error) {
    if (token === imageRequest) status(error.message, true);
  }
}

function paint(context, panel, config, originX, originY, overlay = false) {
  const names = panel === "merge" ? ["red", "green"] : [panel];
  if (overlay) names.push(...["red", "green"].filter(c => Boolean(sources?.[c])));
  for (const [index, name] of names.entries()) {
    if (!sources?.[name]) continue;
    const [dx, dy] = config.offsets[name] || [0, 0];
    if (!Number.isInteger(dx) || !Number.isInteger(dy)) continue;
    context.globalCompositeOperation = index ? "lighter" : "source-over";
    context.globalAlpha = overlay && index ? 0.6 : 1;
    context.drawImage(tonedSource(name, config.tones, panel === "merge"), originX + dx, originY + dy);
  }
  context.globalAlpha = 1;
  context.globalCompositeOperation = "source-over";
}

function setViewOrigin(x, y) {
  const ref = referenceSource();
  if (!ref) return;
  const {width, height} = ref;
  view.x = Math.max(0, Math.min(width - width / view.zoom, x));
  view.y = Math.max(0, Math.min(height - height / view.zoom, y));
}

function centerViewOnRoi() {
  const ref = referenceSource();
  if (!ref) return;
  const {width, height} = ref;
  const [x, y, roiWidth, roiHeight] = settings().roi;
  const centerX = Number.isFinite(x + roiWidth) && roiWidth > 0 ? x + roiWidth / 2 : width / 2;
  const centerY = Number.isFinite(y + roiHeight) && roiHeight > 0 ? y + roiHeight / 2 : height / 2;
  setViewOrigin(centerX - width / (2 * view.zoom), centerY - height / (2 * view.zoom));
}

function setZoom(percent) {
  view.zoom = percent / 100;
  centerViewOnRoi();
  draw(false);
}

function draw(updatePreview = true) {
  const ref = referenceSource();
  if (!ref) return;
  const config = settings();
  const [x, y, width, height] = config.roi;
  const present = channels.filter(c => Boolean(sources[c]));
  const hasAllChannels = present.length === channels.length;
  const validRoi = config.roi.every(Number.isInteger) && width > 0 && height > 0;
  const inBounds = validRoi && present.every(c => {
    const [dx, dy] = config.offsets[c] || [0, 0];
    return [dx, dy].every(Number.isInteger) &&
      x >= dx && y >= dy && x + width <= dx + sources[c].width &&
      y + height <= dy + sources[c].height;
  });
  for (const panel of panels) {
    const hasImage = panel === "merge" ? Boolean(sources.red && sources.green) : Boolean(sources[panel]);
    const canvas = byId(panel);
    const empty = byId(panel + "Empty");
    canvas.hidden = !hasImage;
    empty.hidden = hasImage;
    if (!hasImage) continue;
    if (canvas.width !== ref.width) canvas.width = ref.width;
    if (canvas.height !== ref.height) canvas.height = ref.height;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.save();
    context.scale(view.zoom, view.zoom);
    context.translate(-view.x, -view.y);
    context.imageSmoothingEnabled = false;
    paint(context, panel, config, 0, 0, panel === "dic" && byId("overlay").checked);
    if (validRoi) {
      context.strokeStyle = inBounds ? "#4ef0ef" : "#ff805c";
      context.lineWidth = Math.max(2, canvas.width / 280) / view.zoom;
      context.strokeRect(x, y, width, height);
    }
    context.restore();
  }
  if (!updatePreview) return;
  const preview = byId("preview");
  if (!hasAllChannels) {
    preview.hidden = true;
    byId("export").disabled = true;
    const missing = channels.filter(c => !sources[c]).map(c => labels[c]);
    status(`画像なし（${missing.join("・")}）のため書き出しできません。`);
    return;
  }
  preview.hidden = !inBounds;
  byId("export").disabled = !inBounds;
  if (!inBounds) {
    status("整数で指定し、枠全体を3チャネル共通の範囲内に置いてください。", true);
    return;
  }
  if (config.scale_bar.enabled && (!Number.isInteger(config.scale_bar.px) || config.scale_bar.px < 1)) {
    preview.hidden = true;
    byId("export").disabled = true;
    status("スケールバーの長さ（px）は正の整数で指定してください。", true);
    return;
  }
  preview.width = width * panels.length;
  preview.height = height;
  const context = preview.getContext("2d");
  panels.forEach((panel, index) => {
    context.save();
    context.beginPath();
    context.rect(index * width, 0, width, height);
    context.clip();
    paint(context, panel, config, index * width - x, -y);
    context.restore();
  });
  if (config.scale_bar.enabled) {
    const rect = scaleBarRect(width, height, config.scale_bar.px);
    if (rect) {
      context.fillStyle = "#ffff00";
      context.fillRect(...rect);
    }
  }
  status(`各パネル ${width} × ${height} px、出力 ${preview.width} × ${height} px`);
}

function position(event) {
  const canvas = event.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width / canvas.width, rect.height / canvas.height);
  const left = rect.left + (rect.width - canvas.width * scale) / 2;
  const top = rect.top + (rect.height - canvas.height * scale) / 2;
  return [(event.clientX - left) / scale, (event.clientY - top) / scale];
}

function movePointer(event) {
  if (drag?.id !== event.pointerId) return;
  const [px, py] = position(event);
  if (drag.pan) {
    setViewOrigin(drag.x - (px - drag.px) / view.zoom, drag.y - (py - drag.py) / view.zoom);
    draw(false);
    return;
  }
  byId("x").value = Math.max(0, Math.round(view.x + px / view.zoom - drag.dx));
  byId("y").value = Math.max(0, Math.round(view.y + py / view.zoom - drag.dy));
  draw();
}

for (const panel of panels) {
  const canvas = byId(panel);
  canvas.addEventListener("pointerdown", event => {
    if (!sources || event.button !== 0 || drag) return;
    const [px, py] = position(event);
    if (px < 0 || py < 0 || px >= canvas.width || py >= canvas.height) return;
    if (event.shiftKey || byId("panMode").checked) {
      drag = {id: event.pointerId, pan: true, px, py, x: view.x, y: view.y};
      byId("views").classList.add("panning");
    } else {
      const [x, y, width, height] = settings().roi;
      if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) return;
      const imageX = view.x + px / view.zoom;
      const imageY = view.y + py / view.zoom;
      const inside = imageX >= x && imageY >= y && imageX <= x + width && imageY <= y + height;
      drag = {id: event.pointerId, dx: inside ? imageX - x : width / 2, dy: inside ? imageY - y : height / 2};
    }
    canvas.setPointerCapture(event.pointerId);
    movePointer(event);
  });
  canvas.addEventListener("pointermove", movePointer);
  canvas.addEventListener("lostpointercapture", () => {
    drag = null;
    byId("views").classList.remove("panning");
  });
}

byId("zoom").addEventListener("change", () => {
  const value = number("zoom");
  const percent = Number.isFinite(value) ? Math.max(100, Math.min(800, Math.round(value))) : 100;
  byId("zoom").value = percent;
  setZoom(percent);
});
byId("focusRoi").addEventListener("click", () => {
  centerViewOnRoi();
  draw(false);
});
byId("resetZoom").addEventListener("click", () => {
  byId("zoom").value = 100;
  byId("panMode").checked = false;
  byId("views").classList.remove("pan-mode");
  setZoom(100);
});
byId("panMode").addEventListener("change", event => {
  byId("views").classList.toggle("pan-mode", event.target.checked);
});

function clearCandidate() {
  candidate = null;
  byId("apply").disabled = true;
  byId("candidate").textContent = "";
}

byId("group").addEventListener("change", () => {
  const group = byId("group").value;
  clearCandidate();
  selectedIndices = {dic: 0, red: 0, green: 0};
  renderTabs(group);
  updateSuggestButton(group);
  byId("panelName").value = group.split("/").pop();
  for (const id of ["redX", "redY", "greenX", "greenY"]) byId(id).value = 0;
  refresh({center: true});
});
for (const id of [...roiFields, "redX", "redY", "greenX", "greenY", "overlay", "scaleBar", "scaleBarPx"]) {
  byId(id).addEventListener("input", () => draw());
}
byId("levels").addEventListener("change", () => refresh());
byId("tones").addEventListener("input", event => {
  byId(event.target.id + "Value").value = event.target.value;
  draw();
});

byId("suggest").addEventListener("click", async () => {
  const {group} = settings();
  byId("suggest").disabled = true;
  clearCandidate();
  try {
    let shift, score;
    if (serverMode) {
      const params = new URLSearchParams({
        group,
        red: selectedIndices.red || 0,
        green: selectedIndices.green || 0,
      });
      const response = await request("/suggest?" + params);
      ({shift, score} = await response.json());
    } else {
      const [redImg, greenImg] = await Promise.all([
        loadLocalChannel(groupFiles, group, "red", selectedIndices.red || 0),
        loadLocalChannel(groupFiles, group, "green", selectedIndices.green || 0),
      ]);
      ({shift, score} = suggestGreenShiftLocal(redImg, greenImg));
    }
    if (settings().group !== group) return;
    const [dx, dy] = shift;
    byId("candidate").textContent = `V に対して (${dx}, ${dy}) px。反映後に確認してください。`;
    if (score > 0) {
      candidate = shift;
      byId("apply").disabled = false;
    } else {
      byId("candidate").textContent = "位置合わせに使える候補が見つかりません。";
    }
  } catch (error) {
    status(error.message, true);
  } finally {
    updateSuggestButton(settings().group);
  }
});
byId("apply").addEventListener("click", () => {
  byId("greenX").value = number("redX") + candidate[0];
  byId("greenY").value = number("redY") + candidate[1];
  draw();
});

byId("recipe").addEventListener("change", async event => {
  const input = event.currentTarget;
  if (!input.files.length) return;
  try {
    const recipe = JSON.parse(await input.files[0].text());
    const available = [...byId("group").options].some(option => option.value === recipe.group);
    const isIntegerList = (value, length) => Array.isArray(value) &&
      value.length === length && value.every(Number.isInteger);
    const validTone = tone => isIntegerList(tone, 2) && tone[0] >= -100 && tone[0] <= 100 &&
      tone[1] >= 0 && tone[1] <= 200;
    if (![1, 2].includes(recipe.version) || !available || !isIntegerList(recipe.roi, 4) ||
        !["red", "green"].every(c => isIntegerList(recipe.offsets?.[c], 2)) ||
        !channels.every(c => isIntegerList(recipe.levels?.[c], 2)) ||
        (recipe.version === 2 && !panels.every(c => validTone(recipe.tones?.[c])))) {
      throw new Error("設定 JSON の形式、または撮影セットを確認してください。");
    }
    byId("group").value = recipe.group;
    selectedIndices = {dic: 0, red: 0, green: 0};
    for (const c of channels) {
      const idx = (groupFiles[recipe.group]?.[c] || []).indexOf(recipe.sources?.[c]);
      if (idx >= 0) selectedIndices[c] = idx;
    }
    renderTabs(recipe.group);
    updateSuggestButton(recipe.group);
    const fileStem = input.files[0].name.replace(/\.json$/i, "");
    byId("panelName").value = typeof recipe.name === "string" && recipe.name.trim()
      ? recipe.name.trim()
      : (fileStem.startsWith("panel-") ? fileStem.slice(6) : recipe.group.split("/").pop());
    roiFields.forEach((field, i) => { byId(field).value = recipe.roi[i]; });
    for (const c of ["red", "green"]) {
      [byId(c + "X").value, byId(c + "Y").value] = recipe.offsets[c];
    }
    for (const c of channels) {
      [byId(c + "Low").value, byId(c + "High").value] = recipe.levels[c];
    }
    for (const c of panels) {
      const [brightness, contrast] = recipe.version === 2 ? recipe.tones[c] : defaultTone;
      byId(c + "Brightness").value = byId(c + "BrightnessValue").value = brightness;
      byId(c + "Contrast").value = byId(c + "ContrastValue").value = contrast;
    }
    if (recipe.scale_bar && typeof recipe.scale_bar === "object") {
      byId("scaleBar").checked = Boolean(recipe.scale_bar.enabled);
      if (Number.isInteger(recipe.scale_bar.px) && recipe.scale_bar.px > 0) {
        byId("scaleBarPx").value = recipe.scale_bar.px;
      }
    }
    clearCandidate();
    await refresh({focus: true, autoScaleBar: !recipe.scale_bar});
  } catch (error) {
    status(error.message, true);
  } finally {
    input.value = "";
  }
});

byId("export").addEventListener("click", async () => {
  byId("export").disabled = true;
  try {
    const config = settings();
    if (serverMode) {
      const response = await request("/export", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(config),
      });
      const {saved} = await response.json();
      status(`${saved}.png / .tif / .json を保存しました。`);
    } else {
      draw(true);
      const message = await exportPanelLocal({
        config,
        groupFiles,
        channels,
        panels,
        defaultTone,
        previewCanvas: byId("preview"),
      });
      status(message);
    }
  } catch (error) {
    status(error.message, true);
  } finally {
    byId("export").disabled = byId("preview").hidden;
  }
});

async function applyGroups({folder, groups}) {
  if (folder) byId("currentFolder").textContent = folder;
  groupFiles = groups || {};
  const names = Object.keys(groupFiles);
  byId("group").replaceChildren(...names.map(group => new Option(group, group)));
  selectedIndices = {dic: 0, red: 0, green: 0};
  clearCandidate();
  for (const id of ["redX", "redY", "greenX", "greenY"]) byId(id).value = 0;
  if (names.length) {
    renderTabs(names[0]);
    updateSuggestButton(names[0]);
    byId("panelName").value = names[0].split("/").pop();
    await refresh({center: true});
  } else {
    for (const c of channels) byId(c + "Tabs").replaceChildren();
    byId("suggest").disabled = true;
    sources = null;
    for (const panel of panels) {
      byId(panel).hidden = true;
      byId(panel + "Empty").hidden = false;
    }
    byId("preview").hidden = true;
    byId("export").disabled = true;
    byId("panelName").value = "";
    status("撮影セットが見つかりません。", true);
  }
}

byId("folderInput").addEventListener("change", async event => {
  const result = registerLocalFileList(event.target.files);
  event.target.value = "";
  if (result) await applyGroups(result);
});

byId("selectFolder").addEventListener("click", async () => {
  byId("selectFolder").disabled = true;
  try {
    if (serverMode) {
      const response = await request("/folder", {method: "POST"});
      const data = await response.json();
      if (!data.cancelled) await applyGroups(data);
    } else if (typeof window.showDirectoryPicker === "function") {
      const result = await selectLocalDirectoryWithPicker();
      if (result) await applyGroups(result);
    } else {
      byId("folderInput").click();
    }
  } catch (error) {
    if (error?.name !== "AbortError") status(error.message, true);
  } finally {
    byId("selectFolder").disabled = false;
  }
});

async function start() {
  if (location.protocol.startsWith("http")) {
    try {
      const response = await request("/groups");
      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        serverMode = true;
        await applyGroups(await response.json());
        return;
      }
    } catch {}
  }
  serverMode = false;
  for (const panel of panels) {
    byId(panel).hidden = true;
    byId(panel + "Empty").hidden = false;
  }
  byId("suggest").disabled = true;
  status("「フォルダを選択…」から TIFF フォルダを選択してください。");
}
start();

