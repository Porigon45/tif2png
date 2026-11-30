// Browser-only backend for running on GitHub Pages or without the Python server.
// Handles local folder scanning, TIFF decoding/encoding, 2D FFT alignment, and file export.

const CHANNEL_PATTERN = /^(.+)-(dic|red|green)(?:[-_ ]?\d+|\(\d+\))?$/i;
let localEntries = {};
const channelCache = new Map();

function rintByte(x) {
  const clamped = Math.max(0, Math.min(1, x)) * 255;
  const floor = Math.floor(clamped);
  const diff = clamped - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return (floor & 1) === 0 ? floor : floor + 1;
}

function decodePackBits(src, expectedLength) {
  const out = new Uint8Array(expectedLength);
  let i = 0, o = 0;
  while (i < src.length && o < expectedLength) {
    const n = (src[i++] << 24) >> 24;
    if (n >= 0) {
      const count = n + 1;
      for (let k = 0; k < count && i < src.length && o < expectedLength; k++) out[o++] = src[i++];
    } else if (n !== -128) {
      const count = 1 - n;
      const val = src[i++];
      for (let k = 0; k < count && o < expectedLength; k++) out[o++] = val;
    }
  }
  return out;
}

function decodeLzw(src, expectedLength) {
  for (const earlyChange of [1, 0]) {
    const out = new Uint8Array(expectedLength);
    let outPos = 0, bitPos = 0, codeSize = 9;
    const clearCode = 256, eoiCode = 257;
    const prefix = new Int32Array(4096);
    const suffix = new Uint8Array(4096);
    const length = new Uint16Array(4096);
    const stack = new Uint8Array(4096);
    let nextCode = 258, oldCode = -1, firstChar = 0, ok = true;

    const resetTable = () => {
      for (let i = 0; i < 256; i++) {
        prefix[i] = -1;
        suffix[i] = i;
        length[i] = 1;
      }
      nextCode = 258;
      codeSize = 9;
      oldCode = -1;
    };
    resetTable();

    const totalBits = src.length * 8;
    while (bitPos + codeSize <= totalBits && outPos < expectedLength) {
      let code = 0;
      for (let b = 0; b < codeSize; b++) {
        const idx = bitPos + b;
        code = (code << 1) | ((src[idx >> 3] >> (7 - (idx & 7))) & 1);
      }
      bitPos += codeSize;
      if (code === eoiCode) break;
      if (code === clearCode) {
        resetTable();
        continue;
      }
      let cur = code, sp = 0;
      if (code < nextCode) {
        while (cur >= 0) {
          stack[sp++] = suffix[cur];
          cur = prefix[cur];
        }
      } else if (code === nextCode && oldCode >= 0) {
        stack[sp++] = firstChar;
        cur = oldCode;
        while (cur >= 0) {
          stack[sp++] = suffix[cur];
          cur = prefix[cur];
        }
      } else {
        ok = false;
        break;
      }
      firstChar = stack[sp - 1];
      while (sp > 0 && outPos < expectedLength) out[outPos++] = stack[--sp];
      if (oldCode >= 0 && nextCode < 4096) {
        prefix[nextCode] = oldCode;
        suffix[nextCode] = firstChar;
        length[nextCode] = length[oldCode] + 1;
        nextCode++;
        const limit = (1 << codeSize) - earlyChange;
        if (nextCode >= limit && codeSize < 12) codeSize++;
      }
      oldCode = code;
    }
    if (ok && outPos === expectedLength) return out;
  }
  throw new Error("LZW 圧縮 TIFF の展開に失敗しました。");
}

async function decodeDeflate(src) {
  for (const format of ["deflate", "deflate-raw"]) {
    try {
      const ds = new DecompressionStream(format);
      const writer = ds.writable.getWriter();
      writer.write(src);
      writer.close();
      return new Uint8Array(await new Response(ds.readable).arrayBuffer());
    } catch {}
  }
  throw new Error("Deflate 圧縮 TIFF の展開に失敗しました。");
}

function applyHorizontalPredictor(bytes, width, rows, samplesPerPixel, bitsPerSample, littleEndian) {
  const bytesPerSample = bitsPerSample >> 3;
  const stride = samplesPerPixel * bytesPerSample;
  const rowBytes = width * stride;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let r = 0; r < rows; r++) {
    const rowOffset = r * rowBytes;
    if (rowOffset + rowBytes > bytes.length) break;
    if (bytesPerSample === 1) {
      for (let i = stride; i < rowBytes; i++) {
        bytes[rowOffset + i] = (bytes[rowOffset + i] + bytes[rowOffset + i - stride]) & 0xff;
      }
    } else if (bytesPerSample === 2) {
      for (let i = stride; i < rowBytes; i += 2) {
        const prev = view.getUint16(rowOffset + i - stride, littleEndian);
        const cur = view.getUint16(rowOffset + i, littleEndian);
        view.setUint16(rowOffset + i, (prev + cur) & 0xffff, littleEndian);
      }
    } else if (bytesPerSample === 4) {
      for (let i = stride; i < rowBytes; i += 4) {
        const prev = view.getUint32(rowOffset + i - stride, littleEndian);
        const cur = view.getUint32(rowOffset + i, littleEndian);
        view.setUint32(rowOffset + i, (prev + cur) >>> 0, littleEndian);
      }
    }
  }
}

async function decodeTiffChannel(buffer, channel) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8) throw new Error("TIFF ファイルが小さすぎます。");
  const bom = view.getUint16(0, false);
  const le = bom === 0x4949 ? true : bom === 0x4d4d ? false : null;
  if (le === null || view.getUint16(2, le) !== 42) {
    throw new Error("未対応の TIFF ヘッダです。");
  }
  const ifdOffset = view.getUint32(4, le);
  const numEntries = view.getUint16(ifdOffset, le);
  const typeSizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8};
  const tags = {};
  for (let i = 0; i < numEntries; i++) {
    const entryOffset = ifdOffset + 2 + i * 12;
    const tag = view.getUint16(entryOffset, le);
    const type = view.getUint16(entryOffset + 2, le);
    const count = view.getUint32(entryOffset + 4, le);
    const size = (typeSizes[type] || 1) * count;
    const valOffset = size <= 4 ? entryOffset + 8 : view.getUint32(entryOffset + 8, le);
    const values = [];
    if (type === 2) {
      const bytes = new Uint8Array(buffer, valOffset, Math.max(0, count));
      let str = "";
      for (let k = 0; k < bytes.length; k++) {
        if (bytes[k] !== 0) str += String.fromCharCode(bytes[k]);
      }
      values.push(str);
    } else {
      for (let k = 0; k < count; k++) {
        const pos = valOffset + k * (typeSizes[type] || 1);
        if (type === 1 || type === 7) values.push(view.getUint8(pos));
        else if (type === 3) values.push(view.getUint16(pos, le));
        else if (type === 4) values.push(view.getUint32(pos, le));
        else if (type === 5) values.push(view.getUint32(pos, le) / (view.getUint32(pos + 4, le) || 1));
        else if (type === 6) values.push(view.getInt8(pos));
        else if (type === 8) values.push(view.getInt16(pos, le));
        else if (type === 9) values.push(view.getInt32(pos, le));
        else if (type === 11) values.push(view.getFloat32(pos, le));
        else if (type === 12) values.push(view.getFloat64(pos, le));
      }
    }
    tags[tag] = values;
  }

  const width = tags[256]?.[0];
  const height = tags[257]?.[0];
  if (!width || !height) throw new Error("TIFF の画像サイズを取得できません。");
  const bitsPerSample = tags[258]?.[0] || 8;
  const compression = tags[259]?.[0] || 1;
  const photometric = tags[262]?.[0] ?? 1;
  const stripOffsets = tags[273] || tags[324] || [];
  const samplesPerPixel = tags[277]?.[0] || (tags[258]?.length || 1);
  const rowsPerStrip = Math.min(height, tags[278]?.[0] || tags[323]?.[0] || height);
  const stripByteCounts = tags[279] || tags[325] || [];
  const planarConfig = tags[284]?.[0] || 1;
  const predictor = tags[317]?.[0] || 1;
  const colorMap = tags[320] || null;
  const sampleFormat = tags[339]?.[0] || 1;

  if (tags[322]) throw new Error("タイル形式の TIFF はブラウザ単独モードで未対応です。");
  if (![8, 16, 32, 64].includes(bitsPerSample)) {
    throw new Error(`${bitsPerSample}-bit TIFF は未対応です。`);
  }

  const bytesPerSample = bitsPerSample >> 3;
  const chunkySamples = planarConfig === 1 ? samplesPerPixel : 1;
  const totalPixels = width * height;
  const rawBytes = new Uint8Array(totalPixels * samplesPerPixel * bytesPerSample);
  const stripsPerPlane = Math.ceil(height / rowsPerStrip);

  for (let s = 0; s < stripOffsets.length; s++) {
    const plane = planarConfig === 2 ? Math.floor(s / stripsPerPlane) : 0;
    const stripInPlane = planarConfig === 2 ? s % stripsPerPlane : s;
    const rowStart = stripInPlane * rowsPerStrip;
    if (rowStart >= height) continue;
    const rows = Math.min(rowsPerStrip, height - rowStart);
    const expected = width * rows * chunkySamples * bytesPerSample;
    const byteCount = stripByteCounts[s] ?? expected;
    const compressed = new Uint8Array(buffer, stripOffsets[s], byteCount);
    let chunk;
    if (compression === 1) chunk = compressed.slice(0, expected);
    else if (compression === 5) chunk = decodeLzw(compressed, expected);
    else if (compression === 8 || compression === 32946) chunk = await decodeDeflate(compressed);
    else if (compression === 32773) chunk = decodePackBits(compressed, expected);
    else throw new Error(`未対応の TIFF 圧縮方式 (${compression}) です。`);

    if (predictor === 2) {
      applyHorizontalPredictor(chunk, width, rows, chunkySamples, bitsPerSample, le);
    }

    if (planarConfig === 1) {
      rawBytes.set(chunk.subarray(0, expected), rowStart * width * samplesPerPixel * bytesPerSample);
    } else if (plane < samplesPerPixel) {
      for (let p = 0; p < width * rows; p++) {
        const dst = ((rowStart * width + p) * samplesPerPixel + plane) * bytesPerSample;
        const src = p * bytesPerSample;
        for (let b = 0; b < bytesPerSample; b++) rawBytes[dst + b] = chunk[src + b];
      }
    }
  }

  const rawView = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
  let white = 1.0;
  if (sampleFormat === 1) {
    white = bitsPerSample === 8 ? 255 : bitsPerSample === 16 ? 65535 : 4294967295;
  } else if (sampleFormat === 2) {
    white = bitsPerSample === 8 ? 127 : bitsPerSample === 16 ? 32767 : 2147483647;
  }

  const readSample = byteIndex => {
    if (sampleFormat === 3) {
      return bitsPerSample === 32 ? rawView.getFloat32(byteIndex, le) : rawView.getFloat64(byteIndex, le);
    }
    if (sampleFormat === 2) {
      if (bitsPerSample === 8) return rawView.getInt8(byteIndex);
      if (bitsPerSample === 16) return rawView.getInt16(byteIndex, le);
      return rawView.getInt32(byteIndex, le);
    }
    if (bitsPerSample === 8) return rawView.getUint8(byteIndex);
    if (bitsPerSample === 16) return rawView.getUint16(byteIndex, le);
    return rawView.getUint32(byteIndex, le);
  };

  const out = new Float32Array(totalPixels);
  const isSingleChannel = samplesPerPixel === 1 && photometric !== 3;
  for (let i = 0; i < totalPixels; i++) {
    const base = i * samplesPerPixel * bytesPerSample;
    let val;
    if (isSingleChannel) {
      let s = readSample(base);
      if (photometric === 0 && sampleFormat === 1) s = white - s;
      val = s / white;
    } else if (photometric === 3 && colorMap) {
      const idx = readSample(base);
      const nColors = 1 << bitsPerSample;
      const r = (colorMap[idx] || 0) / 65535;
      const g = (colorMap[idx + nColors] || 0) / 65535;
      const b = (colorMap[idx + 2 * nColors] || 0) / 65535;
      val = channel === "dic" ? 0.299 * r + 0.587 * g + 0.114 * b : channel === "red" ? r : g;
    } else {
      const r = readSample(base) / white;
      const g = samplesPerPixel > 1 ? readSample(base + bytesPerSample) / white : r;
      const b = samplesPerPixel > 2 ? readSample(base + 2 * bytesPerSample) / white : r;
      if (channel === "dic") {
        const r8 = Math.max(0, Math.min(255, Math.round(r * 255)));
        const g8 = Math.max(0, Math.min(255, Math.round(g * 255)));
        const b8 = Math.max(0, Math.min(255, Math.round(b * 255)));
        val = ((r8 * 19595 + g8 * 38470 + b8 * 7471 + 32768) >> 16) / 255;
      } else {
        val = channel === "red" ? r : g;
      }
    }
    out[i] = Number.isFinite(val) ? Math.max(0, Math.min(1, val)) : 0;
  }
  const scaleBar10umPx = detectScaleBarFromTags(tags) || detectBakedScaleBarPx(out, width, height);
  return {width, height, data: out, scaleBar10umPx};
}

function detectScaleBarFromTags(tags) {
  const xRes = tags[282]?.[0] || 0;
  const resUnit = tags[296]?.[0] || 1;
  const textParts = [];
  for (const [tag, val] of Object.entries(tags)) {
    if (typeof val?.[0] === "string") textParts.push(val[0]);
  }
  const desc = textParts.join("\n");

  if (desc) {
    const omeMatch = /PhysicalSizeX\s*=\s*["']([0-9.eE+-]+)["']/i.exec(desc);
    if (omeMatch) {
      let umPerPx = parseFloat(omeMatch[1]);
      const unitMatch = /PhysicalSizeXUnit\s*=\s*["']([^"']+)["']/i.exec(desc);
      const unit = (unitMatch?.[1] || "um").toLowerCase();
      if (unit === "nm") umPerPx /= 1000;
      else if (unit === "mm") umPerPx *= 1000;
      else if (unit === "m") umPerPx *= 1e6;
      if (umPerPx > 0.005 && umPerPx < 10) return Math.max(1, Math.round(10 / umPerPx));
    }

    const ijUnitMatch = /\bunit\s*=\s*([^\r\n]+)/i.exec(desc);
    if (ijUnitMatch && xRes > 0) {
      const u = ijUnitMatch[1].trim().toLowerCase();
      if (["um", "µm", "\u00b5m", "micron", "microns"].includes(u) || u.includes("00b5m")) {
        const px = Math.round(10 * xRes);
        if (px >= 2 && px <= 2000) return px;
      } else if (u === "nm") {
        const px = Math.round(10000 * xRes);
        if (px >= 2 && px <= 2000) return px;
      }
    }

    const calMatch = /(?:MicrometerPerPixel|um\/pixel|µm\/pixel|um\/px|µm\/px|spatial-calibration-x|PixelSizeX|dCalibration)\s*[:=]\s*["']?([0-9.eE+-]+)/i.exec(desc);
    if (calMatch) {
      const umPerPx = parseFloat(calMatch[1]);
      if (umPerPx > 0.005 && umPerPx < 10) return Math.max(1, Math.round(10 / umPerPx));
    }

    const meterMatch = /(?:MeterPerPixel)\s*[:=]\s*["']?([0-9.eE+-]+)/i.exec(desc);
    if (meterMatch) {
      const umPerPx = parseFloat(meterMatch[1]) * 1e6;
      if (umPerPx > 0.005 && umPerPx < 10) return Math.max(1, Math.round(10 / umPerPx));
    }
  }

  if (resUnit === 3 && xRes >= 2000) {
    const px = Math.round(xRes / 1000);
    if (px >= 2 && px <= 2000) return px;
  } else if (resUnit === 2 && xRes >= 5080) {
    const px = Math.round((10 * xRes) / 25400);
    if (px >= 2 && px <= 2000) return px;
  } else if (resUnit === 1 && xRes >= 0.2 && xRes <= 200) {
    const px = Math.round(10 * xRes);
    if (px >= 2 && px <= 2000) return px;
  }
  return null;
}

function detectBakedScaleBarPx(data, width, height) {
  const minW = 12, maxW = Math.floor(width / 3);
  if (maxW < minW || height < 20) return null;
  const yStart = Math.floor(height * 0.78);

  for (const isWhite of [true, false]) {
    const matchPixel = v => (isWhite ? v >= 0.98 : v <= 0.01);
    const active = new Map();
    let bestWidth = null;
    let bestScore = 0;

    for (let y = yStart; y < height; y++) {
      const rowOffset = y * width;
      const currentRuns = new Set();
      let x = 0;
      while (x < width) {
        if (!matchPixel(data[rowOffset + x])) {
          x++;
          continue;
        }
        const x0 = x;
        while (x < width && matchPixel(data[rowOffset + x])) x++;
        const runW = x - x0;
        if (runW >= minW && runW <= maxW && x0 > 2 && x < width - 2) {
          const key = `${x0}:${runW}`;
          currentRuns.add(key);
          active.set(key, (active.get(key) || 0) + 1);
        }
      }
      for (const [key, runH] of active.entries()) {
        if (!currentRuns.has(key)) {
          active.delete(key);
          if (runH >= 2 && runH <= 24) {
            const [, wStr] = key.split(":");
            const w = Number(wStr);
            const score = runH * w;
            if (score > bestScore) {
              bestScore = score;
              bestWidth = w;
            }
          }
        }
      }
    }
    if (bestWidth) return bestWidth;
  }
  return null;
}

async function loadLocalChannel(groupFiles, group, channel, index) {
  const relPath = groupFiles[group]?.[channel]?.[index] || groupFiles[group]?.[channel]?.[0];
  const entry = localEntries[relPath];
  if (!entry) throw new Error(`${channel.toUpperCase()} の画像がありません。`);
  const file = entry.file || await entry.fileHandle.getFile();
  const cacheKey = `${relPath}:${channel}:${file.lastModified}:${file.size}`;
  if (channelCache.has(cacheKey)) return channelCache.get(cacheKey);
  const buffer = await file.arrayBuffer();
  const decoded = await decodeTiffChannel(buffer, channel);
  if (channelCache.size >= 9) {
    const oldestKey = channelCache.keys().next().value;
    channelCache.delete(oldestKey);
  }
  channelCache.set(cacheKey, decoded);
  return decoded;
}

async function loadLocalSourceImageData(groupFiles, group, channel, index, [low, high]) {
  if (!Number.isInteger(low) || !Number.isInteger(high) || !(0 <= low && low < high && high <= 1000)) {
    throw new Error("表示範囲は 0 ≤ Black < White ≤ 1000 です。");
  }
  const {width, height, data, scaleBar10umPx} = await loadLocalChannel(groupFiles, group, channel, index);
  const imageData = new ImageData(width, height);
  imageData.scaleBar10umPx = scaleBar10umPx;
  const out = imageData.data;
  const scale = 1 / (high - low);
  for (let i = 0; i < data.length; i++) {
    const v = rintByte((data[i] * 1000 - low) * scale);
    const p = i * 4;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  return imageData;
}

function fftRadix2(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = sign * 2 * Math.PI / len;
    const wLenRe = Math.cos(angle), wLenIm = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wRe = 1, wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

const bluesteinCache = new Map();
function getBluesteinPlan(n, inverse) {
  const key = `${n}:${inverse ? 1 : 0}`;
  if (bluesteinCache.has(key)) return bluesteinCache.get(key);
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const wRe = new Float64Array(n);
  const wIm = new Float64Array(n);
  const bRe = new Float64Array(m);
  const bIm = new Float64Array(m);
  const sign = inverse ? 1 : -1;
  for (let i = 0; i < n; i++) {
    const rem = (i * i) % (2 * n);
    const angle = sign * Math.PI * rem / n;
    const c = Math.cos(angle), s = Math.sin(angle);
    wRe[i] = c;
    wIm[i] = s;
    bRe[i] = c;
    bIm[i] = -s;
    if (i > 0) {
      bRe[m - i] = c;
      bIm[m - i] = -s;
    }
  }
  fftRadix2(bRe, bIm, false);
  const plan = {m, wRe, wIm, bRe, bIm};
  bluesteinCache.set(key, plan);
  return plan;
}

function fft1D(re, im, inverse) {
  const n = re.length;
  if ((n & (n - 1)) === 0) {
    fftRadix2(re, im, inverse);
    return;
  }
  const {m, wRe, wIm, bRe, bIm} = getBluesteinPlan(n, inverse);
  const aRe = new Float64Array(m);
  const aIm = new Float64Array(m);
  for (let i = 0; i < n; i++) {
    aRe[i] = re[i] * wRe[i] - im[i] * wIm[i];
    aIm[i] = re[i] * wIm[i] + im[i] * wRe[i];
  }
  fftRadix2(aRe, aIm, false);
  for (let i = 0; i < m; i++) {
    const tr = aRe[i] * bRe[i] - aIm[i] * bIm[i];
    aIm[i] = aRe[i] * bIm[i] + aIm[i] * bRe[i];
    aRe[i] = tr;
  }
  fftRadix2(aRe, aIm, true);
  const scale = inverse ? 1 / n : 1;
  for (let i = 0; i < n; i++) {
    re[i] = (aRe[i] * wRe[i] - aIm[i] * wIm[i]) * scale;
    im[i] = (aRe[i] * wIm[i] + aIm[i] * wRe[i]) * scale;
  }
}

function fft2D(re, im, width, height, inverse) {
  const rowRe = new Float64Array(width);
  const rowIm = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    const offset = y * width;
    for (let x = 0; x < width; x++) {
      rowRe[x] = re[offset + x];
      rowIm[x] = im[offset + x];
    }
    fft1D(rowRe, rowIm, inverse);
    for (let x = 0; x < width; x++) {
      re[offset + x] = rowRe[x];
      im[offset + x] = rowIm[x];
    }
  }
  const colRe = new Float64Array(height);
  const colIm = new Float64Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      colRe[y] = re[idx];
      colIm[y] = im[idx];
    }
    fft1D(colRe, colIm, inverse);
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      re[idx] = colRe[y];
      im[idx] = colIm[y];
    }
  }
}

function percentileNormalize(arr, pLow = 1.0, pHigh = 99.5) {
  const sorted = Float32Array.from(arr).sort();
  const getPercentile = p => {
    if (!sorted.length) return 0;
    const pos = (p / 100) * (sorted.length - 1);
    const base = Math.floor(pos);
    const rest = pos - base;
    return sorted[base + 1] !== undefined
      ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
      : sorted[base];
  };
  const lo = getPercentile(pLow);
  let hi = getPercentile(pHigh);
  if (hi <= lo) hi = lo + 1e-6;
  const out = new Float64Array(arr.length);
  const inv = 1 / (hi - lo);
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.max(0, Math.min(1, (arr[i] - lo) * inv));
  }
  return out;
}

function suggestGreenShiftLocal(redImg, greenImg, maxShift = 30) {
  const h = Math.min(redImg.height, greenImg.height);
  const w = Math.min(redImg.width, greenImg.width);
  const y0 = Math.floor(h / 10), y1 = Math.max(1, Math.floor((4 * h) / 5));
  const x0 = Math.floor(w / 10), x1 = Math.max(1, Math.floor((9 * w) / 10));
  const ih = y1 - y0, iw = x1 - x0;
  if (ih <= 1 || iw <= 1) return {shift: [0, 0], score: 0};

  const redSub = new Float32Array(ih * iw);
  const greenSub = new Float32Array(ih * iw);
  for (let y = 0; y < ih; y++) {
    const rRow = (y0 + y) * redImg.width + x0;
    const gRow = (y0 + y) * greenImg.width + x0;
    const dRow = y * iw;
    for (let x = 0; x < iw; x++) {
      redSub[dRow + x] = redImg.data[rRow + x];
      greenSub[dRow + x] = greenImg.data[gRow + x];
    }
  }

  const ref = percentileNormalize(redSub);
  const mov = percentileNormalize(greenSub);
  let meanRef = 0, meanMov = 0;
  for (let i = 0; i < ref.length; i++) {
    meanRef += ref[i];
    meanMov += mov[i];
  }
  meanRef /= ref.length;
  meanMov /= mov.length;

  const wy = new Float64Array(ih);
  const wx = new Float64Array(iw);
  for (let y = 0; y < ih; y++) wy[y] = 0.5 - 0.5 * Math.cos((2 * Math.PI * y) / (ih - 1));
  for (let x = 0; x < iw; x++) wx[x] = 0.5 - 0.5 * Math.cos((2 * Math.PI * x) / (iw - 1));

  const fRe = new Float64Array(ih * iw);
  const fIm = new Float64Array(ih * iw);
  const gRe = new Float64Array(ih * iw);
  const gIm = new Float64Array(ih * iw);
  for (let y = 0; y < ih; y++) {
    const wyVal = wy[y];
    const row = y * iw;
    for (let x = 0; x < iw; x++) {
      const win = wyVal * wx[x];
      fRe[row + x] = (ref[row + x] - meanRef) * win;
      gRe[row + x] = (mov[row + x] - meanMov) * win;
    }
  }

  fft2D(fRe, fIm, iw, ih, false);
  fft2D(gRe, gIm, iw, ih, false);

  for (let i = 0; i < fRe.length; i++) {
    const rRe = fRe[i] * gRe[i] + fIm[i] * gIm[i];
    const rIm = fIm[i] * gRe[i] - fRe[i] * gIm[i];
    const denom = Math.hypot(rRe, rIm) || 1e-8;
    fRe[i] = rRe / denom;
    fIm[i] = rIm / denom;
  }

  fft2D(fRe, fIm, iw, ih, true);

  const corr = new Float64Array(ih * iw);
  const halfY = ih >> 1, halfX = iw >> 1;
  let corrSum = 0;
  for (let y = 0; y < ih; y++) {
    const sy = (y + halfY) % ih;
    for (let x = 0; x < iw; x++) {
      const sx = (x + halfX) % iw;
      const mag = Math.hypot(fRe[y * iw + x], fIm[y * iw + x]);
      corr[sy * iw + sx] = mag;
      corrSum += mag;
    }
  }

  const cy = halfY, cx = halfX;
  const sy0 = Math.max(0, cy - maxShift), sy1 = Math.min(ih, cy + maxShift + 1);
  const sx0 = Math.max(0, cx - maxShift), sx1 = Math.min(iw, cx + maxShift + 1);
  let bestY = sy0, bestX = sx0, bestVal = -1;
  for (let y = sy0; y < sy1; y++) {
    for (let x = sx0; x < sx1; x++) {
      const val = corr[y * iw + x];
      if (val > bestVal) {
        bestVal = val;
        bestY = y;
        bestX = x;
      }
    }
  }
  if (bestVal <= 0) return {shift: [0, 0], score: 0};
  const meanCorr = corrSum / corr.length;
  return {
    shift: [bestX - cx, bestY - cy],
    score: bestVal / (meanCorr + 1e-8),
  };
}

function encodeRgbTiff(imageData) {
  const {width, height, data} = imageData;
  const pixelBytes = width * height * 3;
  const headerAndIfdBytes = 8 + 2 + 10 * 12 + 4 + 6;
  const buffer = new ArrayBuffer(headerAndIfdBytes + pixelBytes);
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  view.setUint16(0, 0x4949, false);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);

  const bitsOffset = 8 + 2 + 10 * 12 + 4;
  const stripOffset = headerAndIfdBytes;
  const entries = [
    [256, 4, 1, width],
    [257, 4, 1, height],
    [258, 3, 3, bitsOffset],
    [259, 3, 1, 1],
    [262, 3, 1, 2],
    [273, 4, 1, stripOffset],
    [277, 3, 1, 3],
    [278, 4, 1, height],
    [279, 4, 1, pixelBytes],
    [284, 3, 1, 1],
  ];
  view.setUint16(8, entries.length, true);
  entries.forEach(([tag, type, count, val], idx) => {
    const pos = 10 + idx * 12;
    view.setUint16(pos, tag, true);
    view.setUint16(pos + 2, type, true);
    view.setUint32(pos + 4, count, true);
    if (type === 3 && count === 1) view.setUint16(pos + 8, val, true);
    else view.setUint32(pos + 8, val, true);
  });
  view.setUint32(10 + entries.length * 12, 0, true);
  view.setUint16(bitsOffset, 8, true);
  view.setUint16(bitsOffset + 2, 8, true);
  view.setUint16(bitsOffset + 4, 8, true);

  let dst = stripOffset;
  for (let i = 0; i < data.length; i += 4) {
    bytes[dst++] = data[i];
    bytes[dst++] = data[i + 1];
    bytes[dst++] = data[i + 2];
  }
  return new Blob([buffer], {type: "image/tiff"});
}

function validatePanelName(value) {
  if (typeof value !== "string") throw new Error("保存名を入力してください。");
  const name = value.trim();
  if (!name) throw new Error("保存名を入力してください。");
  if (name === "." || name === ".." || name.endsWith(".") ||
      [...name].some(c => '<>:"/\\|?*'.includes(c) || c.charCodeAt(0) < 32)) {
    throw new Error("保存名に使えない文字が含まれています。");
  }
  return name;
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function buildGroupsFromEntries(entriesMap) {
  const groups = {};
  const sortedPaths = Object.keys(entriesMap).sort();
  for (const relPath of sortedPaths) {
    const parts = relPath.split("/");
    const fileName = parts.pop();
    const dot = fileName.lastIndexOf(".");
    if (dot < 0) continue;
    const ext = fileName.slice(dot).toLowerCase();
    if (ext !== ".tif" && ext !== ".tiff") continue;
    const stem = fileName.slice(0, dot);
    const parentName = parts[parts.length - 1] || "";
    if (parentName === "fig" && stem.startsWith("panel-")) continue;
    const match = CHANNEL_PATTERN.exec(stem);
    if (!match) continue;
    const prefix = match[1];
    const channel = match[2].toLowerCase();
    const key = [...parts, prefix].join("/");
    groups[key] ??= {dic: [], red: [], green: []};
    groups[key][channel].push(relPath);
  }
  return groups;
}

async function scanDirectoryHandle(dirHandle, prefix = "", out = {}) {
  for await (const [name, handle] of dirHandle.entries()) {
    const relPath = prefix ? `${prefix}/${name}` : name;
    if (handle.kind === "directory") {
      await scanDirectoryHandle(handle, relPath, out);
    } else if (handle.kind === "file") {
      out[relPath] = {relPath, fileHandle: handle, parentDirHandle: dirHandle};
    }
  }
  return out;
}

async function selectLocalDirectoryWithPicker() {
  let dirHandle;
  try {
    dirHandle = await window.showDirectoryPicker({mode: "readwrite"});
  } catch (err) {
    if (err?.name === "AbortError") return null;
    dirHandle = await window.showDirectoryPicker();
  }
  localEntries = await scanDirectoryHandle(dirHandle);
  channelCache.clear();
  return {
    folder: dirHandle.name,
    groups: buildGroupsFromEntries(localEntries),
  };
}

function registerLocalFileList(fileList) {
  const files = [...fileList];
  if (!files.length) return null;
  localEntries = {};
  channelCache.clear();
  let rootName = "";
  for (const file of files) {
    const rawPath = (file.webkitRelativePath || file.name).replace(/\\/g, "/");
    const parts = rawPath.split("/");
    if (!rootName && parts.length > 1) rootName = parts[0];
    const relPath = parts.length > 1 ? parts.slice(1).join("/") : parts[0];
    localEntries[relPath] = {relPath, file};
  }
  return {
    folder: rootName || "選択フォルダ",
    groups: buildGroupsFromEntries(localEntries),
  };
}

async function exportPanelLocal({config, groupFiles, channels, panels, defaultTone, previewCanvas}) {
  const name = validatePanelName(config.name);
  const group = config.group;
  const chosenSources = {};
  for (const ch of channels) {
    const files = groupFiles[group]?.[ch] || [];
    if (!files.length) throw new Error(`${ch.toUpperCase()} の画像がありません。`);
    const idx = config.selected?.[ch] ?? 0;
    chosenSources[ch] = files[idx >= 0 && idx < files.length ? idx : 0];
  }
  if (previewCanvas.hidden) {
    throw new Error("切り抜き枠または設定を確認してください。");
  }
  const recipe = {
    version: 2,
    group,
    name,
    sources: chosenSources,
    roi: config.roi,
    offsets: config.offsets,
    levels: config.levels,
    tones: Object.fromEntries(panels.map(ch => [ch, config.tones?.[ch] || defaultTone])),
    scale_bar: config.scale_bar,
  };
  const pngBlob = await new Promise((resolve, reject) => {
    previewCanvas.toBlob(
      blob => (blob ? resolve(blob) : reject(new Error("PNG の生成に失敗しました。"))),
      "image/png"
    );
  });
  const previewData = previewCanvas.getContext("2d").getImageData(0, 0, previewCanvas.width, previewCanvas.height);
  const tifBlob = encodeRgbTiff(previewData);
  const jsonBlob = new Blob([JSON.stringify(recipe, null, 2)], {type: "application/json"});
  const base = `panel-${name}`;

  const dicRelPath = chosenSources.dic;
  const dicEntry = localEntries[dicRelPath];
  if (dicEntry?.parentDirHandle) {
    try {
      const figDir = await dicEntry.parentDirHandle.getDirectoryHandle("fig", {create: true});
      for (const [ext, blob] of [["png", pngBlob], ["tif", tifBlob], ["json", jsonBlob]]) {
        const fh = await figDir.getFileHandle(`${base}.${ext}`, {create: true});
        const writable = await fh.createWritable();
        await writable.write(blob);
        await writable.close();
      }
      const parentParts = dicRelPath.split("/").slice(0, -1);
      const savedPrefix = [...parentParts, "fig", base].join("/");
      return `${savedPrefix}.png / .tif / .json を保存しました。`;
    } catch {}
  }
  triggerDownload(pngBlob, `${base}.png`);
  triggerDownload(tifBlob, `${base}.tif`);
  triggerDownload(jsonBlob, `${base}.json`);
  return `${base}.png / .tif / .json をダウンロードしました。`;
}

