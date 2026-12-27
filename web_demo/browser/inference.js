import * as nifti from "nifti-reader-js";
import * as ort from "onnxruntime-web/wasm";

const size = 240;
const plane = size * size;
const modalities = ["flair", "t1", "t1ce", "t2"];
const regions = ["WT", "TC", "ET"];
const matchMRIFile = name => name.match(/^(.+)_(flair|t1ce|t1|t2|seg)\.nii(?:\.gz)?$/i);
const voxelReaders = {
  2: ["getUint8", 1], 4: ["getInt16", 2], 8: ["getInt32", 4],
  16: ["getFloat32", 4], 64: ["getFloat64", 8], 256: ["getInt8", 1],
  512: ["getUint16", 2], 768: ["getUint32", 4],
};

ort.env.wasm.wasmPaths = "/runtime/";
ort.env.wasm.numThreads = 1;
let session;
let queue = Promise.resolve();

async function readVolume(file, isLabel) {
  let buffer = await file.arrayBuffer();
  if (nifti.isCompressed(buffer)) buffer = nifti.decompress(buffer);
  const header = nifti.readHeader(buffer);
  if (!header || header.dims[0] !== 3 || header.dims[1] !== size
      || header.dims[2] !== size || header.dims[3] < 1 || header.dims[3] > 200) {
    throw new Error("Cần dữ liệu NIfTI 3D theo lưới BraTS 240 × 240, từ 1 đến 200 lát.");
  }
  const format = voxelReaders[header.datatypeCode];
  if (!format) throw new Error("Kiểu dữ liệu voxel NIfTI chưa được hỗ trợ.");
  const [getter, bytes] = format;
  const depth = header.dims[3];
  const count = plane * depth;
  const offset = Number(header.vox_offset);
  if (!Number.isSafeInteger(offset) || offset < 0 || offset + count * bytes > buffer.byteLength) {
    throw new Error("Tệp NIfTI thiếu dữ liệu voxel.");
  }
  const view = new DataView(buffer, offset, count * bytes);
  const values = isLabel ? new Uint8Array(count) : new Float32Array(count);
  const slope = Number.isFinite(header.scl_slope) && header.scl_slope !== 0 ? header.scl_slope : 1;
  const intercept = Number.isFinite(header.scl_slope) && header.scl_slope !== 0
    && Number.isFinite(header.scl_inter) ? header.scl_inter : 0;
  const affine = header.affine.flat();
  if (!affine.every(Number.isFinite)) throw new Error("Lưới không gian NIfTI không hợp lệ.");
  for (let i = 0; i < count; i += 1) {
    const value = view[getter](i * bytes, header.littleEndian) * slope + intercept;
    if (isLabel && value !== 0 && value !== 1 && value !== 2 && value !== 4) {
      throw new Error("Nhãn BraTS 2020 chỉ dùng mã 0, 1, 2 và 4.");
    }
    values[i] = value;
    if (!Number.isFinite(values[i])) throw new Error("Ảnh MRI chứa giá trị không hợp lệ.");
  }
  return { values, depth, affine };
}

function normalize(values) {
  const tissue = values.filter(value => value > 0);
  if (!tissue.length) return values.fill(0);
  tissue.sort();
  const percentile = q => {
    const position = (tissue.length - 1) * q;
    const lower = Math.floor(position);
    return Math.fround(tissue[lower] + (tissue[Math.ceil(position)] - tissue[lower]) * (position - lower));
  };
  const low = percentile(0.005);
  const high = percentile(0.995);
  let sum = 0;
  for (let i = 0; i < tissue.length; i += 1) {
    tissue[i] = Math.max(low, Math.min(high, tissue[i]));
    sum += tissue[i];
  }
  const mean = Math.fround(sum / tissue.length);
  let squared = 0;
  for (const value of tissue) squared += (value - mean) ** 2;
  const scale = Math.fround(Math.sqrt(squared / tissue.length) + 1e-8);
  for (let i = 0; i < values.length; i += 1) {
    values[i] = values[i] > 0 ? Math.fround(Math.max(low, Math.min(high, values[i])) - mean) / scale : 0;
  }
  return values;
}

function initialSlice(labels, depth) {
  if (!labels) return Math.floor(depth / 2);
  let bestET = 0;
  let bestTumor = 0;
  let maxET = 0;
  let maxTumor = 0;
  for (let z = 0; z < depth; z += 1) {
    let et = 0;
    let tumor = 0;
    for (let i = z * plane; i < (z + 1) * plane; i += 1) {
      et += Number(labels[i] === 4);
      tumor += Number(labels[i] !== 0);
    }
    if (et > maxET) { maxET = et; bestET = z; }
    if (tumor > maxTumor) { maxTumor = tumor; bestTumor = z; }
  }
  return maxET ? bestET : maxTumor ? bestTumor : Math.floor(depth / 2);
}

async function importCase(files, report = () => {}) {
  const roles = new Map();
  const names = new Set();
  for (const file of files) {
    const match = matchMRIFile(file.name);
    if (!match) throw new Error("Tên tệp cần có hậu tố _flair, _t1, _t1ce, _t2 hoặc _seg.");
    const role = match[2].toLowerCase();
    if (roles.has(role)) throw new Error("Mỗi chuỗi MRI chỉ được có một tệp.");
    names.add(match[1]);
    roles.set(role, file);
  }
  if (names.size !== 1 || !modalities.every(role => roles.has(role))) {
    throw new Error("Cần đủ FLAIR, T1, T1ce và T2 của cùng một ca.");
  }
  const volumes = {};
  let grid;
  for (const [role, file] of roles) {
    report(role === "seg" ? "Đang đọc nhãn tham chiếu…" : `Đang đọc và chuẩn hóa ${role.toUpperCase()}…`);
    const volume = await readVolume(file, role === "seg");
    grid ??= volume;
    if (volume.depth !== grid.depth || volume.affine.some((entry, i) =>
      Math.abs(entry - grid.affine[i]) > 1e-4 + 1e-5 * Math.abs(grid.affine[i]))) {
      throw new Error("Bốn chuỗi và nhãn cần cùng kích thước và cùng lưới không gian.");
    }
    volumes[role] = role === "seg" ? volume.values : normalize(volume.values);
  }
  return { name: [...names][0], depth: grid.depth, volumes,
    initial: initialSlice(volumes.seg, grid.depth), cache: new Map() };
}

function toSample(volumes, index) {
  const sample = new Float32Array(modalities.length * plane);
  for (const [c, name] of modalities.entries()) {
    const values = volumes[name];
    for (let x = 0; x < size; x += 1) {
      for (let y = 0; y < size; y += 1) {
        sample[c * plane + x * size + y] = values[index * plane + y * size + x];
      }
    }
  }
  return sample;
}

async function loadModel(report) {
  report("Đang tải mô hình Exp041 (98 MB lần đầu)…");
  const response = await fetch("/exp041.onnx");
  if (!response.ok) throw new Error(`Tải mô hình Exp041 thất bại (HTTP ${response.status}). Hãy thử lại.`);
  const total = Number(response.headers.get("Content-Length"));
  let loaded = 0;
  let last = -1;
  const body = response.body?.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      loaded += chunk.byteLength;
      const mb = Math.round(loaded / 1e6);
      if (mb !== last) {
        last = mb;
        report(`Đang tải mô hình Exp041: ${mb}${total ? `/${Math.round(total / 1e6)}` : ""} MB…`);
      }
      controller.enqueue(chunk);
    },
  }));
  const bytes = await (body ? new Response(body) : response).arrayBuffer();
  report("Đã tải mô hình. Đang khởi tạo ONNX…");
  return ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"] });
}

async function infer(sample, report = () => {}) {
  session ??= loadModel(report)
    .catch(error => { session = undefined; throw error; });
  const engine = await session;
  report("Đang phân đoạn lát MRI…");
  const input = new ort.Tensor("float32", sample, [1, 4, size, size]);
  const output = await engine.run({ mri: input });
  return output.probabilities.data;
}

function frameFromOutput({ depth, volumes }, index, sample, output) {
  const images = {};
  const masks = { prediction: new Uint8ClampedArray(4 * plane) };
  if (volumes.seg) masks.reference = new Uint8ClampedArray(4 * plane);
  const intersection = [0, 0, 0];
  const total = [0, 0, 0];
  for (const [channel, name] of modalities.entries()) {
    const image = document.createElement("canvas");
    image.width = image.height = size;
    const ctx = image.getContext("2d");
    const frame = ctx.createImageData(size, size);
    for (let i = 0; i < plane; i += 1) {
      // NumPy rot90 maps output row/column to input column/(239 - row).
      const x = i % size;
      const y = size - 1 - Math.floor(i / size);
      const pixel = x * size + y;
      const value = sample[channel * plane + pixel];
      const gray = value === 0 ? 155 : Math.trunc(Math.max(0, Math.min(1, (value + 2) / 4.5)) * 255);
      const offset = i * 4;
      frame.data.fill(gray, offset, offset + 3);
      frame.data[offset + 3] = 255;
      if (channel !== 0) continue;
      const label = volumes.seg?.[index * plane + y * size + x];
      for (let r = 0; r < regions.length; r += 1) {
        const pred = output[r * plane + pixel] > 0.5;
        masks.prediction[offset + r] = pred ? 255 : 0;
        if (!masks.reference) continue;
        const truth = r === 0 ? label > 0 : r === 1 ? label === 1 || label === 4 : label === 4;
        masks.reference[offset + r] = truth ? 255 : 0;
        total[r] += Number(pred) + Number(truth);
        intersection[r] += Number(pred && truth);
      }
    }
    ctx.putImageData(frame, 0, 0);
    images[name] = image;
  }
  const dice = Object.fromEntries(regions.map((name, r) => [
    name, total[r] ? Math.round(20000 * intersection[r] / total[r]) / 100 : null,
  ]));
  return { index, depth, images, masks, dice };
}

function frame(currentCase, index = currentCase.initial, signal, report) {
  const work = queue.then(async () => {
    signal?.throwIfAborted();
    const cached = currentCase.cache.get(index);
    if (cached) return cached;
    const sample = toSample(currentCase.volumes, index);
    const result = frameFromOutput(currentCase, index, sample, await infer(sample, report));
    if (currentCase.cache.size >= 36) currentCase.cache.delete(currentCase.cache.keys().next().value);
    currentCase.cache.set(index, result);
    return result;
  });
  queue = work.catch(() => {});
  return work;
}

globalThis.bratsBrowser = { importCase, frame, toSample, infer, matchMRIFile };
