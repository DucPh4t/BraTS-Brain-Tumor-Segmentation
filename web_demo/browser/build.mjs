import { build } from "esbuild";
import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const staticFiles = resolve(here, "../static");
const output = resolve(process.argv[2] ?? resolve(here, "dist"));
const model = resolve(process.argv[3] ?? resolve(here, "../../outputs/exp041/exp041.onnx"));
const runtime = resolve(here, "node_modules/onnxruntime-web/dist");

await mkdir(resolve(output, "runtime"), { recursive: true });
const html = await readFile(resolve(staticFiles, "index.html"), "utf8");
await writeFile(resolve(output, "index.html"), html
  .replace('<script src="/viewer.js" defer></script>',
    '<script src="/inference.js" defer></script>\n  <script src="/viewer.js" defer></script>')
  .replace("Import một ca BraTS để xem lát MRI và mặt nạ phân đoạn.",
    "Nhập một ca BraTS 2020. ONNX FP32 chạy trong trình duyệt, dữ liệu MRI ở trên máy bạn.")
  .replace("Chọn một ca trong demo_cases. Mặt nạ chuẩn là tùy chọn.",
    "Chọn bốn chuỗi MRI hoặc thư mục của ca. Mặt nạ chuẩn là tùy chọn."));
await Promise.all([
  ...["styles.css", "viewer.js"].map(name => cp(resolve(staticFiles, name), resolve(output, name))),
  ...["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"].map(name =>
    cp(resolve(runtime, name), resolve(output, "runtime", name))),
  cp(model, resolve(output, "exp041.onnx")),
  build({ entryPoints: [resolve(here, "inference.js")],
    bundle: true, minify: true, format: "iife", outfile: resolve(output, "inference.js") }),
]);
