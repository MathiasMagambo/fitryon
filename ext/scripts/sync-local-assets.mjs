import { createHash } from "node:crypto"
import { mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises"
import { basename, dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"

const EXPECTED_ORT_VERSION = "1.27.0"

const scriptDirectory = dirname(fileURLToPath(import.meta.url))
const extensionRoot = resolve(scriptDirectory, "..")
const repositoryRoot = resolve(extensionRoot, "..")
const modelManifest = JSON.parse(
  await readFile(resolve(scriptDirectory, "model-manifest.json"), "utf8")
)
const EXPECTED_MODEL_SHA256 = String(modelManifest.sha256)

const ortPackagePath = resolve(
  extensionRoot,
  "node_modules/onnxruntime-web/package.json"
)
const ortPackage = JSON.parse(await readFile(ortPackagePath, "utf8"))
if (ortPackage.version !== EXPECTED_ORT_VERSION) {
  throw new Error(
    `Expected onnxruntime-web ${EXPECTED_ORT_VERSION}, found ${String(ortPackage.version)}`
  )
}

const modelSource = resolve(repositoryRoot, String(modelManifest.source))
const modelFilename = basename(modelSource)
const modelBytes = await readFile(modelSource)
const modelHash = createHash("sha256").update(modelBytes).digest("hex")
if (modelHash !== EXPECTED_MODEL_SHA256) {
  throw new Error(
    `Unexpected ${modelFilename} SHA-256: ${modelHash}; expected ${EXPECTED_MODEL_SHA256}`
  )
}

async function copyWhenDifferent(source, destination, knownBytes) {
  const sourceBytes = knownBytes ?? (await readFile(source))
  let destinationBytes = null
  try {
    destinationBytes = await readFile(destination)
  } catch (error) {
    if (error?.code !== "ENOENT") throw error
  }

  if (destinationBytes?.equals(sourceBytes)) return false
  await mkdir(dirname(destination), { recursive: true })
  await writeFile(destination, sourceBytes)
  return true
}

const modelsPublicDir = resolve(extensionRoot, "public/assets/models")
await mkdir(modelsPublicDir, { recursive: true })
for (const entry of await readdir(modelsPublicDir)) {
  if (entry !== modelFilename && entry.endsWith(".onnx")) {
    await rm(resolve(modelsPublicDir, entry), { force: true })
  }
}

const assets = [
  {
    source: modelSource,
    destination: resolve(modelsPublicDir, modelFilename),
    bytes: modelBytes
  },
  ...[
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
    "ort.min.js"
  ].map((filename) => ({
    source: resolve(extensionRoot, "node_modules/onnxruntime-web/dist", filename),
    destination: resolve(extensionRoot, "public/assets/ort", filename)
  }))
]

for (const asset of assets) {
  await copyWhenDifferent(asset.source, asset.destination, asset.bytes)
}
