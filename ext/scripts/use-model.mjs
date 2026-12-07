import { createHash } from "node:crypto"
import { readFile, writeFile } from "node:fs/promises"
import { dirname, relative, resolve } from "node:path"
import { fileURLToPath } from "node:url"

const scriptDirectory = dirname(fileURLToPath(import.meta.url))
const extensionRoot = resolve(scriptDirectory, "..")
const repositoryRoot = resolve(extensionRoot, "..")
const manifestPath = resolve(scriptDirectory, "model-manifest.json")

const inputArg = process.argv[2]
if (!inputArg) {
  console.error("Usage: npm run model:use -- ../models/YOLO26s-seg.onnx")
  process.exit(1)
}

const resolvedModel = resolve(process.cwd(), inputArg)
const relSource = relative(repositoryRoot, resolvedModel).replaceAll("\\", "/")
if (relSource.startsWith("..")) {
  throw new Error(`Model must live inside the repository root: ${resolvedModel}`)
}

const modelBytes = await readFile(resolvedModel)
const sha256 = createHash("sha256").update(modelBytes).digest("hex")
const manifest = { source: relSource, sha256 }

await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8")
console.log(`Updated model-manifest.json -> ${relSource} (${(modelBytes.byteLength / 1e6).toFixed(2)} MB)`)
console.log(`SHA-256: ${sha256}`)
