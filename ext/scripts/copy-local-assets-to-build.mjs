import { cp, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises"
import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const buildRoot = resolve(extensionRoot, "build/chrome-mv3-prod")
const source = resolve(extensionRoot, "public/assets")
const destination = resolve(buildRoot, "assets")

await rm(resolve(destination, "models"), { recursive: true, force: true })
await mkdir(destination, { recursive: true })
await cp(source, destination, { recursive: true, force: true })

const offscreenFiles = (await readdir(buildRoot)).filter((filename) =>
  /^offscreen\.[^.]+\.html$/.test(filename)
)
if (offscreenFiles.length !== 1) {
  throw new Error(`Expected one built offscreen HTML file, found ${offscreenFiles.length}`)
}

const offscreenPath = resolve(buildRoot, offscreenFiles[0])
const offscreenHtml = await readFile(offscreenPath, "utf8")
const moduleScript = "<body><script"
if (!offscreenHtml.includes(moduleScript)) {
  throw new Error("Built offscreen HTML does not contain its module bundle")
}
const classicOrtScript =
  '<body><script src="/assets/ort/ort.min.js"></script><script'
await writeFile(
  offscreenPath,
  offscreenHtml.replace(moduleScript, classicOrtScript)
)
