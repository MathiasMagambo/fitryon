import { createHash } from "node:crypto"
import { readdir, readFile, stat } from "node:fs/promises"
import { dirname, posix, relative, resolve, sep } from "node:path"
import { fileURLToPath } from "node:url"
import { isDeepStrictEqual } from "node:util"

const modelManifest = JSON.parse(
  await readFile(resolve(dirname(fileURLToPath(import.meta.url)), "model-manifest.json"), "utf8")
)
const EXPECTED_MODEL_SHA256 = String(modelManifest.sha256)
const EXPECTED_MODEL_ASSET = `assets/models/${posix.basename(String(modelManifest.source).replaceAll("\\", "/"))}`
const EXPECTED_CSP =
  "script-src 'self' 'wasm-unsafe-eval'; object-src 'self';"
const EXPECTED_ORT_BOOTSTRAP = "assets/ort/ort.min.js"
const EXPECTED_ORT_MODULE = "assets/ort/ort-wasm-simd-threaded.jsep.mjs"
const EXPECTED_ORT_WASM = "assets/ort/ort-wasm-simd-threaded.jsep.wasm"
const EXPECTED_MANIFEST_KEYS = [
  "action",
  "author",
  "background",
  "content_scripts",
  "content_security_policy",
  "cross_origin_embedder_policy",
  "cross_origin_opener_policy",
  "description",
  "host_permissions",
  "icons",
  "manifest_version",
  "minimum_chrome_version",
  "name",
  "options_ui",
  "permissions",
  "version"
]
const EXPECTED_ICON_SIZES = ["16", "32", "48", "64", "128"]
const REQUIRED_ASSETS = [
  EXPECTED_MODEL_ASSET,
  EXPECTED_ORT_MODULE,
  EXPECTED_ORT_WASM,
  EXPECTED_ORT_BOOTSTRAP
]

const extensionRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const buildRoot = resolve(extensionRoot, "build/chrome-mv3-prod")
const extensionOrigin = new URL("chrome-extension://local-build/")

function fail(message, cause) {
  throw new Error(`Local build verification failed: ${message}`, {
    cause
  })
}

function format(value) {
  return JSON.stringify(value)
}

function assertRecord(value, label) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    fail(`${label} must be an object; found ${format(value)}`)
  }
}

function assertExact(actual, expected, label) {
  if (!isDeepStrictEqual(actual, expected)) {
    fail(`${label} must be ${format(expected)}; found ${format(actual)}`)
  }
}

function assertExactKeys(value, expectedKeys, label) {
  assertRecord(value, label)
  const actualKeys = Object.keys(value).sort()
  const sortedExpectedKeys = [...expectedKeys].sort()
  assertExact(actualKeys, sortedExpectedKeys, `${label} keys`)
}

async function requireDirectory(path, label) {
  let metadata
  try {
    metadata = await stat(path)
  } catch (error) {
    if (error?.code === "ENOENT") fail(`missing ${label}`, error)
    fail(`could not inspect ${label}: ${error.message}`, error)
  }
  if (!metadata.isDirectory()) fail(`${label} is not a directory`)
}

async function requireRegularFile(path, label, nonempty = false) {
  let metadata
  try {
    metadata = await stat(path)
  } catch (error) {
    if (error?.code === "ENOENT") fail(`missing ${label}`, error)
    fail(`could not inspect ${label}: ${error.message}`, error)
  }
  if (!metadata.isFile()) fail(`${label} is not a regular file`)
  if (nonempty && metadata.size === 0) fail(`${label} is empty`)
  return metadata
}

async function readRequiredFile(path, label) {
  await requireRegularFile(path, label, true)
  try {
    return await readFile(path)
  } catch (error) {
    fail(`could not read ${label}: ${error.message}`, error)
  }
}

async function readRequiredText(path, label) {
  return (await readRequiredFile(path, label)).toString("utf8")
}

function resolveResourceUrl(reference, basePath, label) {
  if (typeof reference !== "string" || reference.length === 0) {
    fail(`${label} must be a nonempty extension resource URL; found ${format(reference)}`)
  }

  let url
  try {
    url = new URL(reference, new URL(basePath, extensionOrigin))
  } catch (error) {
    fail(`${label} is not a valid resource URL: ${format(reference)}`, error)
  }

  if (
    url.protocol !== extensionOrigin.protocol ||
    url.hostname !== extensionOrigin.hostname ||
    url.username !== "" ||
    url.password !== "" ||
    url.port !== ""
  ) {
    fail(`${label} must be extension-local; found ${format(reference)}`)
  }
  if (url.search !== "" || url.hash !== "") {
    fail(`${label} must not contain a query or fragment; found ${format(reference)}`)
  }

  const encodedSegments = url.pathname.split("/").slice(1)
  if (encodedSegments.length === 0 || encodedSegments.some((segment) => segment === "")) {
    fail(`${label} does not identify a build resource: ${format(reference)}`)
  }

  const decodedSegments = encodedSegments.map((segment) => {
    let decoded
    try {
      decoded = decodeURIComponent(segment)
    } catch (error) {
      fail(`${label} contains invalid URL encoding: ${format(reference)}`, error)
    }
    if (decoded === "." || decoded === ".." || decoded.includes("/") || decoded.includes("\\")) {
      fail(`${label} contains an unsafe path segment: ${format(reference)}`)
    }
    return decoded
  })

  const relativePath = decodedSegments.join("/")
  const absolutePath = resolve(buildRoot, ...decodedSegments)
  const pathFromBuildRoot = relative(buildRoot, absolutePath)
  if (pathFromBuildRoot === ".." || pathFromBuildRoot.startsWith(`..${sep}`)) {
    fail(`${label} escapes the build directory: ${format(reference)}`)
  }

  return { absolutePath, relativePath }
}

async function verifyResourceUrl(reference, basePath, label, nonempty = true) {
  const resource = resolveResourceUrl(reference, basePath, label)
  await requireRegularFile(
    resource.absolutePath,
    `${label} (${resource.relativePath})`,
    nonempty
  )
  return resource
}

function extractResourceReferences(html) {
  const references = []
  const pattern =
    /(?:^|[\t\n\f\r ])(?:src|href)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/gim
  for (const match of html.matchAll(pattern)) {
    references.push(match[1] ?? match[2] ?? match[3])
  }
  return references
}

function extractScriptTags(html) {
  return [...html.matchAll(/<script\b([^>]*)>/gi)].map((match) => match[1])
}

function getAttribute(attributes, name) {
  const pattern = new RegExp(
    `(?:^|[\\t\\n\\f\\r ])${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s"'=<>\u0060]+))`,
    "i"
  )
  const match = attributes.match(pattern)
  return match ? (match[1] ?? match[2] ?? match[3]) : null
}

async function verifyHtmlResourceReferences(html, htmlPath, label) {
  const references = extractResourceReferences(html)
  for (const [index, reference] of references.entries()) {
    const resource = await verifyResourceUrl(
      reference,
      `/${htmlPath}`,
      `${label} resource URL ${index + 1}`
    )
    if (resource.relativePath.endsWith(".js")) {
      const scriptSource = await readRequiredText(
        resource.absolutePath,
        `${label} script (${resource.relativePath})`
      )
      if (scriptSource.includes('"react/jsx-runtime":"react/jsx-runtime"')) {
        fail(
          `${label} script (${resource.relativePath}) externalized react/jsx-runtime instead of bundling React`
        )
      }
    }
  }
}

async function collectBuildFiles(directory, prefix = "") {
  let entries
  try {
    entries = await readdir(directory, { withFileTypes: true })
  } catch (error) {
    fail(`could not list build directory ${prefix || "."}: ${error.message}`, error)
  }

  entries.sort((left, right) => left.name.localeCompare(right.name))
  const files = []
  for (const entry of entries) {
    const relativePath = prefix ? posix.join(prefix, entry.name) : entry.name
    if (entry.isDirectory()) {
      files.push(
        ...(await collectBuildFiles(resolve(directory, entry.name), relativePath))
      )
    } else {
      files.push(relativePath)
    }
  }
  return files
}

await requireDirectory(buildRoot, "build/chrome-mv3-prod directory")

const manifestPath = resolve(buildRoot, "manifest.json")
const manifestText = await readRequiredText(manifestPath, "manifest.json")
let manifest
try {
  manifest = JSON.parse(manifestText)
} catch (error) {
  fail(`manifest.json is not valid JSON: ${error.message}`, error)
}
assertRecord(manifest, "manifest")

if (Object.hasOwn(manifest, "options_page")) {
  fail("manifest.options_page must be absent")
}
if (Object.hasOwn(manifest, "web_accessible_resources")) {
  fail(
    "manifest.web_accessible_resources must be absent so model and ORT assets remain extension-private"
  )
}

assertExactKeys(manifest, EXPECTED_MANIFEST_KEYS, "manifest")
assertExact(manifest.manifest_version, 3, "manifest.manifest_version")
assertExact(manifest.version, "1.0.0", "manifest.version")
assertExact(manifest.author, "fitryon", "manifest.author")
assertExact(manifest.name, "fitryon", "manifest.name")
assertExact(
  manifest.description,
  "Detect, copy, and save clothing cutouts locally in your browser.",
  "manifest.description"
)
assertExact(
  manifest.minimum_chrome_version,
  "119",
  "manifest.minimum_chrome_version"
)
assertExact(
  manifest.permissions,
  ["contextMenus", "offscreen", "unlimitedStorage"],
  "manifest.permissions"
)
assertExact(manifest.host_permissions, ["<all_urls>"], "manifest.host_permissions")
assertExact(
  manifest.content_security_policy,
  { extension_pages: EXPECTED_CSP },
  "manifest.content_security_policy"
)
assertExact(
  manifest.cross_origin_embedder_policy,
  { value: "require-corp" },
  "manifest.cross_origin_embedder_policy"
)
assertExact(
  manifest.cross_origin_opener_policy,
  { value: "same-origin" },
  "manifest.cross_origin_opener_policy"
)


assertExactKeys(manifest.icons, EXPECTED_ICON_SIZES, "manifest.icons")
assertExactKeys(
  manifest.action,
  ["default_icon", "default_popup"],
  "manifest.action"
)
assertExact(
  manifest.action.default_icon,
  manifest.icons,
  "manifest.action.default_icon"
)
assertExact(manifest.action.default_popup, "popup.html", "manifest.action.default_popup")
assertExactKeys(
  manifest.options_ui,
  ["open_in_tab", "page"],
  "manifest.options_ui"
)
assertExact(manifest.options_ui.page, "options.html", "manifest.options_ui.page")
assertExact(manifest.options_ui.open_in_tab, true, "manifest.options_ui.open_in_tab")
assertExactKeys(manifest.background, ["service_worker"], "manifest.background")
assertExact(
  manifest.background.service_worker,
  "static/background/index.js",
  "manifest.background.service_worker"
)

if (!Array.isArray(manifest.content_scripts) || manifest.content_scripts.length !== 1) {
  fail(
    `manifest.content_scripts must contain exactly one entry; found ${format(manifest.content_scripts)}`
  )
}
const contentScript = manifest.content_scripts[0]
assertExactKeys(
  contentScript,
  ["matches", "js", "run_at", "css", "all_frames", "match_about_blank", "match_origin_as_fallback"],
  "manifest.content_scripts[0]"
)
assertExact(contentScript.matches, ["<all_urls>"], "manifest.content_scripts[0].matches")
assertExact(contentScript.run_at, "document_idle", "manifest.content_scripts[0].run_at")
assertExact(contentScript.css, [], "manifest.content_scripts[0].css")
assertExact(contentScript.all_frames, true, "manifest.content_scripts[0].all_frames")
assertExact(contentScript.match_about_blank, true, "manifest.content_scripts[0].match_about_blank")
assertExact(contentScript.match_origin_as_fallback, true, "manifest.content_scripts[0].match_origin_as_fallback")
if (!Array.isArray(contentScript.js) || contentScript.js.length !== 1) {
  fail(
    `manifest.content_scripts[0].js must contain exactly one bundle; found ${format(contentScript.js)}`
  )
}

const manifestResourceReferences = [
  ...EXPECTED_ICON_SIZES.map((size) => [manifest.icons[size], `manifest.icons.${size}`]),
  [manifest.action.default_popup, "manifest.action.default_popup"],
  [manifest.options_ui.page, "manifest.options_ui.page"],
  [manifest.background.service_worker, "manifest.background.service_worker"],
  [contentScript.js[0], "manifest.content_scripts[0].js[0]"]
]
for (const [reference, label] of manifestResourceReferences) {
  await verifyResourceUrl(reference, "/", label)
}

const popupResource = resolveResourceUrl(
  manifest.action.default_popup,
  "/",
  "manifest.action.default_popup"
)
const popupHtml = await readRequiredText(
  popupResource.absolutePath,
  `popup document (${popupResource.relativePath})`
)
await verifyHtmlResourceReferences(
  popupHtml,
  popupResource.relativePath,
  "popup document"
)

const optionsResource = resolveResourceUrl(
  manifest.options_ui.page,
  "/",
  "manifest.options_ui.page"
)
const optionsHtml = await readRequiredText(
  optionsResource.absolutePath,
  `options document (${optionsResource.relativePath})`
)
await verifyHtmlResourceReferences(
  optionsHtml,
  optionsResource.relativePath,
  "options document"
)

for (const assetPath of REQUIRED_ASSETS) {
  await verifyResourceUrl(`/${assetPath}`, "/", `required resource ${assetPath}`)
}
const ortBootstrap = await readRequiredText(
  resolve(buildRoot, EXPECTED_ORT_BOOTSTRAP),
  EXPECTED_ORT_BOOTSTRAP
)
if (!ortBootstrap.includes(`"${posix.basename(EXPECTED_ORT_MODULE)}"`)) {
  fail(
    `${EXPECTED_ORT_BOOTSTRAP} must reference ${posix.basename(EXPECTED_ORT_MODULE)}`
  )
}
const ortModule = await readRequiredText(
  resolve(buildRoot, EXPECTED_ORT_MODULE),
  EXPECTED_ORT_MODULE
)
if (!ortModule.includes(`"${posix.basename(EXPECTED_ORT_WASM)}"`)) {
  fail(`${EXPECTED_ORT_MODULE} must reference ${posix.basename(EXPECTED_ORT_WASM)}`)
}


const modelPath = resolve(buildRoot, REQUIRED_ASSETS[0])
const modelBytes = await readRequiredFile(modelPath, REQUIRED_ASSETS[0])
const modelHash = createHash("sha256").update(modelBytes).digest("hex")
if (modelHash !== EXPECTED_MODEL_SHA256) {
  fail(
    `${REQUIRED_ASSETS[0]} SHA-256 must be ${EXPECTED_MODEL_SHA256}; found ${modelHash}`
  )
}
const bundledModels = (await readdir(resolve(buildRoot, "assets/models"))).filter((name) =>
  name.endsWith(".onnx")
)
assertExact(
  bundledModels,
  [posix.basename(EXPECTED_MODEL_ASSET)],
  "assets/models/*.onnx"
)

const buildFiles = await collectBuildFiles(buildRoot)
const offscreenHtmlFiles = buildFiles.filter((path) =>
  /^offscreen(?:\.[^.]+)?\.html$/.test(posix.basename(path))
)
if (offscreenHtmlFiles.length !== 1) {
  fail(
    `expected exactly one URL-imported offscreen HTML file; found ${offscreenHtmlFiles.length}: ${format(offscreenHtmlFiles)}`
  )
}
const offscreenHtmlPath = offscreenHtmlFiles[0]
if (
  offscreenHtmlPath !== posix.basename(offscreenHtmlPath) ||
  !/^offscreen\.[^.]+\.html$/.test(offscreenHtmlPath)
) {
  fail(
    `URL-imported offscreen HTML must be a hashed root resource; found ${offscreenHtmlPath}`
  )
}

const offscreenBundleFiles = buildFiles.filter((path) =>
  /^offscreen(?:\.[^.]+)?\.js$/.test(posix.basename(path))
)
if (offscreenBundleFiles.length !== 1) {
  fail(
    `expected exactly one offscreen JavaScript bundle; found ${offscreenBundleFiles.length}: ${format(offscreenBundleFiles)}`
  )
}
const offscreenBundlePath = offscreenBundleFiles[0]
if (
  offscreenBundlePath !== posix.basename(offscreenBundlePath) ||
  !/^offscreen\.[^.]+\.js$/.test(offscreenBundlePath)
) {
  fail(`offscreen bundle must be a hashed root resource; found ${offscreenBundlePath}`)
}
await requireRegularFile(
  resolve(buildRoot, offscreenBundlePath),
  `offscreen bundle (${offscreenBundlePath})`,
  true
)

const offscreenHtml = await readRequiredText(
  resolve(buildRoot, offscreenHtmlPath),
  `offscreen document (${offscreenHtmlPath})`
)
const offscreenScripts = extractScriptTags(offscreenHtml)
if (offscreenScripts.length !== 2) {
  fail(
    `offscreen document must contain exactly the raw ORT bootstrap and one bundle script; found ${offscreenScripts.length} script tags`
  )
}
const offscreenScriptSources = offscreenScripts.map((attributes, index) => {
  const source = getAttribute(attributes, "src")
  if (source === null || source.length === 0) {
    fail(`offscreen script ${index + 1} must have a nonempty src URL`)
  }
  return source
})
const bootstrapType = getAttribute(offscreenScripts[0], "type")
if (bootstrapType !== null) {
  fail(
    `raw ORT bootstrap must be loaded as a classic script without a type attribute; found ${format(bootstrapType)}`
  )
}

const bootstrapResource = resolveResourceUrl(
  offscreenScriptSources[0],
  `/${offscreenHtmlPath}`,
  "offscreen raw ORT bootstrap URL"
)
if (bootstrapResource.relativePath !== EXPECTED_ORT_BOOTSTRAP) {
  fail(
    `offscreen raw ORT bootstrap URL must reference ${EXPECTED_ORT_BOOTSTRAP}; found ${bootstrapResource.relativePath}`
  )
}
const bundleResource = resolveResourceUrl(
  offscreenScriptSources[1],
  `/${offscreenHtmlPath}`,
  "offscreen bundle URL"
)
if (bundleResource.relativePath !== offscreenBundlePath) {
  fail(
    `offscreen bundle URL must reference ${offscreenBundlePath}; found ${bundleResource.relativePath}`
  )
}

await verifyHtmlResourceReferences(
  offscreenHtml,
  offscreenHtmlPath,
  "offscreen document"
)

console.log("Verified complete local Chrome MV3 build.")
