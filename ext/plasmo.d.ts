/// <reference types="chrome"/>
/// <reference types="plasmo/client"/>

declare module "url:*" {
  const url: string
  export default url
}

declare module "*.mjs" {
  export * from "onnxruntime-web"
}

declare module "*.min.js" {
  export * from "onnxruntime-web"
}
