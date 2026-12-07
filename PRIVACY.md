# Privacy

**fitryon runs 100% locally in your browser.**

- **No servers or telemetry:** Images, video frames, and cutouts never leave your device. There are no analytics, crash reporters, or external API calls.
- **Why `<all_urls>` is requested:** Allows the extension to fetch image bytes directly from sites you browse without CORS errors so segmentation can run locally. Fetches always use `credentials: "omit"` and `referrerPolicy: "no-referrer"`, so your cookies and session headers are never sent.
- **Why `unlimitedStorage` is requested:** Saves your cutout history locally in Chrome's IndexedDB. You can delete individual items or clear all history anytime from the extension popup or options page.
- **Why `offscreen` and `contextMenus` are requested:** Runs ONNX Runtime WebGPU/WASM inference in an isolated offscreen document and provides the right-click *Create clothing cutout* menu action.
