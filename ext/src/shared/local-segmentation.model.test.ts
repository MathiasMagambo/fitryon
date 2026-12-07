import { readFile } from "node:fs/promises";

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web/wasm";

import { prepareModelInput } from "./local-segmentation-core";
import modelManifest from "../../scripts/model-manifest.json";

const MODEL_FILENAME = modelManifest.source.split(/[\\/]/).pop() ?? "YOLO26s-seg.onnx";
const MODEL_URL = new URL(
  `../../public/assets/models/${MODEL_FILENAME}`,
  import.meta.url
);
const ORT_DIST_URL = new URL(
  "../../node_modules/onnxruntime-web/dist/",
  import.meta.url
).href;

describe(`packaged ${MODEL_FILENAME} ONNX contract`, () => {
  let session: ort.InferenceSession;

  beforeAll(async () => {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = ORT_DIST_URL;

    const modelBytes = await readFile(MODEL_URL);
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"]
    });
  }, 120_000);

  afterAll(async () => {
    await session?.release();
  });

  it("preserves exact model tensors from the retained decoded RGB representation", async () => {
    expect(ort.env.wasm.numThreads).toBe(1);
    expect(ort.env.wasm.proxy).toBe(false);
    expect(ort.env.wasm.wasmPaths).toBe(ORT_DIST_URL);
    expect(session.inputNames).toEqual(["images"]);
    expect(session.outputNames).toEqual(["output0", "output1"]);

    const decoded = {
      width: 768,
      height: 768,
      rgb: new Uint8Array(768 * 768 * 3)
    };
    const prepared = prepareModelInput(decoded);
    expect(prepared.dimensions).toEqual([1, 3, 768, 768]);
    expect(prepared.letterbox).toEqual({
      gain: 1,
      left: 0,
      top: 0,
      right: 0,
      bottom: 0,
      resizedWidth: 768,
      resizedHeight: 768,
      inputWidth: 768,
      inputHeight: 768
    });

    const input = new ort.Tensor(
      "float32",
      prepared.data,
      prepared.dimensions
    );

    try {
      const outputs = await session.run({ images: input });
      try {
        expect(Object.keys(outputs)).toEqual(["output0", "output1"]);
        expect(outputs.output0.type).toBe("float32");
        expect([[1, 42, 12096], [1, 49, 12096]]).toContainEqual(Array.from(outputs.output0.dims));
        expect(outputs.output0.data).toHaveLength(
          outputs.output0.dims[1] * outputs.output0.dims[2]
        );
        expect(outputs.output1.type).toBe("float32");
        expect(outputs.output1.dims).toEqual([1, 32, 192, 192]);
        expect(outputs.output1.data).toHaveLength(1 * 32 * 192 * 192);
      } finally {
        outputs.output0.dispose();
        outputs.output1.dispose();
      }
    } finally {
      input.dispose();
    }
  }, 120_000);
});
