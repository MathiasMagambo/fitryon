export type BoundingBox = [number, number, number, number];

export type LocalDetectionSource = "yolo" | "full_image_fallback";

export type LocalModelStatus = "idle" | "loading" | "ready" | "error";

export type LocalClothingSegment = {
  id: string;
  className: string;
  confidence: number | null;
  bbox: BoundingBox;
  detectionSource: LocalDetectionSource;
  maskDataUrl: string | null;
};

export type LocalSegmentation = {
  segmentationId: string;
  imageWidth: number;
  imageHeight: number;
  segments: LocalClothingSegment[];
};

export type LocalCutout = {
  dataUrl: string;
  width: number;
  height: number;
  filename: string;
};

export type LocalSegmentCutout = {
  segmentId: string;
  className: string;
  cutout: LocalCutout;
};

export type SavedCutoutItem = {
  id: string;
  className: string;
  width: number;
  height: number;
  filename: string;
  byteSize: number;
  blob: Blob;
};

export type SavedCutoutRecord = {
  id: string;
  createdAt: string;
  createdAtMs: number;
  originalImageUrl: string;
  sourcePageUrl: string | null;
  byteSize: number;
  items: SavedCutoutItem[];
};

export type LocalErrorCode =
  | "LOCAL_INVALID_REQUEST"
  | "LOCAL_SEGMENT_SOURCE_FETCH_FAILED"
  | "LOCAL_SEGMENT_SOURCE_TOO_LARGE"
  | "LOCAL_SEGMENT_IMAGE_TOO_LARGE"
  | "LOCAL_SEGMENT_DECODE_FAILED"
  | "LOCAL_SEGMENT_MODEL_INIT_FAILED"
  | "LOCAL_SEGMENT_INFERENCE_FAILED"
  | "UNSUPPORTED_MODEL_OUTPUT"
  | "LOCAL_SEGMENT_POSTPROCESS_FAILED"
  | "LOCAL_SEGMENT_RESULT_TOO_LARGE"
  | "LOCAL_SEGMENT_EXPIRED"
  | "LOCAL_CUTOUT_TOO_LARGE";

export type RuntimeResult<T> =
  | ({ ok: true } & T)
  | { ok: false; error: { code: LocalErrorCode; message: string } };

export type GetSegmentsMessage = {
  type: "GET_SEGMENTS";
  clothingImageUrl?: string;
  imageDataUrl?: string;
};

export type CreateLocalCutoutMessage = {
  type: "CREATE_LOCAL_CUTOUT";
  segmentationId: string;
  segmentId: string;
  originalImageUrl?: string;
  sourcePageUrl?: string;
  className?: string;
  confidence?: number | null;
};

export type CreateLocalCutoutsMessage = {
  type: "CREATE_LOCAL_CUTOUTS";
  segmentationId: string;
  segmentIds: string[];
  originalImageUrl?: string;
  sourcePageUrl?: string;
};

export type GetOriginalImageMessage = {
  type: "GET_ORIGINAL_IMAGE";
  segmentationId: string;
};

export type GetLocalModelStatusMessage = {
  type: "GET_LOCAL_MODEL_STATUS";
};

export type PrewarmMessage = {
  type: "PREWARM";
};

export type BackgroundRequest =
  | GetSegmentsMessage
  | CreateLocalCutoutMessage
  | CreateLocalCutoutsMessage
  | GetOriginalImageMessage
  | GetLocalModelStatusMessage
  | PrewarmMessage;

export type LocalSegmentImageMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_SEGMENT_IMAGE";
  imageUrl?: string;
  imageDataUrl?: string;
};

export type LocalCreateCutoutMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_CREATE_CUTOUT";
  segmentationId: string;
  segmentId: string;
};

export type LocalCreateCutoutsMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_CREATE_CUTOUTS";
  segmentationId: string;
  segmentIds: string[];
};

export type LocalGetOriginalImageMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_GET_ORIGINAL_IMAGE";
  segmentationId: string;
};

export type LocalGetModelStatusMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_GET_MODEL_STATUS";
};

export type LocalPrewarmMessage = {
  target: "fitryon-offscreen";
  type: "LOCAL_PREWARM";
};

export type OffscreenRequest =
  | LocalSegmentImageMessage
  | LocalCreateCutoutMessage
  | LocalCreateCutoutsMessage
  | LocalGetOriginalImageMessage
  | LocalGetModelStatusMessage
  | LocalPrewarmMessage;

export type LocalOffscreenIdleMessage = {
  target: "fitryon-background";
  type: "LOCAL_OFFSCREEN_IDLE";
};

export type FitryonOpenPickerMessage = {
  type: "FITRYON_OPEN_PICKER";
  originalUrl: string;
};

export type GetSegmentsResult = RuntimeResult<{
  segmentation: LocalSegmentation;
}>;

export type CreateLocalCutoutResult = RuntimeResult<{
  cutout: LocalCutout;
}>;

export type CreateLocalCutoutsResult = RuntimeResult<{
  cutouts: LocalSegmentCutout[];
  combinedCutout?: LocalCutout;
}>;

export type GetOriginalImageResult = RuntimeResult<{
  original: LocalCutout;
}>;

export type GetLocalModelStatusResult = RuntimeResult<{
  status: LocalModelStatus;
}>;

export type LocalPrewarmResult = RuntimeResult<Record<never, never>>;

export type LocalIdleResult = RuntimeResult<Record<never, never>>;
