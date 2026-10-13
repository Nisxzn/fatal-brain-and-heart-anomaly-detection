export type AnalysisType = "heart" | "brain" | "unknown"
export type AnalysisStatus = "idle" | "uploading" | "uploaded" | "processing" | "completed" | "error" | "uncertain"

export interface UploadedFile {
  name: string
  size: number
  type: string
  url: string // Object URL for preview
  isVideo: boolean
}

export interface PipelineStage {
  id: string
  label: string
  status: "pending" | "processing" | "completed" | "uncertain" | "failed"
}

export interface HeartAnalysisResult {
  type: "heart"
  segmentation: {
    valid: boolean
    classes: string[]
    message?: string
  }
  prediction: {
    class: "CHD" | "Normal"
    probability: number
    model: string
    threshold: number
  }
}

export interface BrainAnalysisResult {
  type: "brain"
  planeRecognition: {
    plane: string
    confidence: number
  }
  subplane: {
    plane: string
    confidence: number
  }
  abnormality: {
    class: "Abnormal" | "Normal"
    confidence: number
  }
}

export const MOCK_HEART_PIPELINE: PipelineStage[] = [
  { id: "upload", label: "Upload", status: "completed" },
  { id: "route", label: "Anatomical Routing", status: "completed" },
  { id: "loc", label: "Cardiac Localization", status: "completed" },
  { id: "class", label: "EfficientNet-B0", status: "completed" },
  { id: "pred", label: "Prediction", status: "completed" },
  { id: "expl", label: "Explainability", status: "completed" }
]

export const MOCK_BRAIN_PIPELINE: PipelineStage[] = [
  { id: "upload", label: "Upload", status: "completed" },
  { id: "plane", label: "Plane Recognition", status: "completed" },
  { id: "subplane", label: "Brain Subplane", status: "completed" },
  { id: "class", label: "Abnormality Classification", status: "completed" },
  { id: "pred", label: "Prediction", status: "completed" }
]

export const MOCK_HEART_RESULT: HeartAnalysisResult = {
  type: "heart",
  segmentation: {
    valid: true,
    classes: ["Background", "LV", "MYO"],
  },
  prediction: {
    class: "CHD",
    probability: 89.4,
    model: "EfficientNet-B0",
    threshold: 0.50
  }
}

export const MOCK_BRAIN_RESULT: BrainAnalysisResult = {
  type: "brain",
  planeRecognition: {
    plane: "Fetal Brain",
    confidence: 99.1
  },
  subplane: {
    plane: "Trans-thalamic",
    confidence: 94.2
  },
  abnormality: {
    class: "Abnormal",
    confidence: 87.6
  }
}
