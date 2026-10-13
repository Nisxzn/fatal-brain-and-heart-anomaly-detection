export type ResultStatus = "completed" | "processing" | "uncertain" | "failed" | "invalid_segmentation"

export interface TechnicalDetails {
  model: string
  inputSize: string
  pipeline: string
  threshold: number
  processingMode: string
}

export interface FramePrediction {
  frameIndex: number
  rawFrameIndex?: number
  timestamp?: number
  timestampDisplay?: string
  predictionClass: string
  probability: number
  confidence?: number
  chdProbability?: number
  healthyProbability?: number
  imageUrl?: string
  gradcamOverlay?: string
  gradcamAvailable?: boolean
}

export interface VideoMetadata {
  totalFrames: number
  fps: number
  durationSeconds: number
  sampledFrameCount: number
  samplingMode: "research" | "enhanced"
  strategyDescription?: string
}

export interface VideoResult {
  videoUrl: string
  videoPrediction: string
  videoProbability: number
  videoChdProbability?: number
  videoHealthyProbability?: number
  frames: FramePrediction[]
  metadata?: VideoMetadata
  xaiDisclaimer?: string
}

export interface AnalysisResult {
  id: string
  inputType: "Cardiac Image" | "Cardiac Video" | "Brain Image"
  date: string
  pipeline: string
  status: ResultStatus
  prediction: string
  probability: number
  technicalDetails: TechnicalDetails
  
  // Specific to Cardiac
  segmentationStatus?: "VALID" | "UNCERTAIN" | "INVALID"
  segmentationClasses?: string[]
  segmentationReason?: string
  
  // Specific to Brain
  anatomicalPlane?: string
  anatomicalPlaneConfidence?: number
  brainSubplane?: string
  brainSubplaneConfidence?: number
  abnormality?: string
  abnormalityConfidence?: number
  
  // Probabilities breakdown
  normalProbability?: number
  chdProbability?: number
  abnormalProbability?: number
  
  // Specific to Video
  videoData?: VideoResult
  
  // Images from real backend
  base64Image?: string
  base64Mask?: string
  base64Overlay?: string
  base64GradCam?: string
  
  // Explainability metrics
  cardiacOverlapPct?: number
  backgroundOverlapPct?: number
  base64GradCamWithRoi?: string
}

export const MOCK_CARDIAC_IMAGE_RESULT: AnalysisResult = {
  id: "FR-2489-CA",
  inputType: "Cardiac Image",
  date: new Date().toISOString(),
  pipeline: "Fetal Cardiac Ultrasound Analysis",
  status: "completed",
  prediction: "CHD",
  probability: 74.2,
  normalProbability: 25.8,
  chdProbability: 74.2,
  segmentationStatus: "VALID",
  segmentationClasses: ["Background", "LV", "MYO"],
  segmentationReason: "Cardiac ROI successfully localized across visual boundaries.",
  cardiacOverlapPct: 84.6,
  backgroundOverlapPct: 15.4,
  base64Image: "/samples/sample_heart_chd.png",
  base64Overlay: "/samples/sample_heart_image.png",
  base64GradCam: "/samples/sample_heart_chd.png",
  technicalDetails: {
    model: "Deep Neural Ensemble",
    inputSize: "224 × 224",
    pipeline: "Cardiac Localization & Classification",
    threshold: 0.50,
    processingMode: "Image Classification"
  }
}

export const MOCK_BRAIN_RESULT: AnalysisResult = {
  id: "FR-3102-BA",
  inputType: "Brain Image",
  date: new Date().toISOString(),
  pipeline: "Fetal Brain Morphological Analysis",
  status: "completed",
  prediction: "Abnormal",
  probability: 99.2,
  normalProbability: 0.8,
  abnormalProbability: 99.2,
  anatomicalPlane: "Fetal Brain",
  anatomicalPlaneConfidence: 91.4,
  brainSubplane: "Trans-thalamic",
  brainSubplaneConfidence: 87.2,
  abnormality: "Abnormal",
  abnormalityConfidence: 99.2,
  base64Image: "/samples/sample_brain_image.png",
  base64GradCam: "/samples/sample_brain_image.png",
  technicalDetails: {
    model: "Multitask Brain Neural Network",
    inputSize: "224 × 224",
    pipeline: "Plane Verification & Abnormality Analysis",
    threshold: 0.50,
    processingMode: "Hierarchical Classification"
  }
}

export const MOCK_CARDIAC_VIDEO_RESULT: AnalysisResult = {
  id: "FR-4911-CV",
  inputType: "Cardiac Video",
  date: new Date().toISOString(),
  pipeline: "Temporal Cardiac Ultrasound Analysis",
  status: "completed",
  prediction: "CHD",
  probability: 82.5,
  normalProbability: 17.5,
  chdProbability: 82.5,
  base64Image: "/samples/sample_heart_image.png",
  base64GradCam: "/samples/sample_heart_chd.png",
  technicalDetails: {
    model: "Temporal Sequence Network",
    inputSize: "10 frames (224 × 224)",
    pipeline: "Uniform Temporal Frame Sampling & Aggregation",
    threshold: 0.50,
    processingMode: "Video Classification"
  },
  videoData: {
    videoUrl: "",
    videoPrediction: "CHD",
    videoProbability: 82.5,
    frames: [
      { frameIndex: 1, predictionClass: "CHD", probability: 61.0, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 2, predictionClass: "CHD", probability: 68.5, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 3, predictionClass: "CHD", probability: 75.2, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 4, predictionClass: "CHD", probability: 81.4, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 5, predictionClass: "CHD", probability: 88.9, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 6, predictionClass: "CHD", probability: 92.1, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 7, predictionClass: "CHD", probability: 94.0, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 8, predictionClass: "CHD", probability: 89.5, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 9, predictionClass: "CHD", probability: 85.0, imageUrl: "/samples/sample_heart_image.png" },
      { frameIndex: 10, predictionClass: "CHD", probability: 79.2, imageUrl: "/samples/sample_heart_image.png" },
    ]
  }
}

export const MOCK_UNCERTAIN_RESULT: AnalysisResult = {
  id: "FR-1002-UN",
  inputType: "Cardiac Image",
  date: new Date().toISOString(),
  pipeline: "Fetal Cardiac Analysis v2.1",
  status: "uncertain",
  prediction: "Uncertain",
  probability: 45.1,
  segmentationStatus: "UNCERTAIN",
  technicalDetails: {
    model: "EfficientNet-B0",
    inputSize: "224 × 224",
    pipeline: "U-Net + EfficientNet",
    threshold: 0.50,
    processingMode: "Image Classification"
  }
}

export const MOCK_RESULTS_DB = [
  MOCK_CARDIAC_IMAGE_RESULT,
  MOCK_BRAIN_RESULT,
  MOCK_CARDIAC_VIDEO_RESULT,
  MOCK_UNCERTAIN_RESULT
]
