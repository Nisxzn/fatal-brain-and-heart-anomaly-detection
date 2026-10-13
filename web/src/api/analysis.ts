import { fetchApi, USE_MOCK_API, API_BASE_URL } from "./client"

export async function uploadForAnalysis(
  file: File,
  forceAnatomy?: "heart" | "brain" | "both",
  samplingMode?: "research" | "enhanced"
) {
  if (USE_MOCK_API) {
    // In mock mode, we just return a simulated response structure after a delay
    return new Promise((resolve) => {
      setTimeout(() => {
        resolve({
          analysisId: "mock-" + Date.now(),
          inputType: file.type.startsWith("video") ? "video" : "image",
          pathway: forceAnatomy || (file.type.startsWith("video") ? "heart" : "unknown"),
          status: "completed",
        })
      }, 2000)
    })
  }

  const formData = new FormData()
  formData.append("file", file)
  if (forceAnatomy) {
    formData.append("force_anatomy", forceAnatomy)
  }
  if (samplingMode) {
    formData.append("sampling_mode", samplingMode)
  }

  try {
    const response = await fetch(`${API_BASE_URL}/analyze`, {
      method: "POST",
      body: formData,
    })
    
    if (!response.ok) {
      let errorMessage = "Analysis failed"
      try {
        const errorData = await response.json()
        errorMessage = errorData.detail || errorMessage
      } catch (e) {}
      throw new Error(errorMessage)
    }
    
    return await response.json()
  } catch (error) {
    console.error("Upload error:", error)
    throw error
  }
}

import type { AnalysisResult, FramePrediction } from "@/lib/mock/results"

export async function getAnalysisResult(analysisId: string): Promise<AnalysisResult | null> {
  if (USE_MOCK_API) {
    return null // Return mock data in component
  }
  const apiData = await fetchApi(`/analysis/${analysisId}`)
  return mapApiResultToFrontend(apiData)
}

function mapApiResultToFrontend(apiData: any): AnalysisResult {
  const isVideo = apiData.inputType === "video"
  const rb = apiData.raw_backend_result

  const result: any = {
    id: apiData.analysisId,
    inputType: isVideo ? "Cardiac Video" : (apiData.pathway === "brain" ? "Brain Image" : "Cardiac Image"),
    date: apiData.createdAt,
    pipeline: isVideo ? "Temporal Cardiac Ultrasound Analysis" : (apiData.pathway === "brain" ? "Fetal Brain Morphological Analysis" : "Fetal Cardiac Ultrasound Analysis"),
    status: apiData.status,
    technicalDetails: {
      model: isVideo ? "Temporal Sequence Network" : "Multitask Deep Neural Network",
      inputSize: isVideo ? "10 frames (224x224)" : "224x224",
      pipeline: isVideo ? "Temporal Video Analysis" : (apiData.pathway === "brain" ? "Brain Multitask Classification" : "Cardiac Localization & Classification"),
      threshold: 0.50,
      processingMode: isVideo ? "Video Classification" : "Image Classification"
    }
  }

  const ensureDataUri = (str?: string) => {
    if (!str) return undefined
    if (str.startsWith('data:') || str.startsWith('/') || str.startsWith('http')) return str
    return `data:image/jpeg;base64,${str}`
  }

  if (isVideo && rb) {
    const tp = rb.temporal_prediction || {}
    const vm = rb.video_metadata || {}
    result.prediction = tp.predicted_class || "Unknown"
    result.probability = tp.confidence_percentage ?? ((tp.confidence ?? 0) * 100)
    result.chdProbability = tp.chd_percentage ?? ((tp.chd_probability ?? 0) * 100)
    result.normalProbability = tp.healthy_probability !== undefined ? (tp.healthy_probability * 100) : (100 - result.probability)
    
    const framesData: FramePrediction[] = []
    const frameIndices = rb.frames?.frame_indices || []
    const repFrames = rb.frames?.representative_frames || []
    const frameProbs = rb.frames?.frame_probabilities || []
    const gradcamOverlays = rb.explainability?.overlays || []
    
    frameIndices.forEach((idx: number, i: number) => {
      const img = repFrames[i] ? ensureDataUri(repFrames[i]) : undefined
      const fp = frameProbs[i]

      const framePredClass = fp?.predicted_class || result.prediction
      const frameConf = fp?.confidence_percentage ?? (fp?.confidence !== undefined ? fp.confidence * 100 : result.probability)
      const frameChdProb = fp?.chd_percentage ?? (fp?.chd_probability !== undefined ? fp.chd_probability * 100 : (framePredClass === "CHD" ? frameConf : 100 - frameConf))
      const frameHealthyProb = fp?.healthy_probability !== undefined ? fp.healthy_probability * 100 : (100 - frameChdProb)
      const gradcamOv = fp?.gradcam_overlay ? ensureDataUri(fp.gradcam_overlay) : (gradcamOverlays[i] ? ensureDataUri(gradcamOverlays[i]) : undefined)

      framesData.push({ 
        frameIndex: idx, 
        rawFrameIndex: fp?.raw_frame_index,
        timestamp: fp?.timestamp,
        timestampDisplay: fp?.timestamp_display || (fp?.timestamp !== undefined ? `${fp.timestamp.toFixed(2)}s` : undefined),
        predictionClass: framePredClass, 
        probability: frameConf,
        confidence: frameConf,
        chdProbability: frameChdProb,
        healthyProbability: frameHealthyProb,
        imageUrl: fp?.image ? ensureDataUri(fp.image) : img,
        gradcamOverlay: gradcamOv,
        gradcamAvailable: !!gradcamOv || fp?.gradcam_available
      })
    })

    result.base64Image = repFrames.length > 0 ? ensureDataUri(repFrames[0]) : (rb.display_image ? ensureDataUri(rb.display_image) : undefined)
    result.base64GradCam = gradcamOverlays.length > 0 ? ensureDataUri(gradcamOverlays[0]) : (rb.explainability?.overlay ? ensureDataUri(rb.explainability.overlay) : undefined)

    result.videoData = {
      videoUrl: rb.display_video ? (rb.display_video.startsWith('data:') ? rb.display_video : `data:video/mp4;base64,${rb.display_video}`) : "",
      videoPrediction: result.prediction,
      videoProbability: result.probability,
      videoChdProbability: result.chdProbability,
      videoHealthyProbability: result.normalProbability,
      frames: framesData,
      metadata: {
        totalFrames: vm.total_frames || vm.total_frames_in_video || 0,
        fps: vm.fps || 0,
        durationSeconds: vm.duration_seconds || 0,
        sampledFrameCount: vm.sampled_frame_count || vm.frames_analyzed || framesData.length,
        samplingMode: vm.sampling_mode === "research" ? "research" : "enhanced",
        strategyDescription: vm.temporal_sampling_strategy
      },
      xaiDisclaimer: rb.xai_disclaimer || "AI Highlights indicate image regions that contributed to the model prediction. They are provided for interpretability and do not represent a clinical diagnosis or definitive anatomical localization."
    }
  } else if (rb) {
    if (apiData.pathway === "brain" && rb.brain && !rb.brain.routed_away) {
      const b = rb.brain
      const plane = b.anatomical_plane || {}
      const sub = b.brain_subplane || {}
      const abn = b.abnormality_binary || {}

      result.prediction = abn.prediction || "Normal"
      result.probability = abn.confidence_percentage ?? ((abn.confidence || 0) * 100)
      result.anatomicalPlane = plane.plane || "Fetal brain"
      result.anatomicalPlaneConfidence = plane.confidence_percentage ?? ((plane.confidence || 0) * 100)
      result.brainSubplane = sub.subplane || "Unknown"
      result.brainSubplaneConfidence = sub.confidence_percentage ?? ((sub.confidence || 0) * 100)
      result.abnormality = abn.prediction || "Normal"
      result.abnormalityConfidence = abn.confidence_percentage ?? ((abn.confidence || 0) * 100)
      result.normalProbability = abn.normal_probability !== undefined ? (abn.normal_probability * 100) : (result.prediction === "Normal" ? result.probability : 100 - result.probability)
      result.abnormalProbability = abn.abnormal_probability !== undefined ? (abn.abnormal_probability * 100) : (result.prediction === "Abnormal" ? result.probability : 100 - result.probability)
      
      result.base64Image = rb.display_image ? ensureDataUri(rb.display_image) : undefined
      result.base64GradCam = b.explainability?.abnormality_cam?.overlay ? ensureDataUri(b.explainability.abnormality_cam.overlay) : undefined

    } else if (apiData.pathway === "heart" && rb.heart) {
      const h = rb.heart
      const io = h.image_only || {}
      const roi = h.roi_guided || {}
      const seg = h.segmentation || {}
      
      result.prediction = io.predicted_class || roi.predicted_class || "Unknown"
      result.probability = io.confidence_percentage ?? ((io.probability || roi.probability || 0) * 100)
      result.normalProbability = io.healthy_prob !== undefined ? (io.healthy_prob * 100) : (result.prediction === "Normal" ? result.probability : 100 - result.probability)
      result.chdProbability = io.chd_prob !== undefined ? (io.chd_prob * 100) : (result.prediction === "CHD" ? result.probability : 100 - result.probability)
      result.segmentationStatus = seg.status || "VALID"
      result.segmentationReason = seg.reason
      result.segmentationClasses = ["Background", "LV", "MYO"]
      
      result.base64Image = rb.display_image ? ensureDataUri(rb.display_image) : undefined
      result.base64Mask = seg.color_mask ? ensureDataUri(seg.color_mask) : undefined
      result.base64Overlay = seg.overlay ? ensureDataUri(seg.overlay) : undefined
      result.base64GradCam = h.explainability?.overlay ? ensureDataUri(h.explainability.overlay) : undefined
      result.base64GradCamWithRoi = h.explainability?.overlay_with_roi ? ensureDataUri(h.explainability.overlay_with_roi) : undefined
      result.cardiacOverlapPct = h.explainability?.cardiac_overlap_pct
      result.backgroundOverlapPct = h.explainability?.background_overlap_pct
    }
  }

  return result as AnalysisResult
}

export async function getAnalysisHistory(): Promise<AnalysisResult[] | null> {
  if (USE_MOCK_API) {
    return null // Handled in component
  }
  const apiData = await fetchApi(`/analyses`)
  if (!Array.isArray(apiData)) return []
  return apiData.map(item => mapApiResultToFrontend(item))
}
