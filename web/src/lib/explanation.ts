import type { AnalysisResult } from "./mock/results"

export interface AiExplanation {
  whatWasAnalyzed: string
  whatAiFound: string
  whatInfluenced: string
  anatomicalRegion: string
  overallInterpretation: string
}

export function generateExplanation(result: AnalysisResult): AiExplanation {
  const isBrain = result.inputType === "Brain Image"
  const isVideo = result.inputType === "Cardiac Video"
  
  const rawPred = result.prediction
  const rawProb = Number(result.probability ?? 0)
  const isUncertain = result.status === "uncertain" || rawPred === "Uncertain"

  let mainPrediction = ""
  let primaryConfidence = 0

  if (isBrain) {
    mainPrediction = result.abnormality || result.prediction || "Normal"
    primaryConfidence = Number(result.abnormalityConfidence ?? rawProb)
  } else {
    if (rawPred === "CHD" || rawPred === "Abnormal") mainPrediction = "CHD"
    else if (rawPred === "Normal" || rawPred === "Healthy") mainPrediction = "Normal"
    else if (isUncertain) mainPrediction = "Uncertain"
    else mainPrediction = rawPred || "Normal"
    primaryConfidence = rawProb
  }

  const confFormatted = primaryConfidence.toFixed(1)
  const hasGradCAM = Boolean(result.base64GradCam || result.base64GradCamWithRoi)
  
  // 1. What was analyzed
  let whatWasAnalyzed = ""
  if (isVideo) {
    whatWasAnalyzed = "The uploaded cardiac video was analyzed using selected frames from the sequence. Individual frames were evaluated for visual patterns, and the frame-level analysis was combined to produce the overall video prediction."
  } else if (isBrain) {
    whatWasAnalyzed = "The uploaded image was analyzed as a fetal brain ultrasound. The AI evaluated the visible anatomical view and identified the corresponding brain plane before generating the abnormality prediction."
  } else {
    whatWasAnalyzed = "The uploaded image was analyzed as a fetal cardiac ultrasound. The analysis focused on visual patterns within the cardiac region to determine the predicted result."
  }

  // 2. What the AI found
  let whatAiFound = ""
  if (mainPrediction === "Uncertain") {
    whatAiFound = "The AI could not make a confident prediction for this image based on the visible visual patterns."
  } else {
    whatAiFound = `The AI classified this ${isVideo ? 'video' : 'image'} as ${mainPrediction} with an AI confidence of ${confFormatted}%. The prediction was based on visual patterns identified in the analyzed ultrasound ${isVideo ? 'frames' : 'image'}.`
  }

  // 3. What influenced the result
  let whatInfluenced = ""
  if (hasGradCAM) {
    if (isVideo) {
      whatInfluenced = "The frame AI Highlights show the regions that contributed to the model’s prediction for each selected frame. These visualizations indicate where the model found information that influenced its decision across the video sequence."
    } else {
      whatInfluenced = "The AI Highlights indicate the image regions that contributed most to the model’s prediction. In this analysis, the highlighted regions are concentrated around the areas that the model considered visually relevant."
    }
  } else {
    whatInfluenced = "No visual AI Highlights were generated for this analysis."
  }

  // 4. Anatomical / Region Information
  let anatomicalRegion = ""
  if (isBrain) {
    const plane = result.prediction || result.anatomicalPlane || "Fetal Brain"
    const subplane = result.brainSubplane || "Trans-thalamic"
    anatomicalRegion = `The image was identified as a fetal brain view, with the model assigning the detected plane as ${subplane} (category: ${plane}). This anatomical classification provides context for the subsequent brain analysis.`
  } else if (isVideo) {
    const frameCount = result.videoData?.frames?.length || 0
    anatomicalRegion = `The AI analyzed ${frameCount > 0 ? frameCount : 'multiple'} cardiac frames from the sequence. The temporal aggregation of these frames provided the contextual basis for the final video-level prediction.`
  } else {
    if (result.segmentationStatus === "VALID") {
      anatomicalRegion = "The AI-assisted cardiac region analysis identified a usable region of interest within the ultrasound image. This region was used as an additional visual reference during analysis."
    } else {
      anatomicalRegion = "The cardiac region could not be confidently localized in this image. The result should therefore be interpreted with additional caution."
    }
  }

  // 5. Overall interpretation
  let overallInterpretation = ""
  if (mainPrediction === "Uncertain") {
    overallInterpretation = `Overall, FetalSense AI could not produce a confident prediction for this ultrasound. This result represents the model’s output for the uploaded image and should not be interpreted as a clinical diagnosis.`
  } else {
    overallInterpretation = `Overall, FetalSense AI classified the uploaded ultrasound as ${mainPrediction} with an AI confidence of ${confFormatted}%. The AI Highlights ${hasGradCAM ? 'show the visual regions that contributed to this prediction' : 'are unavailable'}, while the ${isBrain ? 'anatomical plane classification' : 'cardiac-region analysis'} provides additional localization information. These outputs describe the model’s analysis of the ${isVideo ? 'video' : 'image'} and should not be interpreted as a clinical diagnosis.`
  }

  return {
    whatWasAnalyzed,
    whatAiFound,
    whatInfluenced,
    anatomicalRegion,
    overallInterpretation
  }
}
