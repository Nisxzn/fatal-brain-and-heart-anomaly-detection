import type { AnalysisResult } from "@/lib/mock/results"
import { CheckCircle2, AlertTriangle, Activity } from "lucide-react"

interface AnalysisSummaryProps {
  result: AnalysisResult
}

export function AnalysisSummary({ result }: AnalysisSummaryProps) {
  const isBrain = result.inputType === "Brain Image"

  let predictionText = ""
  let isNormal = false
  let confidenceVal = 0

  if (isBrain) {
    predictionText = result.abnormality || result.prediction || "Normal"
    isNormal = predictionText === "Normal" || predictionText === "Healthy"
    confidenceVal = Number(result.abnormalityConfidence ?? result.probability ?? 0)
  } else {
    const rawPred = result.prediction
    if (rawPred === "CHD" || rawPred === "Abnormal") {
      predictionText = "CHD Detected"
      isNormal = false
    } else if (rawPred === "Normal" || rawPred === "Healthy") {
      predictionText = "Normal"
      isNormal = true
    } else {
      predictionText = rawPred || "Normal"
      const lower = predictionText.toLowerCase()
      isNormal = lower === "normal" || lower === "healthy"
    }
    confidenceVal = Number(result.probability ?? 0)
  }

  const planeText = result.anatomicalPlane || result.prediction || "Fetal Brain"
  const subplaneText = result.brainSubplane || "Trans-thalamic"

  const hasExplainability = Boolean(result.base64GradCam || result.base64GradCamWithRoi)
  const isDetected = result.segmentationStatus === "VALID"

  return (
    <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-6 md:p-8">
      <div className="flex items-center gap-2 pb-4 border-b border-border/60 mb-4">
        <Activity className="w-5 h-5 text-primary" />
        <h3 className="text-lg font-bold tracking-tight text-foreground">
          Analysis Summary
        </h3>
      </div>

      <div className="flex flex-col gap-4">
        <div className="flex justify-between items-center py-2 border-b border-border/40">
          <span className="text-sm text-muted-foreground font-medium">Prediction</span>
          <span className="text-sm font-semibold flex items-center gap-1.5">
             {isNormal ? <CheckCircle2 className="w-4 h-4 text-status-normal" /> : <AlertTriangle className="w-4 h-4 text-status-abnormal" />}
             {predictionText}
          </span>
        </div>
        
        <div className="flex justify-between items-center py-2 border-b border-border/40">
          <span className="text-sm text-muted-foreground font-medium">Confidence</span>
          <span className="text-sm font-semibold">{confidenceVal.toFixed(1)}%</span>
        </div>

        {isBrain ? (
          <>
            <div className="flex justify-between items-center py-2 border-b border-border/40">
              <span className="text-sm text-muted-foreground font-medium">Plane</span>
              <span className="text-sm font-semibold">{planeText}</span>
            </div>
            <div className="flex justify-between items-center py-2 border-b border-border/40">
              <span className="text-sm text-muted-foreground font-medium">Subplane</span>
              <span className="text-sm font-semibold">{subplaneText}</span>
            </div>
          </>
        ) : (
          <>
            <div className="flex justify-between items-center py-2 border-b border-border/40">
              <span className="text-sm text-muted-foreground font-medium">Cardiac Region</span>
              <span className="text-sm font-semibold">{isDetected ? "Detected" : "Uncertain"}</span>
            </div>
            <div className="flex justify-between items-center py-2 border-b border-border/40">
              <span className="text-sm text-muted-foreground font-medium">AI Highlights</span>
              <span className="text-sm font-semibold">{hasExplainability ? "Available" : "Not Available"}</span>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
