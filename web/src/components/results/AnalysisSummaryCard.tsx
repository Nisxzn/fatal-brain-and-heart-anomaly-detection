import type { AnalysisResult } from "@/lib/mock/results"
import { CheckCircle2, AlertTriangle } from "lucide-react"

interface AnalysisSummaryCardProps {
  result: AnalysisResult
}

export function AnalysisSummaryCard({ result }: AnalysisSummaryCardProps) {
  const isBrain = result.inputType === "Brain Image"
  const isVideo = result.inputType === "Cardiac Video"

  // 1. Determine prediction text & status
  let predictionText = ""
  let isNormal = false
  let isAbnormal = false
  let confidenceVal = 0

  if (isBrain) {
    predictionText = result.abnormality || result.prediction || "Normal"
    isNormal = predictionText === "Normal" || predictionText === "Healthy"
    isAbnormal = predictionText === "Abnormal"
    confidenceVal = Number(result.abnormalityConfidence ?? result.probability ?? 0)
  } else {
    const rawPred = result.prediction
    if (rawPred === "CHD" || rawPred === "Abnormal") {
      predictionText = "CHD"
      isAbnormal = true
      isNormal = false
    } else if (rawPred === "Normal" || rawPred === "Healthy") {
      predictionText = rawPred
      isNormal = true
      isAbnormal = false
    } else {
      predictionText = rawPred || "Normal"
      const lower = predictionText.toLowerCase()
      isNormal = lower === "normal" || lower === "healthy"
      isAbnormal = !isNormal
    }
    confidenceVal = Number(result.probability ?? 0)
  }

  // 2. Cardiac region status
  const segStatus = result.segmentationStatus || "VALID"
  let segLabel = "Detected"
  if (segStatus === "UNCERTAIN") {
    segLabel = "Uncertain"
  } else if (segStatus === "INVALID") {
    segLabel = "Not identified"
  }

  // 3. Explainability status
  const hasExplainability = Boolean(result.base64GradCam || result.base64GradCamWithRoi)

  // 4. Brain anatomical context
  const planeText = result.anatomicalPlane || "Transventricular"

  return (
    <div className="w-full bg-card border border-border rounded-lg p-5">
      <div className="pb-3 border-b border-border flex items-center justify-between">
        <h3 className="text-sm font-semibold tracking-tight text-foreground">
          Quick Summary
        </h3>
        <span className="text-[11px] font-mono text-muted-foreground uppercase">
          {result.inputType}
        </span>
      </div>

      <div className="divide-y divide-border text-xs">
        {/* Prediction */}
        <div className="py-3 flex items-center justify-between gap-3">
          <span className="text-muted-foreground">Prediction</span>
          <div className="flex items-center gap-1.5 font-medium">
            <span className={isAbnormal ? "text-destructive font-semibold" : isNormal ? "text-emerald-500 font-semibold" : "text-foreground"}>
              {predictionText}
            </span>
            {isNormal ? (
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
            ) : isAbnormal ? (
              <AlertTriangle className="w-3.5 h-3.5 text-destructive" />
            ) : null}
          </div>
        </div>

        {/* Confidence */}
        <div className="py-3 flex items-center justify-between gap-3">
          <span className="text-muted-foreground">Confidence</span>
          <div className="flex items-center gap-2">
            <span className="font-mono font-medium text-foreground tabular-nums">
              {confidenceVal.toFixed(1)}%
            </span>
            <div className="w-14 h-1 bg-secondary rounded-full overflow-hidden">
              <div 
                className={`h-full rounded-full ${isAbnormal ? "bg-destructive" : isNormal ? "bg-emerald-500" : "bg-foreground"}`} 
                style={{ width: `${Math.min(100, Math.max(0, confidenceVal))}%` }}
              />
            </div>
          </div>
        </div>

        {/* Input Specific details */}
        {isBrain ? (
          <>
            <div className="py-3 flex items-center justify-between gap-3">
              <span className="text-muted-foreground">Anatomical Plane</span>
              <span className="font-medium text-foreground">{planeText}</span>
            </div>
            {result.anatomicalPlaneConfidence && (
              <div className="py-3 flex items-center justify-between gap-3">
                <span className="text-muted-foreground">Plane Confidence</span>
                <span className="font-mono text-foreground">{Number(result.anatomicalPlaneConfidence).toFixed(1)}%</span>
              </div>
            )}
          </>
        ) : isVideo ? (
          <>
            <div className="py-3 flex items-center justify-between gap-3">
              <span className="text-muted-foreground">Sampled Frames</span>
              <span className="font-mono text-foreground">{result.videoData?.frames?.length || 10} frames</span>
            </div>
            {result.videoData?.metadata?.durationSeconds && (
              <div className="py-3 flex items-center justify-between gap-3">
                <span className="text-muted-foreground">Duration</span>
                <span className="font-mono text-foreground">{result.videoData.metadata.durationSeconds}s</span>
              </div>
            )}
          </>
        ) : (
          <div className="py-3 flex items-center justify-between gap-3">
            <span className="text-muted-foreground">Cardiac Region</span>
            <span className="font-medium text-foreground">{segLabel}</span>
          </div>
        )}

        {/* AI Highlights */}
        <div className="py-3 flex items-center justify-between gap-3">
          <span className="text-muted-foreground">AI Highlights</span>
          <span className="font-medium text-foreground">
            {hasExplainability ? "Available" : "Not Generated"}
          </span>
        </div>

        {/* Input format */}
        <div className="py-3 flex items-center justify-between gap-3">
          <span className="text-muted-foreground">Input Type</span>
          <span className="text-muted-foreground">{result.inputType}</span>
        </div>
      </div>
    </div>
  )
}
