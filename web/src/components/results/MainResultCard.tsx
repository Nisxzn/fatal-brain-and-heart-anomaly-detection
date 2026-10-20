import type { AnalysisResult } from "@/lib/mock/results"
import { CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react"
import { cn } from "@/lib/utils"

interface MainResultCardProps {
  result: AnalysisResult
  showProbabilityDistribution?: boolean
}

export function MainResultCard({ result, showProbabilityDistribution = true }: MainResultCardProps) {
  const isBrain = result.inputType === "Brain Image"
  const isUncertain = result.status === "uncertain" || result.prediction === "Uncertain"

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
    } else if (isUncertain) {
      predictionText = "Uncertain"
      isNormal = false
      isAbnormal = false
    } else {
      predictionText = rawPred || "Normal"
      const lower = predictionText.toLowerCase()
      isNormal = lower === "normal" || lower === "healthy"
      isAbnormal = !isNormal
    }
    confidenceVal = Number(result.probability ?? 0)
  }

  const confidenceFormatted = `${confidenceVal.toFixed(1)}%`

  let normalProb = 0
  let abnormalProb = 0

  if (isBrain) {
    if (result.normalProbability !== undefined && result.abnormalProbability !== undefined) {
      normalProb = result.normalProbability
      abnormalProb = result.abnormalProbability
    } else {
      if (isAbnormal) {
        abnormalProb = confidenceVal
        normalProb = Math.max(0, 100 - abnormalProb)
      } else {
        normalProb = confidenceVal
        abnormalProb = Math.max(0, 100 - normalProb)
      }
    }
  } else {
    if (result.normalProbability !== undefined && result.chdProbability !== undefined) {
      normalProb = result.normalProbability
      abnormalProb = result.chdProbability
    } else {
      if (predictionText === "CHD") {
        abnormalProb = confidenceVal
        normalProb = Math.max(0, 100 - abnormalProb)
      } else {
        normalProb = confidenceVal
        abnormalProb = Math.max(0, 100 - normalProb)
      }
    }
  }

  const normalFormatted = Number(normalProb.toFixed(1))
  const abnormalFormatted = Number((100 - normalFormatted).toFixed(1))

  const StatusIcon = isNormal ? CheckCircle2 : isAbnormal ? AlertTriangle : HelpCircle

  const statusColor = isNormal
    ? "text-status-normal"
    : isAbnormal
    ? "text-status-abnormal"
    : "text-muted-foreground"

  const badgeLabel = isNormal
    ? (isBrain ? "Normal morphology" : "Normal findings")
    : isAbnormal
    ? (isBrain ? "Abnormal morphology" : "CHD detected")
    : "Inconclusive"

  return (
    <div className="w-full bg-card border border-border rounded-lg p-6 space-y-6">
      {/* Result row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        {/* Left: prediction */}
        <div className="space-y-2">
          <div className={cn("inline-flex items-center gap-1.5 text-xs font-medium", statusColor)}>
            <StatusIcon className="w-3.5 h-3.5" />
            {badgeLabel}
          </div>
          <h2 className={cn("text-3xl sm:text-4xl font-bold tracking-tight", statusColor)}>
            {predictionText === "CHD" ? "CHD Detected" : predictionText}
          </h2>
          <p className="text-xs text-muted-foreground leading-relaxed max-w-sm">
            {isNormal
              ? "The model found no signs consistent with structural abnormality in this image."
              : isAbnormal
              ? "The model identified patterns consistent with structural abnormality. Review with a qualified clinician."
              : "The model could not reach a confident conclusion. Consider repeating with a clearer image."}
          </p>
        </div>

        {/* Right: confidence */}
        <div className="sm:text-right space-y-1 sm:shrink-0">
          <p className="text-xs text-muted-foreground uppercase tracking-wider font-medium">AI Confidence</p>
          <p className="text-4xl font-bold tabular-nums tracking-tight text-foreground">
            {confidenceFormatted}
          </p>
          <p className="text-xs text-muted-foreground">Decision threshold: 50.0%</p>
        </div>
      </div>

      {/* Probability distribution */}
      {showProbabilityDistribution && (
        <div className="pt-4 border-t border-border space-y-3">
          <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Probability Distribution</p>
          <div className="space-y-2.5">
            {/* Normal bar */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-muted-foreground">Normal</span>
                <span className="tabular-nums text-status-normal font-semibold">{normalFormatted.toFixed(1)}%</span>
              </div>
              <div className="h-1 w-full bg-secondary rounded-full overflow-hidden">
                <div
                  className="h-full bg-status-normal rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(100, Math.max(0, normalFormatted))}%` }}
                />
              </div>
            </div>

            {/* Abnormal bar */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-muted-foreground">{isBrain ? "Abnormal" : "CHD"}</span>
                <span className="tabular-nums text-status-abnormal font-semibold">{abnormalFormatted.toFixed(1)}%</span>
              </div>
              <div className="h-1 w-full bg-secondary rounded-full overflow-hidden">
                <div
                  className="h-full bg-status-abnormal rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(100, Math.max(0, abnormalFormatted))}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
