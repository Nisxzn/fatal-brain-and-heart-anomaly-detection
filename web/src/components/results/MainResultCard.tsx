import type { AnalysisResult } from "@/lib/mock/results"
import { Sparkles, CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react"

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
    // Heart image or video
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

  // Calculate Normal vs CHD (or Normal vs Abnormal) probabilities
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

  // Format to 1 decimal place
  const normalFormatted = Number(normalProb.toFixed(1))
  const abnormalFormatted = Number((100 - normalFormatted).toFixed(1))

  // Color tokens:
  let statusBadgeBg = "bg-primary/10 text-primary border-primary/20"
  let predictionColor = "text-foreground"
  let iconBg = "bg-primary/20 text-primary"
  let StatusIcon = HelpCircle

  if (isNormal) {
    statusBadgeBg = "bg-status-normal/10 text-status-normal border-status-normal/20"
    predictionColor = "text-status-normal"
    iconBg = "bg-status-normal/20 text-status-normal"
    StatusIcon = CheckCircle2
  } else if (isAbnormal) {
    statusBadgeBg = "bg-status-abnormal/10 text-status-abnormal border-status-abnormal/20"
    predictionColor = "text-status-abnormal"
    iconBg = "bg-status-abnormal/20 text-status-abnormal"
    StatusIcon = AlertTriangle
  }

  return (
    <div className="w-full bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-6 md:p-8 relative overflow-hidden">
      {/* Top ambient color glow */}
      <div 
        className={`absolute -top-24 -right-24 w-60 h-60 rounded-full blur-3xl opacity-15 pointer-events-none ${
          isNormal ? 'bg-status-normal' : isAbnormal ? 'bg-status-abnormal' : 'bg-primary'
        }`} 
      />

      {/* Main Prediction & Confidence Top Row */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 relative z-10">
        {/* Left: Classification & Badge */}
        <div className="space-y-3">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold tracking-wide border bg-secondary text-secondary-foreground border-border">
              <Sparkles className="w-3.5 h-3.5 text-primary" />
              AI-assisted result
            </span>
            <span className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold border ${statusBadgeBg}`}>
              <StatusIcon className="w-3 h-3" />
              {isNormal ? "Standard Findings" : isAbnormal ? (isBrain ? "Abnormal Morphology" : "Congenital Heart Defect") : "Inconclusive"}
            </span>
          </div>

          <div>
            <p className="text-xs uppercase tracking-widest font-semibold text-muted-foreground mb-1">
              Primary Assessment
            </p>
            <div className="flex items-center gap-3">
              <div className={`p-2 rounded-xl shrink-0 ${iconBg}`}>
                <StatusIcon className="w-6 h-6 md:w-7 md:h-7" />
              </div>
              <h1 className={`text-3xl md:text-4xl lg:text-[42px] font-extrabold tracking-tight leading-none ${predictionColor}`}>
                {predictionText === "CHD" ? "CHD Detected" : predictionText}
              </h1>
            </div>
          </div>
        </div>

        {/* Right: Prominent Confidence Metric */}
        <div className="flex flex-col md:items-end md:text-right pt-4 md:pt-0 border-t md:border-t-0 border-border">
          <p className="text-xs uppercase tracking-widest font-semibold text-muted-foreground mb-1">
            Model Confidence
          </p>
          <div className="flex items-baseline md:justify-end gap-1.5">
            <span className="text-4xl md:text-5xl font-black tracking-tight text-foreground tabular-nums">
              {confidenceFormatted}
            </span>
          </div>
          <p className="text-xs text-muted-foreground mt-1 max-w-[220px]">
            Statistical confidence computed across neural feature representations
          </p>
        </div>
      </div>

      {/* Normal vs CHD / Abnormal Probability Bars */}
      {showProbabilityDistribution && (
        <div className="mt-7 pt-6 border-t border-border">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs uppercase tracking-wider font-semibold text-muted-foreground">
              Probability Distribution
            </span>
            <span className="text-[11px] font-medium text-muted-foreground">
              Decision Threshold: 50.0%
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {/* Normal Probability Bar */}
            <div className="p-3.5 rounded-xl bg-secondary/30 border border-border/60">
              <div className="flex justify-between items-center text-xs font-semibold mb-2">
                <span className="flex items-center gap-1.5 text-foreground">
                  <span className="w-2 h-2 rounded-full bg-status-normal" />
                  Normal Probability
                </span>
                <span className="font-mono text-status-normal tabular-nums text-sm font-bold">
                  {normalFormatted.toFixed(1)}%
                </span>
              </div>
              <div className="h-2 w-full bg-secondary rounded-full overflow-hidden border border-border/20">
                <div 
                  className="h-full bg-status-normal rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(100, Math.max(0, normalFormatted))}%` }}
                />
              </div>
            </div>

            {/* CHD / Abnormal Probability Bar */}
            <div className="p-3.5 rounded-xl bg-secondary/30 border border-border/60">
              <div className="flex justify-between items-center text-xs font-semibold mb-2">
                <span className="flex items-center gap-1.5 text-foreground">
                  <span className="w-2 h-2 rounded-full bg-status-abnormal" />
                  {isBrain ? "Abnormal Probability" : "CHD Probability"}
                </span>
                <span className="font-mono text-status-abnormal tabular-nums text-sm font-bold">
                  {abnormalFormatted.toFixed(1)}%
                </span>
              </div>
              <div className="h-2 w-full bg-secondary rounded-full overflow-hidden border border-border/20">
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

