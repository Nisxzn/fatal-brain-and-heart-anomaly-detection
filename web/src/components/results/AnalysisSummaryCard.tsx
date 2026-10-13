import type { AnalysisResult } from "@/lib/mock/results"
import { CheckCircle2, AlertTriangle, Activity, Sparkles, Layers, ShieldCheck, Compass } from "lucide-react"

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
  let segLabel = "Cardiac region detected"
  if (segStatus === "UNCERTAIN") {
    segLabel = "Cardiac region could not be confidently identified"
  } else if (segStatus === "INVALID") {
    segLabel = "Cardiac region could not be confidently identified"
  }

  // 3. Explainability status
  const hasExplainability = Boolean(result.base64GradCam || result.base64GradCamWithRoi)

  // 4. Brain anatomical context
  const planeText = result.anatomicalPlane || result.prediction || "Fetal Brain"

  return (
    <div className="w-full relative overflow-hidden bg-gradient-to-br from-card via-card to-secondary/10 border border-border rounded-[22px] shadow-md hover:shadow-lg transition-all duration-300 p-5 md:p-6 ring-1 ring-white/5">
      {/* Subtle background glow */}
      <div className="absolute top-0 left-1/4 w-1/2 h-full bg-primary/5 blur-3xl -z-10 rounded-full" />
      
      {/* Header bar */}
      <div className="flex items-center justify-between pb-4 border-b border-border/50">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
            <Activity className="w-4 h-4" />
          </div>
          <h3 className="text-sm font-bold tracking-tight text-foreground">
            Analysis Summary
          </h3>
        </div>
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
          Executive Overview
        </span>
      </div>

      {/* Compact Vertical Summary Items */}
      <div className="flex flex-col gap-3 mt-4">
        {/* Item 1: Prediction */}
        <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
          <div>
            <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
              Prediction
            </span>
            <span className="text-sm font-bold text-foreground">
              {predictionText}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-bold border ${
                isNormal
                  ? "bg-status-normal/10 text-status-normal border-status-normal/20"
                  : isAbnormal
                  ? "bg-status-abnormal/10 text-status-abnormal border-status-abnormal/20"
                  : "bg-primary/10 text-primary border-primary/20"
              }`}
            >
              {isNormal ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
            </span>
          </div>
        </div>

        {/* Item 2: Confidence */}
        <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
          <div>
            <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
              AI Confidence
            </span>
            <div className="flex items-baseline gap-1">
              <span className="text-xl font-black tracking-tight text-foreground tabular-nums">
                {confidenceVal.toFixed(1)}%
              </span>
            </div>
          </div>
          <div className="w-20 h-1.5 bg-secondary border border-border/20 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full ${
                isNormal ? "bg-status-normal" : isAbnormal ? "bg-status-abnormal" : "bg-primary"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, confidenceVal))}%` }}
            />
          </div>
        </div>

        {/* Item 3: Cardiac Region Status OR Brain Anatomical Plane */}
        {isBrain ? (
          <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
            <div>
              <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Anatomical Verification
              </span>
              <div className="text-sm font-bold text-foreground">
                {planeText}
              </div>
            </div>
            <Compass className="w-4 h-4 text-primary" />
          </div>
        ) : isVideo ? (
          <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
            <div>
              <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Temporal Sequence
              </span>
              <div className="text-sm font-bold text-foreground">
                {result.videoData?.frames?.length || 10} Frames Sampled
              </div>
            </div>
            <ShieldCheck className="w-4 h-4 text-primary" />
          </div>
        ) : (
          <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
            <div>
              <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Cardiac Region
              </span>
              <div className="text-sm font-bold text-foreground truncate max-w-[150px]">
                {segLabel}
              </div>
            </div>
            <Layers className="w-4 h-4 text-primary shrink-0" />
          </div>
        )}

        {/* Item 4: Explainability Available */}
        <div className="p-3.5 rounded-[16px] bg-gradient-to-br from-background to-secondary/10 border border-border/60 shadow-sm flex items-center justify-between group hover:border-border transition-colors">
          <div>
            <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
              Explainable AI
            </span>
            <div className="text-sm font-bold text-foreground">
              {hasExplainability ? "Available" : "Not Available"}
            </div>
          </div>
          <Sparkles className="w-4 h-4 text-primary" />
        </div>
      </div>
    </div>
  )
}
