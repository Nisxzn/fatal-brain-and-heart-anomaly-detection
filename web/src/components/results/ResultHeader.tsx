import type { AnalysisResult } from "@/lib/mock/results"
import { format } from "date-fns"
import { CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react"
import { cn } from "@/lib/utils"

interface ResultHeaderProps {
  result: AnalysisResult
}

export function ResultHeader({ result }: ResultHeaderProps) {
  const formattedDate = format(new Date(result.date), "MMM d, yyyy")

  const isNormal = result.prediction === "Normal" || result.prediction === "Healthy" ||
    result.abnormality === "Normal"
  const isAbnormal = result.prediction === "CHD" || result.prediction === "Abnormal" ||
    result.abnormality === "Abnormal"

  const statusLabel = result.status === "uncertain" ? "Uncertain"
    : result.status === "failed" ? "Failed"
    : result.status === "processing" ? "Processing"
    : isNormal ? "Normal findings"
    : isAbnormal ? "Abnormal findings"
    : "Completed"

  const StatusIcon = isNormal ? CheckCircle2 : isAbnormal ? AlertTriangle : HelpCircle

  return (
    <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-6 border-b border-border">
      <div className="space-y-2">
        <h1 className="text-xl font-semibold tracking-tight text-foreground">
          Analysis Results
        </h1>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted-foreground">{result.inputType}</span>
          <span className="text-muted-foreground/40">·</span>
          <span className="text-xs text-muted-foreground">{formattedDate}</span>
          <span className="text-muted-foreground/40">·</span>
          <span className={cn(
            "inline-flex items-center gap-1 text-xs font-medium",
            isNormal ? "text-status-normal" : isAbnormal ? "text-status-abnormal" : "text-muted-foreground"
          )}>
            <StatusIcon className="w-3 h-3" />
            {statusLabel}
          </span>
        </div>
      </div>
    </div>
  )
}
