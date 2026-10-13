import type { AnalysisResult } from "@/lib/mock/results"
import { BarChart2 } from "lucide-react"

interface ProbabilityCardProps {
  result: AnalysisResult
}

export function ProbabilityCard({ result }: ProbabilityCardProps) {
  const isBrain = result.inputType === "Brain Image"

  let label1 = "Normal"
  let prob1 = 0
  let label2 = "CHD"
  let prob2 = 0

  if (isBrain) {
    label1 = "Normal"
    label2 = "Abnormal"
    const abnProb = Number(result.abnormalityConfidence ?? result.probability ?? 50)
    if (result.abnormality === "Abnormal") {
      prob2 = abnProb
      prob1 = Math.max(0, 100 - prob2)
    } else {
      prob1 = abnProb
      prob2 = Math.max(0, 100 - prob1)
    }
  } else {
    label1 = "Normal"
    label2 = "CHD"
    const rawProb = Number(result.probability ?? 50)
    if (result.prediction === "CHD") {
      prob2 = rawProb
      prob1 = Math.max(0, 100 - prob2)
    } else {
      prob1 = rawProb
      prob2 = Math.max(0, 100 - prob1)
    }
  }

  // Ensure exact 1 decimal place summing to 100
  const prob1Rounded = Number(prob1.toFixed(1))
  const prob2Rounded = Number((100 - prob1Rounded).toFixed(1))

  return (
    <div className="w-full bg-white dark:bg-slate-900 border border-slate-200/80 dark:border-slate-800 rounded-[22px] shadow-[0_2px_12px_rgba(0,0,0,0.04)] hover:shadow-[0_4px_20px_rgba(0,0,0,0.06)] transition-all duration-300 p-6 md:p-7 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between pb-4 border-b border-slate-100 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <div className="p-1.5 rounded-lg bg-blue-50 text-blue-600 dark:bg-blue-950/50 dark:text-blue-400">
              <BarChart2 className="w-4 h-4" />
            </div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Probability Distribution
            </h3>
          </div>
          <span className="text-[11px] font-medium text-slate-400 dark:text-slate-500 uppercase tracking-wider">
            Binary Classification
          </span>
        </div>

        <div className="mt-6 space-y-5">
          {/* Normal Row */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-sm">
              <span className="font-semibold text-slate-700 dark:text-slate-200 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-500 inline-block" />
                {label1}
              </span>
              <span className="font-bold text-slate-950 dark:text-white tabular-nums">
                {prob1Rounded.toFixed(1)}%
              </span>
            </div>
            <div className="h-2 w-full bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
              <div 
                className="h-full bg-emerald-500 rounded-full transition-all duration-500"
                style={{ width: `${Math.min(100, Math.max(0, prob1Rounded))}%` }}
              />
            </div>
          </div>

          {/* CHD / Abnormal Row */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-sm">
              <span className="font-semibold text-slate-700 dark:text-slate-200 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-rose-500 inline-block" />
                {label2}
              </span>
              <span className="font-bold text-slate-950 dark:text-white tabular-nums">
                {prob2Rounded.toFixed(1)}%
              </span>
            </div>
            <div className="h-2 w-full bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
              <div 
                className="h-full bg-rose-500 rounded-full transition-all duration-500"
                style={{ width: `${Math.min(100, Math.max(0, prob2Rounded))}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="mt-6 pt-4 border-t border-slate-100 dark:border-slate-800/80 flex items-center justify-between text-xs text-slate-500">
        <span>Decision boundary threshold: 50.0%</span>
        <span className="font-medium text-slate-700 dark:text-slate-300">Sum: 100.0%</span>
      </div>
    </div>
  )
}
