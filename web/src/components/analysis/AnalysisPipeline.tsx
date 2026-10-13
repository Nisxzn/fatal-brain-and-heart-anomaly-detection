import type { PipelineStage } from "@/lib/mock/analysis"
import { motion } from "framer-motion"
import { Check, ArrowRight, Circle, X } from "lucide-react"

interface AnalysisPipelineProps {
  stages: PipelineStage[]
  currentStageIndex: number
}

export function AnalysisPipeline({ stages, currentStageIndex }: AnalysisPipelineProps) {
  return (
    <div className="relative flex justify-between items-center w-full">
      {/* Background track line */}
      <div className="absolute top-4 left-4 right-4 h-px bg-slate-200 -z-10" />
      
      {/* Animated active progress line */}
      <div 
        className="absolute top-4 left-4 h-px bg-blue-500 -z-10 transition-all duration-1000 ease-in-out" 
        style={{ width: `calc(${(currentStageIndex / (stages.length - 1)) * 100}% - 2rem)` }}
      />

      {stages.map((stage, idx) => {
        const isPast = idx < currentStageIndex
        const isCurrent = idx === currentStageIndex

        let Icon = Circle
        let iconColor = "text-slate-300 bg-white border border-slate-200"
        let textColor = "text-slate-400"
        
        if (stage.status === "completed" || isPast) {
          Icon = Check
          iconColor = "text-white bg-slate-900 border border-slate-900"
          textColor = "text-slate-900 font-semibold"
        } else if (stage.status === "processing" || isCurrent) {
          Icon = ArrowRight
          iconColor = "text-blue-600 bg-white border border-blue-200 shadow-[0_0_15px_rgba(37,99,235,0.3)] animate-pulse"
          textColor = "text-blue-600 font-semibold"
        } else if (stage.status === "failed") {
          Icon = X
          iconColor = "text-white bg-red-500 border border-red-500"
          textColor = "text-red-600 font-semibold"
        }

        return (
          <div key={stage.id} className="flex flex-col items-center gap-3 bg-[#F8FAFC] px-3 z-10">
            <motion.div 
              initial={{ scale: 0.9 }}
              animate={{ scale: isCurrent ? 1.1 : 1 }}
              transition={{ type: "spring", stiffness: 300, damping: 20 }}
              className={`w-8 h-8 rounded-full flex items-center justify-center transition-colors duration-500 ${iconColor}`}
            >
              <Icon className="w-4 h-4" />
            </motion.div>
            <span className={`text-[13px] tracking-wide ${textColor} transition-colors duration-500`}>
              {stage.label}
            </span>
          </div>
        )
      })}
    </div>
  )
}
