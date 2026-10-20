import { useState, useEffect } from "react"
import type { PipelineStage } from "@/lib/mock/analysis"
import { motion, AnimatePresence } from "framer-motion"
import { Loader2 } from "lucide-react"

interface ProcessingStateProps {
  stages: PipelineStage[]
  currentStageIndex: number
}

const MESSAGES = [
  "Reviewing ultrasound frames...",
  "Analyzing anatomical patterns...",
  "Examining visual features...",
  "Preparing your results...",
]

export function ProcessingState({ stages, currentStageIndex }: ProcessingStateProps) {
  const [msgIndex, setMsgIndex] = useState(0)

  useEffect(() => {
    const interval = setInterval(() => {
      setMsgIndex((prev) => (prev + 1) % MESSAGES.length)
    }, 2500)
    return () => clearInterval(interval)
  }, [])

  const completedCount = stages.filter(s => s.status === "completed").length
  const progress = stages.length > 0 ? (completedCount / stages.length) * 100 : 0

  return (
    <div className="flex flex-col items-center justify-center py-20 w-full max-w-md mx-auto text-center gap-6">
      {/* Spinner */}
      <div className="w-10 h-10 flex items-center justify-center text-muted-foreground">
        <Loader2 className="w-6 h-6 animate-spin" />
      </div>

      {/* Title */}
      <div className="space-y-2">
        <h2 className="text-base font-semibold text-foreground tracking-tight">
          Analyzing your ultrasound
        </h2>
        <p className="text-xs text-muted-foreground">
          This may take a moment. Please keep this tab open.
        </p>
      </div>

      {/* Progress bar */}
      <div className="w-full max-w-xs">
        <div className="h-0.5 w-full bg-border rounded-full overflow-hidden">
          <motion.div
            className="h-full bg-foreground rounded-full"
            initial={{ width: "5%" }}
            animate={{ width: `${Math.max(5, progress)}%` }}
            transition={{ duration: 0.5 }}
          />
        </div>
      </div>

      {/* Rotating message */}
      <AnimatePresence mode="wait">
        <motion.p
          key={msgIndex}
          initial={{ opacity: 0, y: 3 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -3 }}
          transition={{ duration: 0.25 }}
          className="text-xs text-muted-foreground"
        >
          {MESSAGES[msgIndex]}
        </motion.p>
      </AnimatePresence>

      {/* Stage indicators */}
      {stages.length > 0 && (
        <div className="flex items-center gap-2">
          {stages.map((stage, idx) => (
            <div
              key={stage.id}
              className={`flex items-center gap-1.5 text-xs ${
                stage.status === "completed"
                  ? "text-foreground"
                  : idx === currentStageIndex
                  ? "text-muted-foreground"
                  : "text-border"
              }`}
            >
              <div className={`w-1.5 h-1.5 rounded-full ${
                stage.status === "completed"
                  ? "bg-foreground"
                  : idx === currentStageIndex
                  ? "bg-muted-foreground animate-pulse"
                  : "bg-border"
              }`} />
              {stage.label}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
