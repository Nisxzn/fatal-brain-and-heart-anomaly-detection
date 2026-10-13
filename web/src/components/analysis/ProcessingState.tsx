import { useState, useEffect } from "react"
import type { PipelineStage } from "@/lib/mock/analysis"
import { AnalysisPipeline } from "./AnalysisPipeline"
import { motion, AnimatePresence } from "framer-motion"
import { Activity } from "lucide-react"

interface ProcessingStateProps {
  stages: PipelineStage[]
  currentStageIndex: number
}

const MESSAGES = [
  "Reviewing ultrasound frames",
  "Analyzing anatomical patterns",
  "Examining visual features",
  "Preparing your results"
]

export function ProcessingState({ stages, currentStageIndex }: ProcessingStateProps) {
  const [msgIndex, setMsgIndex] = useState(0)

  useEffect(() => {
    const interval = setInterval(() => {
      setMsgIndex((prev) => (prev + 1) % MESSAGES.length)
    }, 2500)
    return () => clearInterval(interval)
  }, [])

  return (
    <div className="flex flex-col items-center justify-center py-10 w-full max-w-3xl mx-auto text-center">
      
      {/* Animated Orb / Scanner Visual */}
      <div className="relative mb-14 flex items-center justify-center">
        {/* Ambient glows */}
        <div className="absolute w-48 h-48 bg-primary/10 rounded-full blur-3xl animate-pulse" style={{ animationDuration: '3s' }} />
        <div className="absolute w-32 h-32 bg-ai/10 rounded-full blur-2xl animate-pulse" style={{ animationDuration: '4s', animationDelay: '1s' }} />
        
        {/* Rings */}
        <div className="absolute w-32 h-32 border border-primary/20 rounded-full animate-[ping_3s_cubic-bezier(0,0,0.2,1)_infinite]" />
        <div className="absolute w-24 h-24 border border-ai/30 rounded-full animate-[ping_2s_cubic-bezier(0,0,0.2,1)_infinite]" style={{ animationDelay: '0.5s' }} />
        
        {/* Core */}
        <div className="relative z-10 w-20 h-20 bg-card rounded-full border border-border shadow-[0_10px_40px_rgba(37,99,235,0.15)] flex items-center justify-center">
           <Activity className="w-8 h-8 text-primary animate-pulse" style={{ animationDuration: '2s' }} />
        </div>
      </div>
      
      <h2 className="text-2xl md:text-3xl font-bold mb-4 tracking-tight text-foreground">
        Analyzing your ultrasound
      </h2>
      <p className="text-muted-foreground text-lg mb-8 max-w-md mx-auto">
        FetalSense AI is reviewing your ultrasound for relevant visual patterns.
      </p>

      {/* Rotating Messages */}
      <div className="h-8 mb-12 flex items-center justify-center">
        <AnimatePresence mode="wait">
          <motion.div
            key={msgIndex}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.3 }}
            className="text-sm font-medium text-primary bg-primary/10 px-4 py-1.5 rounded-full border border-primary/20"
          >
            {MESSAGES[msgIndex]}
          </motion.div>
        </AnimatePresence>
      </div>

      <div className="w-full max-w-xl mx-auto px-4 mb-10">
        <AnalysisPipeline stages={stages} currentStageIndex={currentStageIndex} />
      </div>

    </div>
  )
}
