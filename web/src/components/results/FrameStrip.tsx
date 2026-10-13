import type { FramePrediction } from "@/lib/mock/results"
import { Badge } from "@/components/ui/badge"

interface FrameStripProps {
  frames: FramePrediction[]
}

export function FrameStrip({ frames }: FrameStripProps) {
  return (
    <div className="w-full space-y-3">
      <h3 className="text-sm font-semibold uppercase tracking-widest text-muted-foreground mb-4">Sampled Frames</h3>
      <div className="flex gap-4 overflow-x-auto pb-4 scrollbar-thin">
        {frames.map((frame, idx) => {
          const isWarning = frame.predictionClass === "CHD" || frame.predictionClass === "Abnormal"
          const colorClass = isWarning ? "text-status-abnormal bg-status-abnormal/10 border-status-abnormal/30" : "text-status-normal bg-status-normal/10 border-status-normal/30"
          
          return (
            <div key={idx} className="shrink-0 flex flex-col items-center gap-2">
              <div className="w-24 h-24 bg-black rounded-lg border flex items-center justify-center relative overflow-hidden group">
                {frame.imageUrl ? (
                  <img
                    src={frame.imageUrl}
                    alt={`Frame ${frame.frameIndex ?? idx + 1}`}
                    className="w-full h-full object-cover z-0"
                  />
                ) : (
                  <span className="text-white/30 font-mono text-xs z-0 absolute">
                    FRM_{(frame.frameIndex ?? idx + 1).toString().padStart(2, '0')}
                  </span>
                )}
                
                {/* Overlay gradient based on prediction severity */}
                {isWarning && (
                  <div className="absolute inset-0 bg-status-abnormal/20 mix-blend-overlay opacity-50"></div>
                )}

                <div className="absolute bottom-1 right-1">
                  <Badge variant="secondary" className="bg-black/70 text-white backdrop-blur-md text-[9px] px-1 py-0 border-white/10 font-mono">
                    {frame.probability.toFixed(0)}%
                  </Badge>
                </div>
              </div>
              <div className="text-center w-full">
                <p className="text-[10px] font-mono text-muted-foreground mb-1 truncate">
                  {frame.timestampDisplay ? frame.timestampDisplay : `Frame ${frame.frameIndex ?? idx + 1}`}
                </p>
                <Badge variant="outline" className={`text-[9px] uppercase font-bold w-full justify-center py-0 ${colorClass}`}>
                  {frame.predictionClass}
                </Badge>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
