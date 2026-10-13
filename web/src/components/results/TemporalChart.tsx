import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import type { FramePrediction } from "@/lib/mock/results"
import { Activity } from "lucide-react"

interface TemporalChartProps {
  frames: FramePrediction[]
}

export function TemporalChart({ frames }: TemporalChartProps) {
  // Simple CSS based chart without recharts to avoid dependencies
  const maxProb = 100
  
  return (
    <Card className="h-full">
      <CardHeader className="pb-3 border-b">
        <CardTitle className="text-sm font-semibold flex items-center gap-2">
          <Activity className="w-4 h-4 text-ai" /> Frame Prediction
        </CardTitle>
      </CardHeader>
      <CardContent className="pt-6">
        <div className="h-48 w-full flex items-end justify-between gap-1 mt-4 relative border-l border-b pb-1 pl-1">
          {/* Y Axis labels */}
          <div className="absolute -left-8 bottom-0 text-[10px] text-muted-foreground font-mono">0%</div>
          <div className="absolute -left-9 top-0 text-[10px] text-muted-foreground font-mono">100%</div>
          <div className="absolute -left-8 top-1/2 -translate-y-1/2 text-[10px] text-muted-foreground font-mono">50%</div>
          
          {/* 50% line */}
          <div className="absolute left-1 right-0 top-1/2 border-t border-dashed border-muted-foreground/30 pointer-events-none" />

          {frames.map((frame, idx) => {
            const chdVal = Number(frame.chdProbability ?? (frame.predictionClass === "CHD" ? frame.probability : 100 - frame.probability))
            const confVal = Number(frame.confidence ?? frame.probability)
            const height = (chdVal / maxProb) * 100
            const isWarning = chdVal >= 50
            const color = isWarning ? "bg-status-abnormal" : "bg-status-normal"
            
            return (
              <div key={idx} className="flex-1 flex flex-col items-center gap-2 group relative">
                {/* Tooltip */}
                <div className="absolute -top-12 opacity-0 group-hover:opacity-100 transition-opacity bg-popover text-popover-foreground text-[10px] px-2 py-1 rounded shadow-lg whitespace-nowrap z-10 font-mono text-center">
                  <div>FRM {(idx + 1).toString().padStart(2, '0')}: Frame Prediction {chdVal.toFixed(1)}%</div>
                  <div className="text-muted-foreground text-[9px]">Frame AI Confidence: {confVal.toFixed(1)}%</div>
                </div>
                
                {/* Value label */}
                <span className="text-[8px] font-mono text-muted-foreground opacity-80 group-hover:opacity-100">
                  {chdVal.toFixed(1)}%
                </span>

                {/* Bar */}
                <div className="w-full relative h-full flex items-end justify-center">
                  <div 
                    className={`w-3/4 max-w-[20px] rounded-t-sm transition-all duration-500 hover:brightness-125 ${color} ${chdVal > 50 ? 'opacity-90' : 'opacity-50'}`} 
                    style={{ height: `${height}%` }}
                  />
                </div>
                
                {/* X Axis label */}
                <div className="text-[9px] text-muted-foreground font-mono">
                  {(idx + 1).toString().padStart(2, '0')}
                </div>
              </div>
            )
          })}
        </div>
        <div className="text-center mt-5 pt-3 border-t space-y-1.5">
          <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold">
            Video Prediction
          </p>
          <p className="text-[11px] text-muted-foreground italic max-w-sm mx-auto leading-relaxed">
            Based on the AI analysis of the sampled cardiac frames. Note that frame-level predictions may vary.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}
