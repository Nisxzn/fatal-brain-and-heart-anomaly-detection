import { Cpu, Activity } from "lucide-react"
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"

interface PredictionCardProps {
  title: string
  predictionClass: string
  probability: number
  model?: string
  threshold?: number
  isAbnormal?: boolean
}

export function PredictionCard({ title, predictionClass, probability, model, threshold, isAbnormal }: PredictionCardProps) {
  const isWarning = isAbnormal ?? (predictionClass === "CHD" || predictionClass === "Abnormal")
  const colorClass = isWarning ? "text-status-abnormal" : "text-status-normal"
  const bgClass = isWarning ? "bg-status-abnormal" : "bg-status-normal"

  return (
    <Card className="border-t-4 border-t-primary relative overflow-hidden">
      {isWarning && (
        <div className="absolute top-0 right-0 p-4 opacity-5 pointer-events-none">
          <Activity className="w-32 h-32 text-status-abnormal" />
        </div>
      )}
      <CardHeader className="pb-3 border-b">
        <div className="flex justify-between items-start">
          <CardTitle className="text-sm font-semibold flex items-center gap-2">
            <Cpu className="h-4 w-4 text-ai" /> {title}
          </CardTitle>
          <Badge variant="outline" className="text-[10px] uppercase tracking-wider font-semibold border-primary/20 text-primary bg-primary/5">
            Model Output
          </Badge>
        </div>
      </CardHeader>
      
      <CardContent className="pt-6 relative z-10">
        <div className="flex flex-col gap-6">
          
          <div className="flex items-end justify-between">
            <div>
              <p className="text-xs text-muted-foreground uppercase tracking-widest font-semibold mb-1">Prediction</p>
              <h3 className={`text-3xl font-extrabold ${colorClass}`}>{predictionClass}</h3>
            </div>
            <div className="text-right">
              <p className="text-xs text-muted-foreground uppercase tracking-widest font-semibold mb-1">Probability</p>
              <h3 className="text-2xl font-bold font-mono">{probability.toFixed(1)}%</h3>
            </div>
          </div>

          <div className="space-y-2">
            <div className="h-2 w-full bg-secondary rounded-full overflow-hidden">
              <div 
                className={`h-full transition-all ${bgClass}`}
                style={{ width: `${probability}%` }}
              />
            </div>
            {threshold !== undefined && (
              <div className="w-full relative h-4">
                <div 
                  className="absolute top-0 bottom-0 w-px bg-muted-foreground/50 z-10" 
                  style={{ left: `${threshold * 100}%` }}
                >
                  <span className="absolute -top-4 -translate-x-1/2 text-[9px] font-mono text-muted-foreground">
                    Thr:{threshold.toFixed(2)}
                  </span>
                </div>
              </div>
            )}
          </div>

          {model && (
            <div className="mt-2 p-3 bg-muted/50 rounded-md border text-xs text-muted-foreground font-mono flex justify-between items-center">
              <span>Model Architecture:</span>
              <span className="font-semibold text-foreground">{model}</span>
            </div>
          )}

        </div>
      </CardContent>
    </Card>
  )
}
