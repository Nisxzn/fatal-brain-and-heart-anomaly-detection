import { Card, CardContent } from "@/components/ui/card"

interface ProbabilityDisplayProps {
  prediction: string
  probability: number
}

export function ProbabilityDisplay({ prediction, probability }: ProbabilityDisplayProps) {
  const isCHD = prediction === "CHD"
  const isAbnormal = prediction === "Abnormal" || isCHD
  
  const mainLabel = isCHD ? "CHD Detected" : (isAbnormal ? "Abnormal" : "Normal")
  const pMain = Number(probability)
  
  const mainColorClass = isAbnormal ? "text-red-600" : "text-green-600"
  const barColorClass = isAbnormal ? "bg-red-500" : "bg-green-500"

  return (
    <Card>
      <CardContent className="pt-6 space-y-4">
        <div>
           <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Result</p>
           <p className={`font-bold text-lg ${mainColorClass}`}>
             {mainLabel} <span className="font-mono text-sm font-normal ml-2 text-muted-foreground">{pMain.toFixed(1)}%</span>
           </p>
        </div>
        <div className="h-px bg-border w-full"></div>
        <div>
           <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-3">Model Confidence</p>
           <div className="space-y-3">
             <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
               <div 
                 className={`h-full transition-all ${barColorClass}`}
                 style={{ width: `${pMain}%` }}
               />
             </div>
           </div>
        </div>
      </CardContent>
    </Card>
  )
}
