import type { AnalysisResult } from "@/lib/mock/results"
import { useNavigate } from "react-router-dom"
import { Brain, Film, Heart, ChevronRight, CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react"

interface HistoryListProps {
  records: AnalysisResult[]
}

export function HistoryList({ records }: HistoryListProps) {
  const navigate = useNavigate()

  return (
    <div className="flex flex-col gap-3">
      {records.map((record) => {
        const isBrain = record.inputType === "Brain Image"
        const isVideo = record.inputType === "Cardiac Video"
        
        let prediction = record.prediction
        let isAbnormal = false
        let isNormal = false
        
        if (prediction === "CHD" || prediction === "Abnormal") {
          prediction = isBrain ? "Abnormal" : "CHD Detected"
          isAbnormal = true
        } else if (prediction === "Normal" || prediction === "Healthy") {
          prediction = "Normal"
          isNormal = true
        }
        
        const confidence = Number(record.probability ?? 0).toFixed(1) + "%"

        return (
          <div 
            key={record.id}
            onClick={() => navigate(`/results/${record.id}`)}
            className="group flex flex-col md:flex-row md:items-center justify-between p-4 bg-card border border-border rounded-[18px] hover:shadow-md hover:border-primary/30 transition-all cursor-pointer gap-4"
          >
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 rounded-xl bg-secondary flex items-center justify-center text-secondary-foreground shrink-0 group-hover:scale-105 transition-transform">
                {isVideo ? <Film className="w-5 h-5" /> : isBrain ? <Brain className="w-5 h-5" /> : <Heart className="w-5 h-5" />}
              </div>
              <div>
                <h3 className="font-bold text-sm text-foreground">{record.inputType}</h3>
                <span className="text-xs text-muted-foreground">{new Date(record.date).toLocaleDateString()} at {new Date(record.date).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}</span>
              </div>
            </div>
            
            <div className="flex items-center gap-6 justify-between md:w-[60%] pl-16 md:pl-0">
              <div className="flex items-center gap-6 flex-1">
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground mb-0.5">Prediction</span>
                  <span className={`text-sm font-bold flex items-center gap-1.5 ${isAbnormal ? "text-status-abnormal" : isNormal ? "text-status-normal" : "text-foreground"}`}>
                    {isAbnormal ? <AlertTriangle className="w-3.5 h-3.5" /> : isNormal ? <CheckCircle2 className="w-3.5 h-3.5" /> : <HelpCircle className="w-3.5 h-3.5" />}
                    {prediction}
                  </span>
                </div>
                <div className="flex flex-col hidden sm:flex">
                  <span className="text-[10px] uppercase tracking-wider font-semibold text-muted-foreground mb-0.5">Confidence</span>
                  <span className="text-sm font-mono font-bold text-foreground">{confidence}</span>
                </div>
              </div>
              
              <div className="flex items-center gap-2 text-primary text-sm font-semibold shrink-0">
                View Result
                <ChevronRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
              </div>
            </div>
          </div>
        )
      })}
    </div>
  )
}
