import type { AnalysisResult } from "@/lib/mock/results"
import { format } from "date-fns"
import { Plus } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useNavigate } from "react-router-dom"

interface ResultHeaderProps {
  result: AnalysisResult
}

export function ResultHeader({ result }: ResultHeaderProps) {
  const navigate = useNavigate()
  
  const formattedDate = format(new Date(result.date), "MMM d, yyyy")
  
  let statusText = "Completed"
  if (result.status === "processing") statusText = "Processing"
  if (result.status === "failed") statusText = "Failed"
  if (result.status === "uncertain") statusText = "Uncertain"
  
  return (
    <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-border/50">
      <div>
        <h1 className="text-2xl md:text-[28px] font-extrabold tracking-tight text-foreground mb-1.5">
          Analysis Results
        </h1>
        <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground font-medium">
          <span>{result.inputType}</span>
          <span>&bull;</span>
          <span>{formattedDate}</span>
          <span>&bull;</span>
          <span className={result.status === "completed" ? "text-status-normal" : "text-primary"}>
            {statusText}
          </span>
        </div>
      </div>

      <div className="flex items-center">
        <Button
          onClick={() => navigate("/analysis")}
          className="font-semibold px-5 py-2.5 rounded-xl shadow-sm transition-all hover:-translate-y-0.5 gap-2"
        >
          <Plus className="w-4 h-4" />
          New Analysis
        </Button>
      </div>
    </div>
  )
}
