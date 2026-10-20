import { Button } from "@/components/ui/button"
import { Database, Plus } from "lucide-react"
import { useNavigate } from "react-router-dom"

export function EmptyResults() {
  const navigate = useNavigate()
  
  return (
    <div className="border border-dashed border-border rounded-lg bg-card/50 flex flex-col items-center justify-center py-16 px-6 text-center mt-6">
      <div className="w-9 h-9 rounded-md border border-border text-muted-foreground flex items-center justify-center mb-3.5">
        <Database className="w-4 h-4 stroke-[1.5]" />
      </div>
      <h2 className="text-sm font-semibold tracking-tight text-foreground mb-1">No analysis results yet</h2>
      <p className="text-xs text-muted-foreground mb-6 max-w-sm">
        Upload an ultrasound scan or cardiac video to run the analysis pipeline and review outputs.
      </p>
      <Button onClick={() => navigate('/analysis')} size="sm" className="rounded-md h-8 text-xs font-medium gap-1.5">
        <Plus className="w-3.5 h-3.5" />
        Start New Analysis
      </Button>
    </div>
  )
}
