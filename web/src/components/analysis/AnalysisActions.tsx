import { Button } from "@/components/ui/button"
import { RefreshCw, Download } from "lucide-react"

interface AnalysisActionsProps {
  onReset: () => void
}

export function AnalysisActions({ onReset }: AnalysisActionsProps) {
  return (
    <div className="flex justify-between items-center pt-6 border-t mt-8">
      <div className="text-xs text-muted-foreground">
        Research prototype — model outputs are not clinically validated diagnoses.
      </div>
      <div className="flex gap-3">
        <Button variant="outline" size="sm" onClick={onReset} className="gap-2">
          <RefreshCw className="h-4 w-4" /> New Analysis
        </Button>
        <Button size="sm" className="gap-2 bg-ai text-ai-foreground hover:bg-ai/90">
          <Download className="h-4 w-4" /> Export Results
        </Button>
      </div>
    </div>
  )
}
