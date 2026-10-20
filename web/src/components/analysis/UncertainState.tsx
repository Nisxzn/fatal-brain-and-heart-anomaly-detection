import { AlertCircle, FileWarning } from "lucide-react"
import { Button } from "@/components/ui/button"

interface UncertainStateProps {
  onRetry: () => void
  onViewInput: () => void
}

export function UncertainState({ onRetry }: UncertainStateProps) {
  return (
    <div className="flex flex-col items-center justify-center py-16 px-6 w-full max-w-xl mx-auto text-center bg-card rounded-lg border border-border">
      <div className="w-10 h-10 rounded-md bg-secondary text-muted-foreground flex items-center justify-center mb-4">
        <AlertCircle className="h-5 w-5 stroke-[1.5]" />
      </div>
      
      <h2 className="text-base font-semibold tracking-tight text-foreground mb-1.5">Analysis requires review</h2>
      <p className="text-xs text-muted-foreground mb-6 max-w-sm">
        The model could not confidently complete this analysis. Try submitting a clearer image or another plane.
      </p>

      <div className="flex gap-2">
        <Button onClick={onRetry} size="sm" className="rounded-md h-8 text-xs font-medium">
          <FileWarning className="h-3.5 w-3.5 mr-1.5" /> Try Another File
        </Button>
      </div>
    </div>
  )
}
