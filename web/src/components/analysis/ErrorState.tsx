import { AlertTriangle, RefreshCw, XCircle } from "lucide-react"
import { Button } from "@/components/ui/button"

interface ErrorStateProps {
  onRetry: () => void
}

export function ErrorState({ onRetry }: ErrorStateProps) {
  return (
    <div className="flex flex-col items-center justify-center py-16 px-6 w-full max-w-xl mx-auto text-center bg-card rounded-lg border border-border">
      <div className="w-10 h-10 rounded-md bg-destructive/10 text-destructive flex items-center justify-center mb-4">
        <AlertTriangle className="h-5 w-5 stroke-[1.5]" />
      </div>
      
      <h2 className="text-base font-semibold tracking-tight text-foreground mb-1.5">Something went wrong</h2>
      <p className="text-xs text-muted-foreground mb-6 max-w-sm">
        We couldn't complete this analysis. Please check the file format or try another ultrasound scan.
      </p>

      <div className="flex gap-2">
        <Button onClick={onRetry} size="sm" className="rounded-md h-8 text-xs font-medium">
          <RefreshCw className="h-3.5 w-3.5 mr-1.5" /> Try Again
        </Button>
        <Button variant="outline" size="sm" onClick={onRetry} className="rounded-md h-8 text-xs font-medium">
          <XCircle className="h-3.5 w-3.5 mr-1.5" /> Choose Another File
        </Button>
      </div>
    </div>
  )
}
