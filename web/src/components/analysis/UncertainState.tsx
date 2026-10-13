import { AlertCircle, FileWarning } from "lucide-react"
import { Button } from "@/components/ui/button"

interface UncertainStateProps {
  onRetry: () => void
  onViewInput: () => void
}

export function UncertainState({ onRetry }: UncertainStateProps) {
  return (
    <div className="flex flex-col items-center justify-center py-20 w-full max-w-2xl mx-auto text-center bg-white rounded-[24px] border border-slate-200 shadow-[0_10px_40px_rgba(15,23,42,0.04)]">
      <div className="w-16 h-16 rounded-full bg-amber-50 text-amber-500 flex items-center justify-center mb-6">
        <AlertCircle className="h-8 w-8" />
      </div>
      
      <h2 className="text-3xl font-bold tracking-tight text-slate-900 mb-3">Analysis requires review</h2>
      <p className="text-slate-500 text-lg mb-10">
        The model could not confidently complete this analysis.
      </p>

      <div className="flex gap-4">
        <Button onClick={onRetry} className="bg-slate-900 hover:bg-slate-800 text-white rounded-xl px-6 h-12 shadow-sm transition-all hover:-translate-y-0.5">
          <FileWarning className="h-4 w-4 mr-2" /> Try Another File
        </Button>
      </div>
    </div>
  )
}
