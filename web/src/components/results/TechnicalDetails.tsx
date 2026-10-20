import { useState } from "react"
import { ChevronDown, ChevronUp, Database, Network, Code2, Server } from "lucide-react"
import type { TechnicalDetails as TechDetailsType } from "@/lib/mock/results"

interface TechnicalDetailsProps {
  details: TechDetailsType
}

export function TechnicalDetails({ details }: TechnicalDetailsProps) {
  const [isExpanded, setIsExpanded] = useState(false)

  return (
    <div className="w-full bg-card border border-border rounded-lg overflow-hidden transition-colors">
      <button 
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-4 px-5 hover:bg-secondary/40 transition-colors focus:outline-none"
      >
        <div className="flex items-center gap-3">
          <div className="text-left">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Technical Details</h3>
            <p className="text-xs text-foreground/80 mt-0.5">Model pipeline, resolution, and inference parameters</p>
          </div>
        </div>
        <div className="text-muted-foreground flex items-center justify-center p-1 rounded-md hover:bg-secondary">
          {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </div>
      </button>

      {isExpanded && (
        <div className="px-5 pb-5 pt-3 border-t border-border bg-secondary/15">
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
            <div className="p-3 rounded-md bg-card border border-border">
              <div className="flex items-center gap-1.5 text-muted-foreground mb-1">
                <Network className="w-3.5 h-3.5" />
                <span className="text-[10px] uppercase tracking-wider font-semibold">Pipeline</span>
              </div>
              <p className="text-xs font-medium text-foreground">{details.pipeline}</p>
            </div>

            <div className="p-3 rounded-md bg-card border border-border">
              <div className="flex items-center gap-1.5 text-muted-foreground mb-1">
                <Database className="w-3.5 h-3.5" />
                <span className="text-[10px] uppercase tracking-wider font-semibold">Input Size</span>
              </div>
              <p className="text-xs font-mono font-medium text-foreground">{details.inputSize}</p>
            </div>

            <div className="p-3 rounded-md bg-card border border-border">
              <div className="flex items-center gap-1.5 text-muted-foreground mb-1">
                <Code2 className="w-3.5 h-3.5" />
                <span className="text-[10px] uppercase tracking-wider font-semibold">Threshold</span>
              </div>
              <p className="text-xs font-mono font-medium text-foreground">{details.threshold.toFixed(2)}</p>
            </div>

            <div className="p-3 rounded-md bg-card border border-border">
              <div className="flex items-center gap-1.5 text-muted-foreground mb-1">
                <Server className="w-3.5 h-3.5" />
                <span className="text-[10px] uppercase tracking-wider font-semibold">Mode</span>
              </div>
              <span className="text-xs font-medium text-foreground">
                {details.processingMode}
              </span>
            </div>
          </div>
          
          <p className="mt-3 text-[11px] text-muted-foreground italic">
            Underlying parameters reflect the model weights and runtime configuration for this run.
          </p>
        </div>
      )}
    </div>
  )
}
