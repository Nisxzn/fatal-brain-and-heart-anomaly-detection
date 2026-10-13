import { useState } from "react"
import { ChevronDown, ChevronUp, Database, Network, Settings2, Code2, Server } from "lucide-react"
import type { TechnicalDetails as TechDetailsType } from "@/lib/mock/results"

interface TechnicalDetailsProps {
  details: TechDetailsType
}

export function TechnicalDetails({ details }: TechnicalDetailsProps) {
  const [isExpanded, setIsExpanded] = useState(false)

  return (
    <div className="w-full bg-card border border-border rounded-2xl shadow-sm overflow-hidden transition-all duration-300">
      <button 
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-4 md:px-6 hover:bg-secondary/30 transition-colors focus:outline-none"
      >
        <div className="flex items-center gap-3">
          <div className="p-1.5 rounded-lg bg-secondary text-muted-foreground border border-border/50">
            <Settings2 className="w-4 h-4" />
          </div>
          <div className="text-left">
            <h3 className="text-sm font-semibold text-foreground">Analysis Parameters</h3>
            <p className="text-[11px] text-muted-foreground mt-0.5">Underlying system metrics and model configuration</p>
          </div>
        </div>
        <div className="text-muted-foreground flex items-center justify-center p-1.5 bg-secondary/50 rounded-full border border-border/50">
          {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </div>
      </button>

      {isExpanded && (
        <div className="px-4 pb-4 md:px-6 md:pb-6 pt-2 border-t border-border/50 bg-secondary/10">
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3 md:gap-4">
            


            <div className="flex items-start gap-3 p-3 rounded-xl bg-card border border-border/60 hover:border-border transition-colors">
              <Network className="w-4 h-4 mt-0.5 text-muted-foreground shrink-0" />
              <div>
                <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Analysis Pipeline</p>
                <p className="text-xs font-semibold text-foreground">{details.pipeline}</p>
              </div>
            </div>

            <div className="flex items-start gap-3 p-3 rounded-xl bg-card border border-border/60 hover:border-border transition-colors">
              <Database className="w-4 h-4 mt-0.5 text-muted-foreground shrink-0" />
              <div>
                <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Input Resolution</p>
                <p className="text-xs font-mono font-medium text-foreground">{details.inputSize}</p>
              </div>
            </div>

            <div className="flex items-start gap-3 p-3 rounded-xl bg-card border border-border/60 hover:border-border transition-colors">
              <Code2 className="w-4 h-4 mt-0.5 text-muted-foreground shrink-0" />
              <div>
                <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Decision Threshold</p>
                <p className="text-xs font-mono font-medium text-foreground">{details.threshold.toFixed(2)}</p>
              </div>
            </div>

            <div className="flex items-start gap-3 p-3 rounded-xl bg-card border border-border/60 hover:border-border transition-colors sm:col-span-2 md:col-span-1">
              <Server className="w-4 h-4 mt-0.5 text-muted-foreground shrink-0" />
              <div>
                <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Execution Mode</p>
                <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold bg-primary/10 text-primary border border-primary/20">
                  {details.processingMode}
                </span>
              </div>
            </div>
            
          </div>
          
          <p className="mt-4 text-[10px] text-muted-foreground text-center italic">
            These technical parameters reflect the underlying model configuration used to generate the current analysis.
          </p>
        </div>
      )}
    </div>
  )
}
