import React from "react"
import { Eye, Sparkles } from "lucide-react"
import type { AnalysisResult } from "@/lib/mock/results"
import { generateExplanation } from "@/lib/explanation"

interface AiExplanationCardProps {
  result: AnalysisResult
}

export const AiExplanationCard: React.FC<AiExplanationCardProps> = ({ result }) => {
  const explanation = generateExplanation(result)

  return (
    <div className="w-full bg-card border border-border rounded-lg p-5 sm:p-6 space-y-6">
      <div className="pb-3 border-b border-border">
        <h3 className="text-sm font-semibold tracking-tight text-foreground">
          AI Explanation &amp; Interpretation
        </h3>
        <p className="text-xs text-muted-foreground mt-0.5">
          Explainability breakdown based on model feature attribution and activation maps.
        </p>
      </div>

      {/* Two-Column Layout */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* What was analyzed */}
        <div className="p-4 rounded-md bg-secondary/30 border border-border/80 flex flex-col gap-2">
          <div className="flex items-center gap-2">
            <Eye className="w-3.5 h-3.5 text-muted-foreground" />
            <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              What Was Analyzed
            </h4>
          </div>
          <p className="text-xs text-foreground/90 leading-relaxed">
            {explanation.whatWasAnalyzed}
          </p>
        </div>

        {/* What influenced the result */}
        <div className="p-4 rounded-md bg-secondary/30 border border-border/80 flex flex-col gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="w-3.5 h-3.5 text-muted-foreground" />
            <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              What Influenced Result
            </h4>
          </div>
          <p className="text-xs text-foreground/90 leading-relaxed">
            {explanation.whatInfluenced}
          </p>
        </div>
      </div>

      {/* Overall Interpretation full-width text */}
      <div className="p-4 rounded-md bg-secondary/20 border border-border/60">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-1.5">
          Overall Interpretation
        </h4>
        <p className="text-xs text-foreground/90 leading-relaxed">
          {explanation.overallInterpretation}
        </p>
      </div>
    </div>
  )
}
