import React from "react"
import { Sparkles, BookOpen, Fingerprint, Map, Eye } from "lucide-react"
import type { AnalysisResult } from "@/lib/mock/results"
import { generateExplanation } from "@/lib/explanation"

interface AiExplanationCardProps {
  result: AnalysisResult
}

export const AiExplanationCard: React.FC<AiExplanationCardProps> = ({ result }) => {
  const explanation = generateExplanation(result)

  return (
    <div className="w-full space-y-6">
      
      {/* 2-Column Explanation Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* What was analyzed */}
        <div className="bg-card border border-border rounded-2xl p-5 sm:p-6 shadow-sm hover:shadow-md transition-shadow">
          <div className="flex items-center gap-2 mb-3">
            <div className="p-1.5 bg-secondary/50 rounded-lg text-muted-foreground">
              <Eye className="w-4 h-4" />
            </div>
            <h3 className="text-sm font-bold text-foreground tracking-wide uppercase">
              What was analyzed
            </h3>
          </div>
          <p className="text-sm text-muted-foreground leading-relaxed">
            {explanation.whatWasAnalyzed}
          </p>
        </div>

        {/* What influenced the result */}
        <div className="bg-card border border-border rounded-2xl p-5 sm:p-6 shadow-sm hover:shadow-md transition-shadow">
          <div className="flex items-center gap-2 mb-3">
            <div className="p-1.5 bg-primary/10 rounded-lg text-primary">
              <Sparkles className="w-4 h-4" />
            </div>
            <h3 className="text-sm font-bold text-foreground tracking-wide uppercase">
              What influenced result
            </h3>
          </div>
          <p className="text-sm text-muted-foreground leading-relaxed">
            {explanation.whatInfluenced}
          </p>
        </div>
      </div>

      {/* 3-Column Visual Insight Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {/* Card 1: Cardiac Region / Brain Plane */}
        <div className="bg-card border border-border rounded-2xl p-5 shadow-sm hover:shadow-md transition-shadow">
          <div className="flex items-center gap-2 mb-2">
            <Map className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-xs font-bold text-foreground tracking-wide uppercase">
              {result.inputType === "Brain Image" ? "Brain View" : "Cardiac Region"}
            </h3>
          </div>
          <p className="text-[13px] text-muted-foreground font-medium mb-1">
            Status: <span className="text-foreground">{result.segmentationStatus === "VALID" ? "Detected" : "Uncertain"}</span>
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {explanation.anatomicalRegion}
          </p>
        </div>

        {/* Card 2: AI Highlights */}
        <div className="bg-card border border-border rounded-2xl p-5 shadow-sm hover:shadow-md transition-shadow">
          <div className="flex items-center gap-2 mb-2">
            <Fingerprint className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-xs font-bold text-foreground tracking-wide uppercase">
              AI Highlights
            </h3>
          </div>
          <p className="text-[13px] text-muted-foreground font-medium mb-1">
            Status: <span className="text-foreground">{(result.base64GradCam || result.base64GradCamWithRoi) ? "Available" : "Not Available"}</span>
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {explanation.whatAiFound}
          </p>
        </div>

        {/* Card 3: Input */}
        <div className="bg-card border border-border rounded-2xl p-5 shadow-sm hover:shadow-md transition-shadow">
          <div className="flex items-center gap-2 mb-2">
            <BookOpen className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-xs font-bold text-foreground tracking-wide uppercase">
              Input
            </h3>
          </div>
          <p className="text-[13px] text-muted-foreground font-medium mb-1">
            Type: <span className="text-foreground">{result.inputType}</span>
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            Original ultrasound provided for analysis.
          </p>
        </div>
      </div>

      {/* Overall Interpretation Wide Section */}
      <div className="w-full bg-secondary/20 rounded-2xl p-6 sm:p-8 border border-border/50 flex flex-col items-center text-center">
        <h3 className="text-sm font-bold text-foreground tracking-wide uppercase mb-3">
          Overall Interpretation
        </h3>
        <p className="text-[15px] text-foreground/90 leading-relaxed max-w-3xl">
          {explanation.overallInterpretation}
        </p>
      </div>

    </div>
  )
}
