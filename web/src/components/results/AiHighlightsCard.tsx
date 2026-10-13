import { useState } from "react"
import type { AnalysisResult } from "@/lib/mock/results"
import { Sparkles, ZoomIn, ZoomOut, RotateCcw, AlertCircle, Sliders, ShieldAlert } from "lucide-react"
import { Button } from "@/components/ui/button"

interface AiHighlightsCardProps {
  result: AnalysisResult
}

export function AiHighlightsCard({ result }: AiHighlightsCardProps) {
  const [viewMode, setViewMode] = useState<"side-by-side" | "highlights" | "highlights-roi" | "original">("side-by-side")
  const [zoomLevel, setZoomLevel] = useState(1)
  const [highlightOpacity, setHighlightOpacity] = useState(85) // percentage

  const originalUrl = result.base64Image
  const gradcamUrl = result.base64GradCam
  const gradcamRoiUrl = result.base64GradCamWithRoi

  const hasAnyImage = Boolean(originalUrl || gradcamUrl)

  const handleZoomIn = () => setZoomLevel((z) => Math.min(2.5, z + 0.25))
  const handleZoomOut = () => setZoomLevel((z) => Math.max(1, z - 0.25))
  const handleResetZoom = () => setZoomLevel(1)

  return (
    <div className="w-full bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-6 md:p-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-6 border-b border-border/60 gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1.5 flex-wrap">
            <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
              <Sparkles className="w-4 h-4" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-foreground">
              AI Highlights
            </h2>
            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-primary/10 text-primary border border-primary/20">
              AI-generated visual explanation
            </span>
          </div>
          <p className="text-sm text-muted-foreground">
            See which areas of the image influenced the AI prediction.
          </p>
        </div>

        {hasAnyImage && (
          <div className="flex items-center gap-2 self-start sm:self-auto flex-wrap">
            {/* View Mode Toggle */}
            <div className="inline-flex p-1 bg-secondary rounded-xl border border-border/60">
              <button
                type="button"
                onClick={() => setViewMode("side-by-side")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  viewMode === "side-by-side"
                    ? "bg-card text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setViewMode("highlights")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  viewMode === "highlights"
                    ? "bg-card text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                AI Highlights
              </button>
              {gradcamRoiUrl && (
                <button
                  type="button"
                  onClick={() => setViewMode("highlights-roi")}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    viewMode === "highlights-roi"
                      ? "bg-card text-primary shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Cardiac Region
                </button>
              )}
              <button
                type="button"
                onClick={() => setViewMode("original")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  viewMode === "original"
                    ? "bg-card text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Original
              </button>
            </div>

            {/* Zoom Controls */}
            <div className="flex items-center gap-1 bg-secondary p-1 rounded-xl border border-border/60">
              <Button
                variant="ghost"
                size="icon"
                onClick={handleZoomIn}
                className="h-7 w-7 text-muted-foreground hover:text-foreground"
                title="Zoom In"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                onClick={handleZoomOut}
                className="h-7 w-7 text-muted-foreground hover:text-foreground"
                title="Zoom Out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </Button>
              {zoomLevel > 1 && (
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={handleResetZoom}
                  className="h-7 w-7 text-muted-foreground hover:text-foreground"
                  title="Reset Zoom"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </Button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Visual Content Area */}
      <div className="mt-6">
        {!hasAnyImage ? (
          <div className="py-12 px-6 text-center rounded-2xl border border-dashed border-border bg-secondary/50 flex flex-col items-center justify-center">
            <AlertCircle className="w-10 h-10 text-muted-foreground mb-2" />
            <h4 className="text-sm font-semibold text-foreground">
              AI Highlights not available for this analysis
            </h4>
            <p className="text-xs text-muted-foreground mt-1 max-w-sm">
              AI Highlights were not generated for this scan.
            </p>
          </div>
        ) : viewMode === "side-by-side" ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Original Ultrasound */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-2.5">
                <span className="text-xs font-semibold text-foreground uppercase tracking-wider">
                  Original ultrasound image
                </span>
                <span className="text-[11px] font-medium text-muted-foreground">
                  Input Scan
                </span>
              </div>
              <div className="w-full h-[320px] md:h-[380px] bg-black/90 rounded-2xl border border-border/50 overflow-hidden relative flex items-center justify-center group">
                {originalUrl ? (
                  <div className="relative inline-flex max-w-full max-h-full transition-transform duration-300" style={{ transform: `scale(${zoomLevel})` }}>
                    <img
                      src={originalUrl}
                      alt="Original Ultrasound"
                      className="max-w-full max-h-full block object-contain"
                    />
                  </div>
                ) : (
                  <span className="text-xs text-muted-foreground italic">Original scan not available</span>
                )}
              </div>
            </div>

            {/* Grad-CAM Overlay */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-2.5">
                <span className="text-xs font-semibold text-primary uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" />
                  AI Highlights
                </span>
                <span className="text-[11px] font-medium text-muted-foreground">
                  AI-generated visual explanation
                </span>
              </div>
              <div className="w-full h-[320px] md:h-[380px] bg-black/90 rounded-2xl border border-border/50 overflow-hidden relative flex items-center justify-center group">
                {gradcamUrl ? (
                  <div className="relative inline-flex max-w-full max-h-full transition-transform duration-300" style={{ transform: `scale(${zoomLevel})` }}>
                    {originalUrl && (
                      <img src={originalUrl} className="max-w-full max-h-full block opacity-0 pointer-events-none" alt="" />
                    )}
                    <img
                      src={gradcamUrl}
                      alt="Grad-CAM Overlay"
                      className={originalUrl ? "absolute inset-0 w-full h-full object-fill" : "max-w-full max-h-full block object-contain"}
                    />
                  </div>
                ) : (
                  <span className="text-xs text-muted-foreground italic">AI Highlights not available</span>
                )}
              </div>
            </div>
          </div>
        ) : (
          /* Single inspection mode */
          <div className="w-full">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-3">
              <span className="text-xs font-semibold text-foreground uppercase tracking-wider">
                {viewMode === "highlights" ? "AI Highlights" : viewMode === "highlights-roi" ? "Cardiac Region + AI Highlights" : "Original ultrasound image"}
              </span>

              {(viewMode === "highlights" || viewMode === "highlights-roi") && (
                <div className="flex items-center gap-3 bg-secondary px-3 py-1.5 rounded-xl border border-border/60">
                  <Sliders className="w-3.5 h-3.5 text-muted-foreground" />
                  <span className="text-xs text-foreground font-medium">Overlay Opacity:</span>
                  <input
                    type="range"
                    min="20"
                    max="100"
                    value={highlightOpacity}
                    onChange={(e) => setHighlightOpacity(Number(e.target.value))}
                    className="w-24 h-1.5 bg-border rounded-lg cursor-pointer accent-primary"
                  />
                  <span className="text-xs font-mono text-muted-foreground w-8">{highlightOpacity}%</span>
                </div>
              )}
            </div>

            <div className="w-full h-[400px] md:h-[480px] bg-black/90 rounded-2xl border border-border/50 overflow-hidden relative flex items-center justify-center group">
              <div className="relative inline-flex max-w-full max-h-full transition-transform duration-300" style={{ transform: `scale(${zoomLevel})` }}>
                {originalUrl && (
                  <img
                    src={originalUrl}
                    alt="Original Base"
                    className="max-w-full max-h-full block object-contain"
                  />
                )}
                {(viewMode === "highlights" || viewMode === "highlights-roi") && gradcamUrl && (
                  <img
                    src={viewMode === "highlights-roi" && gradcamRoiUrl ? gradcamRoiUrl : gradcamUrl}
                    alt="Grad-CAM"
                    className={`${originalUrl ? "absolute inset-0 w-full h-full object-fill" : "max-w-full max-h-full block object-contain"} transition-opacity duration-300`}
                    style={{
                      opacity: originalUrl ? highlightOpacity / 100 : 1
                    }}
                  />
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Activation overlap metrics if available */}
      {result.cardiacOverlapPct !== undefined && result.backgroundOverlapPct !== undefined && (
        <div className="mt-4 flex flex-wrap gap-4 text-xs font-medium bg-secondary/50 p-3 rounded-xl border border-border/60">
          <div className="text-foreground">
            Cardiac region attribution: <span className="font-bold text-primary ml-1">{result.cardiacOverlapPct.toFixed(1)}%</span>
          </div>
          <div className="text-foreground sm:border-l sm:border-border sm:pl-4">
            Contextual region attribution: <span className="font-bold text-muted-foreground ml-1">{result.backgroundOverlapPct.toFixed(1)}%</span>
          </div>
        </div>
      )}

      {/* Mandatory XAI Explanation below visualization */}
      <div className="mt-5 pt-4 border-t border-border/60 text-xs text-muted-foreground space-y-3">
        <div>
          <h4 className="font-semibold text-foreground mb-1">What are AI Highlights?</h4>
          <p className="leading-relaxed">
            AI Highlights show areas of the ultrasound image that contributed to the AI model's prediction. They help you understand what the model focused on when generating its result.
          </p>
        </div>
        <div className="flex items-start gap-2.5">
          <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-muted-foreground" />
          <div>
            <h4 className="font-semibold text-foreground mb-1">Important</h4>
            <p className="leading-relaxed">
              These highlights are for interpretability only. They do not confirm a medical condition or represent definitive anatomical localization.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
