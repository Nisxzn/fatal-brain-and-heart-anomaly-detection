import { useState } from "react"
import type { AnalysisResult } from "@/lib/mock/results"
import { Layers, ZoomIn, ZoomOut, RotateCcw, Eye, AlertCircle, CheckCircle2, ShieldAlert } from "lucide-react"
import { Button } from "@/components/ui/button"

interface CardiacRegionCardProps {
  result: AnalysisResult
}

export function CardiacRegionCard({ result }: CardiacRegionCardProps) {
  const [viewMode, setViewMode] = useState<"side-by-side" | "overlay" | "original">("side-by-side")
  const [zoomLevel, setZoomLevel] = useState(1)

  const originalUrl = result.base64Image
  const overlayUrl = result.base64Overlay || result.base64Mask
  const segStatus = result.segmentationStatus || "VALID"

  const handleZoomIn = () => setZoomLevel((z) => Math.min(2.5, z + 0.25))
  const handleZoomOut = () => setZoomLevel((z) => Math.max(1, z - 0.25))
  const handleResetZoom = () => setZoomLevel(1)

  // Status badge config
  const isUncertain = segStatus === "UNCERTAIN"
  const isInvalid = segStatus === "INVALID"

  return (
    <div className="w-full bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-6 md:p-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-6 border-b border-border/60 gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1.5 flex-wrap">
            <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
              <Layers className="w-4 h-4" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-foreground">
              Cardiac Region
            </h2>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-primary/10 text-primary border border-primary/20">
              AI-assisted cardiac region localization
            </span>
            {isUncertain && (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/10 text-amber-500 border border-amber-500/20">
                <AlertCircle className="w-3 h-3" />
                Uncertain Localization
              </span>
            )}
            {!isUncertain && !isInvalid && (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-status-normal/10 text-status-normal border border-status-normal/20">
                <CheckCircle2 className="w-3 h-3" />
                Valid ROI
              </span>
            )}
          </div>
          <p className="text-sm text-muted-foreground">
            AI-assisted cardiac region localization identifying anatomical cardiac structures (LV &amp; Myocardium).
          </p>
        </div>

        {overlayUrl && !isInvalid && (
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
                onClick={() => setViewMode("overlay")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  viewMode === "overlay"
                    ? "bg-card text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Cardiac Region Overlay
              </button>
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
        {!overlayUrl || isInvalid ? (
          <div className="py-12 px-6 text-center rounded-2xl border border-dashed border-border bg-secondary/50 flex flex-col items-center justify-center">
            <AlertCircle className="w-10 h-10 text-muted-foreground mb-2" />
            <h4 className="text-sm font-semibold text-foreground">
              Cardiac region localization not available
            </h4>
            <p className="text-xs text-muted-foreground mt-1 max-w-sm">
              {result.segmentationReason || "A reliable cardiac region could not be localized for this ultrasound view."}
            </p>
          </div>
        ) : viewMode === "side-by-side" ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Original Scan */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-2.5">
                <span className="text-xs font-semibold text-foreground uppercase tracking-wider">
                  Original Ultrasound Image
                </span>
                <span className="text-[11px] font-medium text-muted-foreground">
                  Pre-processed Input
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
                  <span className="text-xs text-muted-foreground italic">Original image not available</span>
                )}
              </div>
            </div>

            {/* Cardiac Region Overlay */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-2.5">
                <span className="text-xs font-semibold text-primary uppercase tracking-wider flex items-center gap-1.5">
                  <Eye className="w-3.5 h-3.5" />
                  AI-Assisted Cardiac Region Localization
                </span>
                <span className="text-[11px] font-medium text-muted-foreground">
                  U-Net Multi-Class Overlay
                </span>
              </div>
              <div className="w-full h-[320px] md:h-[380px] bg-black/90 rounded-2xl border border-border/50 overflow-hidden relative flex items-center justify-center group">
                <div className="relative inline-flex max-w-full max-h-full transition-transform duration-300" style={{ transform: `scale(${zoomLevel})` }}>
                  {originalUrl && (
                    <img src={originalUrl} className="max-w-full max-h-full block opacity-0 pointer-events-none" alt="" />
                  )}
                  <img
                    src={overlayUrl}
                    alt="Cardiac Region Localization"
                    className={originalUrl ? "absolute inset-0 w-full h-full object-fill" : "max-w-full max-h-full block object-contain"}
                  />
                </div>
              </div>
            </div>
          </div>
        ) : (
          /* Single inspection mode (Overlay or Original) */
          <div className="w-full">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-xs font-semibold text-foreground uppercase tracking-wider">
                {viewMode === "overlay" ? "AI-Assisted Cardiac Region Localization" : "Original Ultrasound"}
              </span>
              <span className="text-[11px] font-medium text-muted-foreground">
                Inspection View
              </span>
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
                {viewMode === "overlay" && overlayUrl && (
                  <img
                    src={overlayUrl}
                    alt="Cardiac Region"
                    className={originalUrl ? "absolute inset-0 w-full h-full object-fill" : "max-w-full max-h-full block object-contain"}
                  />
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Structure Color Legend */}
      {overlayUrl && !isInvalid && (
        <div className="mt-4 pt-4 border-t border-border/60 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex items-center gap-4 flex-wrap">
            <span className="text-muted-foreground font-medium">Segmented Cardiac Structures:</span>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#E62D2D] inline-block" />
              <span className="font-semibold text-foreground">Left Ventricle (LV)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#28D2B4] inline-block" />
              <span className="font-semibold text-foreground">Myocardium (MYO)</span>
            </div>
          </div>
          <span className="text-[11px] text-muted-foreground">
            Validated via anatomical boundary consistency
          </span>
        </div>
      )}

      {/* Safe Explanatory Footer */}
      <div className="mt-4 pt-3 border-t border-border/60 flex items-start gap-2 text-xs text-muted-foreground">
        <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-muted-foreground" />
        <p className="leading-relaxed">
          AI-assisted cardiac region localization is provided as an interpretability aid and does not represent a clinical diagnosis or definitive anatomical localization.
        </p>
      </div>
    </div>
  )
}
